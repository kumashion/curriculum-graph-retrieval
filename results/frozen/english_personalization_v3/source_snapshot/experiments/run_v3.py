"""Run the isolated v3 generation grid with strict, resumable provenance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from eval.personalization import lesson_selection_audit
from experiments.run import (
    REQUIRED_GENERATION_METADATA,
    build_run_provenance,
    enforce_clean_git,
    enforce_locked_generator_environment,
    enforce_mode_selection_lock,
    file_sha256,
    normalize_generator_endpoint,
    package_versions,
    run_fingerprint,
)
from generation.generate import (
    RETRY_CATEGORY_NAMES,
    evaluate_dialogue,
    git_revision,
    load_generator_env,
    normalize_generation_config,
    sha256_json,
)
from generation.generate_v3 import (
    expected_v3_messages,
    generate_one_v3,
    output_path_v3,
)
from generation.prompts_v3 import (
    V3_CONDITIONS,
    V3_OUTPUT_CONTRACT,
    validate_v3_dialogue_content,
    validate_v3_dialogue_structure,
    validate_v3_output_contract,
)
from learner.profiles_v3 import V3_PROFILES, V3_SCENARIOS


ROOT = Path(__file__).resolve().parents[1]
RUN_FINGERPRINT_SCHEMA_VERSION = 4
REQUIRED_V3_GENERATION_METADATA = REQUIRED_GENERATION_METADATA | {
    "content_validation_failures",
    "final_request_elapsed_seconds",
    "total_call_elapsed_seconds",
    "retry_counts",
}
HASHED_INPUTS_V3 = [
    "data/cefr_lexicon.json",
    "data/grammar_constructions.json",
    "data/graph.json",
    "data/v3_scenarios.json",
    "learner/profiles_v3.py",
    "retrieval/frontier.py",
    "retrieval/frontier_v3.py",
    "generation/prompts.py",
    "generation/prompts_v3.py",
    "generation/generate.py",
    "generation/generate_v3.py",
    "eval/in_level.py",
    "eval/coverage.py",
    "eval/personalization.py",
    "eval/text.py",
    "experiments/audit_v3_selectors.py",
    "experiments/export_v3_frontier_comparison.py",
    "experiments/analyze_v3_frontier_comparison.py",
    "experiments/lock_v3_protocol.py",
    "experiments/run.py",
    "experiments/run_v3.py",
]

RAW_FIELDS_V3 = [
    "experiment_id",
    "profile",
    "counterfactual_profile",
    "scenario",
    "condition",
    "i",
    "target_cefr",
    "model_name",
    "prompt_sha256",
    "format_exact_12_turn",
    "format_relaxed_10to14_alternating",
    "in_level_rate_lower_bound",
    "in_level_rate_upper_bound",
    "above_level_violation_rate_lower_bound",
    "above_level_violation_rate_upper_bound",
    "in_level_strict",
    "in_level_freqbackstop",
    "oov_rate",
    "intended_frontier_recall",
    "counterfactual_frontier_recall",
    "same_cefr_counterfactual_selectivity",
    "distinct_frontier_dose_per_100_content_tokens",
    "intended_lex_cov",
    "intended_gram_cov",
    "visible_target_recall",
    "visible_lex_cov",
    "visible_gram_cov",
]


def _unique_strings(value: Any, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item for item in value)
        or len(value) != len(set(value))
    ):
        raise ValueError(f"v3 config {label} must be a non-empty unique string list")
    return value


def load_v3_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("v3 config must be a mapping")
    for field in (
        "experiment_id",
        "stage",
        "seed",
        "profiles",
        "scenarios",
        "conditions",
        "n_per_cell",
        "generation",
        "output_contract",
        "runs_dir",
        "results_raw",
        "expected_calls",
        "require_clean_git",
        "strict_generation_provenance",
        "human_evaluation_required",
        "mode_selection_lock_required",
    ):
        if field not in payload:
            raise ValueError(f"v3 config is missing {field}")
    profiles = _unique_strings(payload["profiles"], "profiles")
    scenarios = _unique_strings(payload["scenarios"], "scenarios")
    conditions = _unique_strings(payload["conditions"], "conditions")
    if set(profiles) != set(V3_PROFILES):
        raise ValueError("v3 config profiles must match the eight frozen overlays")
    if set(scenarios) != set(V3_SCENARIOS):
        raise ValueError("v3 config scenarios must match the ten frozen scenarios")
    if tuple(conditions) != V3_CONDITIONS:
        raise ValueError(f"v3 config conditions must be {list(V3_CONDITIONS)} in order")
    if type(payload["seed"]) is not int or payload["seed"] != 20260710:
        raise ValueError("v3 config seed must be 20260710")
    stage = payload["stage"]
    if stage not in {"development", "pilot", "full"}:
        raise ValueError("v3 config stage must be development, pilot, or full")
    for field in (
        "require_clean_git",
        "strict_generation_provenance",
        "mode_selection_lock_required",
    ):
        if payload[field] is not True:
            raise ValueError(f"v3 config {field} must be true")
    expected_human_evaluation = stage == "full"
    if payload["human_evaluation_required"] is not expected_human_evaluation:
        raise ValueError(
            "v3 config human_evaluation_required must be true only for full"
        )
    n_per_cell = payload["n_per_cell"]
    if isinstance(n_per_cell, bool) or not isinstance(n_per_cell, int) or n_per_cell <= 0:
        raise ValueError("v3 config n_per_cell must be a positive integer")
    coordinates = payload.get("development_coordinates")
    if stage == "development":
        if n_per_cell != 1 or not isinstance(coordinates, list) or len(coordinates) != 10:
            raise ValueError("v3 development config requires ten coordinates and n_per_cell=1")
        normalized = []
        for coordinate in coordinates:
            if not isinstance(coordinate, dict) or set(coordinate) != {"profile", "scenario"}:
                raise ValueError("each v3 development coordinate needs profile and scenario")
            pair = (coordinate["profile"], coordinate["scenario"])
            if pair[0] not in profiles or pair[1] not in scenarios:
                raise ValueError(f"v3 development coordinate is outside the grid: {pair}")
            normalized.append(pair)
        if len(set(normalized)) != 10:
            raise ValueError("v3 development coordinates must be unique")
    elif coordinates is not None:
        raise ValueError("development_coordinates are only allowed in development config")
    if stage == "pilot" and n_per_cell != 1:
        raise ValueError("v3 pilot must use one replicate per cell")
    if stage == "full" and n_per_cell != 5:
        raise ValueError("v3 full run must use five replicates per cell")
    generation = normalize_generation_config(payload["generation"])
    expected_generation = {
        "thinking": "enabled",
        "reasoning_effort": "high",
        "temperature": None,
        "top_p": None,
        "max_tokens": 8192,
        "timeout_seconds": 300,
        "max_attempts": 5,
    }
    if generation != expected_generation:
        raise ValueError("v3 generation policy must use frozen thinking/high/8192 settings")
    payload["generation"] = generation
    payload["output_contract"] = validate_v3_output_contract(
        payload["output_contract"]
    )
    items = v3_grid_items(payload)
    expected_calls = payload["expected_calls"]
    if isinstance(expected_calls, bool) or not isinstance(expected_calls, int):
        raise ValueError("v3 expected_calls must be an integer")
    if len(items) != expected_calls or len(set(items)) != len(items):
        raise ValueError(
            f"v3 grid/count mismatch: expanded={len(items)} expected={expected_calls}"
        )
    stage_counts = {"development": 20, "pilot": 160, "full": 800}
    if expected_calls != stage_counts[stage]:
        raise ValueError(f"v3 {stage} stage must contain {stage_counts[stage]} calls")
    return payload


def v3_grid_items(config: dict[str, Any]) -> list[tuple[str, str, str, int]]:
    if config.get("stage") == "development":
        cells = [
            (value["profile"], value["scenario"])
            for value in config["development_coordinates"]
        ]
    else:
        cells = [
            (profile, scenario)
            for profile in config["profiles"]
            for scenario in config["scenarios"]
        ]
    return [
        (profile, scenario, condition, index)
        for profile, scenario in cells
        for condition in config["conditions"]
        for index in range(int(config["n_per_cell"]))
    ]


def source_sha256s_v3() -> dict[str, str]:
    missing = [relative for relative in HASHED_INPUTS_V3 if not (ROOT / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"missing v3 fingerprint source inputs: {missing}")
    return {relative: file_sha256(ROOT / relative) for relative in HASHED_INPUTS_V3}


def expected_v3_prompt_hash(
    profile: str,
    scenario: str,
    condition: str,
    output_contract: dict[str, Any] | None = None,
) -> str:
    messages, *_ = expected_v3_messages(
        profile,
        scenario,
        condition,
        V3_OUTPUT_CONTRACT if output_contract is None else output_contract,
    )
    return sha256_json(messages)


def build_v3_run_provenance(
    *, output_contract: dict[str, Any], **kwargs: Any
) -> dict[str, Any]:
    """Use the shared canonical fields with an explicit v3 schema marker."""

    provenance = build_run_provenance(**kwargs)
    provenance["schema_version"] = RUN_FINGERPRINT_SCHEMA_VERSION
    provenance["output_contract"] = validate_v3_output_contract(output_contract)
    return provenance


def reusable_v3_run(
    path: Path,
    *,
    coordinate: tuple[str, str, str, int],
    experiment_id: str,
    fingerprint: str,
) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    profile, scenario, condition, index = coordinate
    if any(
        (
            payload.get("schema_version") != 4,
            payload.get("experiment_id") != experiment_id,
            payload.get("profile") != profile,
            payload.get("scenario") != scenario,
            payload.get("condition") != condition,
            payload.get("index") != index,
        )
    ):
        return False
    provenance = payload.get("run_provenance")
    generation = payload.get("generation")
    messages = payload.get("messages")
    if not isinstance(provenance, dict) or not isinstance(generation, dict):
        return False
    if provenance.get("schema_version") != RUN_FINGERPRINT_SCHEMA_VERSION:
        return False
    if not isinstance(messages, list) or not messages:
        return False
    if not REQUIRED_V3_GENERATION_METADATA.issubset(generation):
        return False
    if generation.get("finish_reason") != "stop":
        return False
    dialogue = payload.get("dialogue")
    if not isinstance(dialogue, str) or not validate_v3_dialogue_content(dialogue):
        return False
    try:
        validate_v3_output_contract(payload.get("output_contract"))
        validate_v3_output_contract(provenance.get("output_contract"))
    except ValueError:
        return False
    if not isinstance(payload.get("metrics"), dict):
        return False
    if not {
        "in_level_rate_lower_bound",
        "same_cefr_counterfactual_selectivity",
        "intended_target_recall",
    }.issubset(payload["metrics"]):
        return False
    actual_fingerprint = run_fingerprint(provenance)
    if actual_fingerprint != fingerprint or payload.get("run_fingerprint") != fingerprint:
        return False
    expected_coordinate = {
        "experiment_id": experiment_id,
        "profile": profile,
        "scenario": scenario,
        "condition": condition,
        "index": index,
    }
    if provenance.get("coordinate") != expected_coordinate:
        return False
    prompt_hash = sha256_json(messages)
    if payload.get("prompt_sha256") != prompt_hash or provenance.get("prompt_sha256") != prompt_hash:
        return False
    try:
        generation_config = normalize_generation_config(provenance.get("generation"))
    except ValueError:
        return False
    checks = {
        "model_name": provenance.get("model_name"),
        "base_url": provenance.get("endpoint"),
        "thinking": generation_config["thinking"],
        "reasoning_effort": generation_config["reasoning_effort"],
        "temperature": generation_config["temperature"],
        "top_p": generation_config["top_p"],
        "max_tokens": generation_config["max_tokens"],
        "timeout_seconds": generation_config["timeout_seconds"],
        "max_attempts": generation_config["max_attempts"],
    }
    if any(generation.get(field) != value for field, value in checks.items()):
        return False
    attempts = generation.get("attempt_count")
    if isinstance(attempts, bool) or not isinstance(attempts, int) or not 1 <= attempts <= generation_config["max_attempts"]:
        return False
    retry_counts = generation.get("retry_counts")
    if (
        not isinstance(retry_counts, dict)
        or set(retry_counts) != set(RETRY_CATEGORY_NAMES)
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in retry_counts.values()
        )
        or sum(retry_counts.values()) != attempts - 1
    ):
        return False
    reasoning_present = generation.get("reasoning_present")
    reasoning_length = generation.get("reasoning_length")
    reasoning_hash = generation.get("reasoning_sha256")
    if not isinstance(reasoning_present, bool) or isinstance(reasoning_length, bool) or not isinstance(reasoning_length, int):
        return False
    if reasoning_present and (reasoning_length <= 0 or not isinstance(reasoning_hash, str) or len(reasoning_hash) != 64):
        return False
    if not reasoning_present and (reasoning_length != 0 or reasoning_hash is not None):
        return False
    validation_failures = generation.get("content_validation_failures")
    if (
        isinstance(validation_failures, bool)
        or not isinstance(validation_failures, int)
        or validation_failures < 0
        or validation_failures >= attempts
        or validation_failures != retry_counts["content_contract"]
    ):
        return False
    final_request = generation.get("final_request_elapsed_seconds")
    total_call = generation.get("total_call_elapsed_seconds")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0
        for value in (final_request, total_call)
    ):
        return False
    if float(total_call) < float(final_request):
        return False
    return True


def dialogue_format_flags(dialogue: str) -> tuple[int, int]:
    lines = [line.strip() for line in dialogue.splitlines() if line.strip()]
    alternating = all(
        line.startswith("A:" if index % 2 == 0 else "B:")
        for index, line in enumerate(lines)
    )
    exact = int(validate_v3_dialogue_structure(dialogue))
    relaxed = int(10 <= len(lines) <= 14 and alternating)
    return exact, relaxed


def raw_v3_row(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    exact, relaxed = dialogue_format_flags(payload["dialogue"])
    base = {
        "experiment_id": payload["experiment_id"],
        "profile": payload["profile"],
        "counterfactual_profile": payload["counterfactual_profile"],
        "scenario": payload["scenario"],
        "condition": payload["condition"],
        "i": payload["index"],
        "target_cefr": payload["target_cefr"],
        "model_name": payload["generation"]["model_name"],
        "prompt_sha256": payload["prompt_sha256"],
        "format_exact_12_turn": exact,
        "format_relaxed_10to14_alternating": relaxed,
    }
    return {field: base.get(field, metrics.get(field, "")) for field in RAW_FIELDS_V3}


def _write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_v3_metadata(
    *,
    config: dict[str, Any],
    config_path: Path,
    paths: list[Path],
    skipped: int,
    errors: int,
    context: dict[str, Any],
) -> Path:
    result_dir = (ROOT / config["results_raw"]).parent
    stored_payloads = [
        json.loads(path.read_text(encoding="utf-8")) for path in paths
    ]
    response_models = sorted(
        {payload["generation"].get("response_model") for payload in stored_payloads}
        - {None}
    )
    system_fingerprints = sorted(
        {
            payload["generation"].get("system_fingerprint")
            for payload in stored_payloads
        }
        - {None}
    )
    manifest = {
        path.name: file_sha256(path)
        for path in sorted(paths, key=lambda value: value.name)
    }
    if len(manifest) != len(paths):
        raise ValueError("v3 run paths must have unique filenames")
    payload = {
        "schema_version": 4,
        "written_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": config["experiment_id"],
        "stage": config["stage"],
        "generator_model": os.environ.get("GENERATOR_MODEL"),
        "openai_base_url": os.environ.get("OPENAI_BASE_URL"),
        "response_models": response_models,
        "system_fingerprints": system_fingerprints,
        "git_revision": context["git_revision"],
        "config_path": str(config_path.resolve()),
        "config_sha256": context["config_sha256"],
        "source_sha256": context["source_sha256"],
        "generation": context["generation"],
        "output_contract": context["output_contract"],
        "run_fingerprint_schema_version": RUN_FINGERPRINT_SCHEMA_VERSION,
        "package_versions": package_versions(),
        "profiles": config["profiles"],
        "scenarios": config["scenarios"],
        "conditions": config["conditions"],
        "n_per_cell": config["n_per_cell"],
        "total_grid_calls": config["expected_calls"],
        "skipped_valid_existing_files": skipped,
        "completed_files": len(paths),
        "error_count": errors,
        "run_record_manifest": manifest,
        "run_record_manifest_sha256": sha256_json(manifest),
    }
    path = result_dir / "run_metadata.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _configured_path(value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"v3 config has no valid {label}")
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def _csv_text(value: Any) -> str:
    return "" if value is None else str(value)


def _retry_audit(rows: list[dict[str, Any]], conditions: list[str]) -> dict[str, Any]:
    def summarize(members: list[dict[str, Any]]) -> dict[str, Any]:
        attempts = [int(row["attempt_count"]) for row in members]
        content_failures = sum(
            int(row["retry_counts"]["content_contract"]) for row in members
        )
        category_counts = {
            category: sum(
                int(row["retry_counts"][category]) for row in members
            )
            for category in RETRY_CATEGORY_NAMES
        }
        retry_total = sum(category_counts.values())
        output_contract_attempt_count = len(members) + content_failures
        return {
            "record_count": len(members),
            "attempt_count_total": sum(attempts),
            "attempt_count_max": max(attempts) if attempts else 0,
            "records_with_retry_count": sum(value > 1 for value in attempts),
            "content_validation_failure_count": content_failures,
            "other_retryable_failure_count": retry_total - content_failures,
            "retry_counts": category_counts,
            "finish_reason_length_count": sum(
                int(row["retry_counts"]["finish_reason_length"])
                for row in members
            ),
            "attempt_level_output_contract_rate": (
                len(members) / output_contract_attempt_count
                if output_contract_attempt_count
                else 0.0
            ),
        }

    by_condition = {
        condition: summarize(
            [row for row in rows if row["condition"] == condition]
        )
        for condition in conditions
    }
    return {"by_condition": by_condition, "all": summarize(rows)}


def v3_format_gate(
    stage: str,
    *,
    accepted_exact_12_turn_rate: float,
    attempt_level_output_contract_rate: float,
    attempt_level_output_contract_rate_by_condition: dict[str, float],
) -> tuple[bool, str]:
    """Apply the approved final-output gate and retain retry diagnostics.

    Automatic structure rejection is an operational validation step: an
    invalid response is never edited or persisted, and retry exhaustion is a
    hard failure. The approved protocol gates the resulting output set at 95%
    exact format and reports pre-rejection rates by condition without inventing
    a post-hoc threshold for them.
    """

    if stage not in {"development", "pilot", "full"}:
        raise ValueError(f"unknown v3 stage for format gate: {stage!r}")
    # These values remain explicit inputs so callers cannot accidentally omit
    # the diagnostics even though they are not confirmatory gates.
    _ = (
        attempt_level_output_contract_rate,
        attempt_level_output_contract_rate_by_condition,
    )
    return accepted_exact_12_turn_rate >= 0.95, "persisted_outputs_after_retry"


def validate_v3_run_bundle(
    config: dict[str, Any],
    config_path: Path,
) -> dict[str, Any]:
    """Reconstruct and verify every run, raw row, and provenance binding."""

    config_path = config_path.resolve()
    runs_dir = _configured_path(config.get("runs_dir"), "runs_dir")
    raw_path = _configured_path(config.get("results_raw"), "results_raw")
    metadata_path = raw_path.parent / "run_metadata.json"
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"v3 runs directory not found: {runs_dir}")
    if not raw_path.is_file():
        raise FileNotFoundError(f"v3 raw.csv not found: {raw_path}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid v3 run metadata: {metadata_path}") from error
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 4:
        raise ValueError("v3 run metadata must use schema_version 4")
    try:
        validate_v3_output_contract(metadata.get("output_contract"))
    except ValueError as error:
        raise ValueError("v3 run metadata has an invalid output_contract") from error

    config_hash = file_sha256(config_path)
    current_sources = source_sha256s_v3()
    expected_metadata = {
        "experiment_id": config["experiment_id"],
        "stage": config["stage"],
        "config_sha256": config_hash,
        "source_sha256": current_sources,
        "generation": config["generation"],
        "output_contract": config["output_contract"],
        "run_fingerprint_schema_version": RUN_FINGERPRINT_SCHEMA_VERSION,
        "profiles": config["profiles"],
        "scenarios": config["scenarios"],
        "conditions": config["conditions"],
        "n_per_cell": config["n_per_cell"],
        "total_grid_calls": config["expected_calls"],
        "completed_files": config["expected_calls"],
        "error_count": 0,
    }
    changed_metadata = [
        field
        for field, expected in expected_metadata.items()
        if metadata.get(field) != expected
    ]
    if changed_metadata:
        raise ValueError(
            "v3 run metadata differs from config/source contract: "
            + ", ".join(changed_metadata)
        )
    try:
        if Path(metadata.get("config_path", "")).resolve() != config_path:
            raise ValueError("v3 run metadata config_path mismatch")
    except (OSError, TypeError) as error:
        raise ValueError("v3 run metadata config_path is invalid") from error

    model = metadata.get("generator_model")
    endpoint = metadata.get("openai_base_url")
    revision = metadata.get("git_revision")
    if not all(isinstance(value, str) and value for value in (model, endpoint, revision)):
        raise ValueError("v3 run metadata requires model, endpoint, and Git revision")

    expected_paths = {
        output_path_v3(runs_dir, *coordinate).name: (
            coordinate,
            output_path_v3(runs_dir, *coordinate),
        )
        for coordinate in v3_grid_items(config)
    }
    actual_paths = {path.name: path for path in sorted(runs_dir.glob("*.json"))}
    if set(actual_paths) != set(expected_paths):
        raise ValueError(
            "v3 run JSON bundle does not exactly match the configured grid"
        )
    manifest = metadata.get("run_record_manifest")
    if (
        not isinstance(manifest, dict)
        or list(manifest) != sorted(manifest)
        or set(manifest) != set(expected_paths)
        or metadata.get("run_record_manifest_sha256") != sha256_json(manifest)
    ):
        raise ValueError("v3 run-record manifest is incomplete or has an invalid hash")
    actual_manifest = {
        name: file_sha256(actual_paths[name]) for name in sorted(actual_paths)
    }
    if manifest != actual_manifest:
        raise ValueError("v3 run JSON differs from the metadata manifest")

    with raw_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != RAW_FIELDS_V3:
            raise ValueError("v3 raw.csv header differs from the runner contract")
        raw_rows = list(reader)
    indexed_raw: dict[tuple[str, str, str, int], dict[str, str]] = {}
    for row in raw_rows:
        try:
            coordinate = (
                row["profile"],
                row["scenario"],
                row["condition"],
                int(row["i"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("v3 raw.csv has an invalid coordinate") from error
        if coordinate in indexed_raw:
            raise ValueError(f"duplicate v3 raw.csv coordinate: {coordinate}")
        indexed_raw[coordinate] = row
    if set(indexed_raw) != set(v3_grid_items(config)):
        raise ValueError("v3 raw.csv does not exactly match the configured grid")

    response_ids: set[str] = set()
    dialogues: set[str] = set()
    response_models: set[str] = set()
    system_fingerprints: set[str] = set()
    retry_rows: list[dict[str, Any]] = []
    exact_format_values: list[int] = []
    for name in sorted(expected_paths):
        coordinate, path = expected_paths[name]
        profile, scenario, condition, index = coordinate
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid v3 run JSON: {path}") from error
        try:
            validate_v3_output_contract(payload.get("output_contract"))
            provenance_value = payload.get("run_provenance")
            validate_v3_output_contract(
                provenance_value.get("output_contract")
                if isinstance(provenance_value, dict)
                else None
            )
        except ValueError as error:
            raise ValueError(f"v3 run has an invalid output_contract: {path}") from error
        (
            messages,
            intended,
            counterfactual,
            visible,
            counterpart,
            target_cefr,
        ) = expected_v3_messages(
            profile, scenario, condition, config["output_contract"]
        )
        prompt_hash = sha256_json(messages)
        recomputed_metrics = evaluate_dialogue(
            payload.get("dialogue", ""),
            target_cefr,
            intended,
            counterfactual_lesson=counterfactual,
            visible_lesson=visible,
        )
        recomputed_intended_audit = json.loads(
            json.dumps(
                lesson_selection_audit(
                    intended, V3_PROFILES[profile]["beliefs"], target_cefr
                )
            )
        )
        recomputed_counterfactual_audit = json.loads(
            json.dumps(
                lesson_selection_audit(
                    counterfactual,
                    V3_PROFILES[counterpart]["beliefs"],
                    target_cefr,
                )
            )
        )
        expected_provenance = build_v3_run_provenance(
            experiment_id=config["experiment_id"],
            profile=profile,
            scenario=scenario,
            condition=condition,
            index=index,
            model_name=model,
            endpoint=endpoint,
            generation_config=config["generation"],
            output_contract=config["output_contract"],
            config_sha256=config_hash,
            prompt_sha256=prompt_hash,
            git_revision_value=revision,
            source_sha256=current_sources,
        )
        fingerprint = run_fingerprint(expected_provenance)
        if payload.get("run_provenance") != expected_provenance:
            raise ValueError(f"v3 run provenance differs from reconstructed inputs: {path}")
        if not reusable_v3_run(
            path,
            coordinate=coordinate,
            experiment_id=config["experiment_id"],
            fingerprint=fingerprint,
        ):
            raise ValueError(f"v3 run fails reusable/provenance validation: {path}")
        expected_fields = {
            "schema_version": 4,
            "experiment_id": config["experiment_id"],
            "profile": profile,
            "profile_label": V3_PROFILES[profile].get("label", profile),
            "source_profile": profile,
            "counterfactual_profile": counterpart,
            "scenario": scenario,
            "condition": condition,
            "index": index,
            "target_cefr": target_cefr,
            "git_revision": revision,
            "output_contract": config["output_contract"],
            "messages": messages,
            "prompt_sha256": prompt_hash,
            "intended_lesson": intended,
            "counterfactual_lesson": counterfactual,
            "visible_lesson": visible,
            "eval_lesson_target_ids": [node["id"] for node in intended["targets"]],
            "metrics": recomputed_metrics,
            "intended_selection_audit": recomputed_intended_audit,
            "counterfactual_selection_audit": recomputed_counterfactual_audit,
            "run_fingerprint": fingerprint,
        }
        changed = [
            field
            for field, expected in expected_fields.items()
            if payload.get(field) != expected
        ]
        if changed:
            raise ValueError(
                f"v3 run content differs from reconstructed contract ({path}): "
                + ", ".join(changed)
            )
        computed_raw = {
            field: _csv_text(value) for field, value in raw_v3_row(path).items()
        }
        if indexed_raw[coordinate] != computed_raw:
            raise ValueError(f"v3 raw.csv differs from recomputed run row: {coordinate}")
        exact_format_values.append(int(computed_raw["format_exact_12_turn"]))

        generation = payload["generation"]
        response_id = generation.get("response_id")
        dialogue = payload.get("dialogue")
        response_model = generation.get("response_model")
        system_fingerprint = generation.get("system_fingerprint")
        if not isinstance(response_id, str) or not response_id or response_id in response_ids:
            raise ValueError(f"v3 response ids must be non-empty and unique: {path}")
        if not isinstance(dialogue, str) or dialogue in dialogues:
            raise ValueError(f"v3 dialogues must be non-empty and unique: {path}")
        if not isinstance(response_model, str) or not response_model:
            raise ValueError(f"v3 response_model must be non-empty: {path}")
        if not isinstance(system_fingerprint, str) or not system_fingerprint:
            raise ValueError(f"v3 system_fingerprint must be non-empty: {path}")
        response_ids.add(response_id)
        dialogues.add(dialogue)
        response_models.add(response_model)
        system_fingerprints.add(system_fingerprint)
        retry_rows.append(
            {
                "condition": condition,
                "attempt_count": generation["attempt_count"],
                "retry_counts": generation["retry_counts"],
            }
        )
    if len(response_models) != 1 or metadata.get("response_models") != sorted(response_models):
        raise ValueError("v3 response_model must be a metadata-bound singleton")
    if (
        len(system_fingerprints) != 1
        or metadata.get("system_fingerprints") != sorted(system_fingerprints)
    ):
        raise ValueError("v3 system_fingerprint must be a metadata-bound singleton")

    retry_audit = _retry_audit(retry_rows, config["conditions"])
    accepted_count = len(expected_paths)
    content_failure_count = retry_audit["all"][
        "content_validation_failure_count"
    ]
    attempt_level_output_contract_rate = accepted_count / (
        accepted_count + content_failure_count
    )
    attempt_level_by_condition = {
        condition: retry_audit["by_condition"][condition][
            "attempt_level_output_contract_rate"
        ]
        for condition in config["conditions"]
    }
    accepted_exact_12_turn_rate = sum(exact_format_values) / accepted_count
    format_gate_pass, format_gate_scope = v3_format_gate(
        config["stage"],
        accepted_exact_12_turn_rate=accepted_exact_12_turn_rate,
        attempt_level_output_contract_rate=attempt_level_output_contract_rate,
        attempt_level_output_contract_rate_by_condition=attempt_level_by_condition,
    )
    return {
        "record_count": len(expected_paths),
        "run_record_manifest_sha256": metadata["run_record_manifest_sha256"],
        "raw_csv_sha256": file_sha256(raw_path),
        "run_metadata_sha256": file_sha256(metadata_path),
        "response_models": sorted(response_models),
        "system_fingerprints": sorted(system_fingerprints),
        "retry_audit": retry_audit,
        "accepted_exact_12_turn_rate": accepted_exact_12_turn_rate,
        "attempt_level_output_contract_rate": attempt_level_output_contract_rate,
        "attempt_level_output_contract_rate_by_condition": (
            attempt_level_by_condition
        ),
        "format_gate_pass": format_gate_pass,
        "format_gate_scope": format_gate_scope,
        "attempt_level_output_contract_role": "diagnostic_no_automatic_threshold",
        "truncation_gate_pass": (
            retry_audit["all"]["finish_reason_length_count"] == 0
        ),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def enforce_v3_full_run_locks(config: dict[str, Any], config_path: Path) -> None:
    if config["stage"] != "full":
        return
    locks: dict[str, dict[str, Any]] = {}
    for field, label, expected_status in (
        ("protocol_lock_path", "v3 protocol lock", "locked"),
        ("pilot_approval_path", "v3 pilot approval", "approved"),
    ):
        configured = config.get(field)
        if not isinstance(configured, str) or not configured:
            raise ValueError(f"full v3 config requires {field}")
        path = ROOT / configured
        if not path.is_file():
            raise FileNotFoundError(f"missing {label}: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1 or payload.get("status") != expected_status:
            raise ValueError(
                f"{label} must be schema_version=1 and status={expected_status!r}"
            )
        if payload.get("full_config_sha256") != _sha256(config_path):
            raise ValueError(f"{label} is not bound to the full v3 config")
        locks[field] = payload

    def locked_file(payload: dict[str, Any], prefix: str, label: str) -> Path:
        value = payload.get(f"{prefix}_path")
        expected_hash = payload.get(f"{prefix}_sha256")
        if not isinstance(value, str) or not value or not isinstance(expected_hash, str):
            raise ValueError(f"{label} is missing its locked path/hash")
        path = Path(value)
        path = path if path.is_absolute() else ROOT / path
        if not path.is_file() or _sha256(path) != expected_hash:
            raise ValueError(f"{label} changed after the decision lock was written")
        return path

    protocol = locks["protocol_lock_path"]
    dev_config_path = locked_file(protocol, "dev_config", "v3 development config")
    dev_validation_path = locked_file(
        protocol, "dev_validation", "v3 development validation"
    )
    if load_v3_config(dev_config_path).get("stage") != "development":
        raise ValueError("v3 protocol lock does not reference a development config")
    dev_validation = json.loads(dev_validation_path.read_text(encoding="utf-8"))
    if (
        dev_validation.get("status") != "ready_for_author_approval"
        or dev_validation.get("technical_checks_pass") is not True
    ):
        raise ValueError("locked v3 development validation is no longer eligible")
    def validate_prior_run_metadata(
        validation_payload: dict[str, Any],
        validation_path: Path,
        prior_config_path: Path,
        expected_calls: int,
        label: str,
    ) -> None:
        metadata_path = validation_path.parent / "run_metadata.json"
        if (
            not metadata_path.is_file()
            or validation_payload.get("run_metadata_sha256") != _sha256(metadata_path)
        ):
            raise ValueError(f"{label} run metadata changed after validation")
        prior_config = load_v3_config(prior_config_path)
        if (
            prior_config["generation"] != config["generation"]
            or prior_config["output_contract"] != config["output_contract"]
            or prior_config["expected_calls"] != expected_calls
        ):
            raise ValueError(f"{label} provenance differs from the frozen full protocol")
        bundle = validate_v3_run_bundle(prior_config, prior_config_path)
        expected_validation = {
            "run_record_manifest_sha256": bundle[
                "run_record_manifest_sha256"
            ],
            "raw_csv_sha256": bundle["raw_csv_sha256"],
            "response_models": bundle["response_models"],
            "system_fingerprints": bundle["system_fingerprints"],
            "retry_audit_by_condition": bundle["retry_audit"]["by_condition"],
            "retry_audit_all": bundle["retry_audit"]["all"],
            "truncation_gate_pass": True,
            "format_gate_pass": True,
            "format_gate_scope": bundle["format_gate_scope"],
            "attempt_level_output_contract_role": bundle[
                "attempt_level_output_contract_role"
            ],
            "accepted_exact_12_turn_rate": bundle[
                "accepted_exact_12_turn_rate"
            ],
            "exact_12_turn_rate": bundle["accepted_exact_12_turn_rate"],
            "attempt_level_output_contract_rate": bundle[
                "attempt_level_output_contract_rate"
            ],
            "attempt_level_output_contract_rate_by_condition": bundle[
                "attempt_level_output_contract_rate_by_condition"
            ],
        }
        if any(
            validation_payload.get(field) != expected
            for field, expected in expected_validation.items()
        ):
            raise ValueError(f"{label} validation differs from its run bundle")

    validate_prior_run_metadata(
        dev_validation,
        dev_validation_path,
        dev_config_path,
        20,
        "v3 development run",
    )

    approval = locks["pilot_approval_path"]
    pilot_config_path = locked_file(approval, "pilot_config", "v3 pilot config")
    locked_pilot_validation = locked_file(
        approval, "pilot_validation", "v3 pilot validation"
    )
    quality_decision_path = locked_file(
        approval, "quality_decision", "v3 pilot quality decision"
    )
    pilot_config = load_v3_config(pilot_config_path)
    if pilot_config.get("stage") != "pilot":
        raise ValueError("v3 pilot approval does not reference a pilot config")
    pilot_validation = ROOT / str(config.get("pilot_validation_path", ""))
    if (
        not pilot_validation.is_file()
        or pilot_validation.resolve() != locked_pilot_validation.resolve()
        or approval.get("pilot_validation_sha256") != _sha256(pilot_validation)
    ):
        raise ValueError("v3 pilot approval is not bound to the current pilot validation")
    validation = json.loads(pilot_validation.read_text(encoding="utf-8"))
    if (
        validation.get("status") != "passed"
        or validation.get("completed") != 160
        or validation.get("expected") != 160
        or validation.get("error_count") != 0
        or validation.get("format_gate_pass") is not True
        or validation.get("truncation_gate_pass") is not True
    ):
        raise ValueError("v3 pilot validation has not passed every frozen gate")
    try:
        quality_decision = json.loads(
            quality_decision_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("invalid locked v3 pilot quality decision") from error
    if not isinstance(quality_decision, dict):
        raise ValueError("locked v3 pilot quality decision must be a JSON object")
    quality_approved_by = quality_decision.get("approved_by")
    schema_version = quality_decision.get("schema_version")
    dialogues_reviewed = quality_decision.get("dialogues_reviewed")
    if (
        isinstance(schema_version, bool)
        or schema_version != 1
        or quality_decision.get("status") != "approved"
        or quality_decision.get("content_quality_passed") is not True
        or quality_decision.get("experiment_id")
        != pilot_config["experiment_id"]
        or quality_decision.get("config_sha256")
        != _sha256(pilot_config_path)
        or quality_decision.get("pilot_validation_sha256")
        != _sha256(pilot_validation)
        or quality_decision.get("run_record_manifest_sha256")
        != validation.get("run_record_manifest_sha256")
        or isinstance(dialogues_reviewed, bool)
        or not isinstance(dialogues_reviewed, int)
        or dialogues_reviewed != 160
        or not isinstance(quality_approved_by, str)
        or not quality_approved_by.strip()
    ):
        raise ValueError(
            "locked v3 pilot quality decision is not eligible for full run"
        )
    expected_quality_summary = {
        "schema_version": schema_version,
        "status": quality_decision["status"],
        "content_quality_passed": quality_decision[
            "content_quality_passed"
        ],
        "experiment_id": quality_decision["experiment_id"],
        "approved_by": quality_approved_by.strip(),
        "dialogues_reviewed": dialogues_reviewed,
        "config_sha256": quality_decision["config_sha256"],
        "pilot_validation_sha256": quality_decision[
            "pilot_validation_sha256"
        ],
        "run_record_manifest_sha256": quality_decision[
            "run_record_manifest_sha256"
        ],
    }
    if approval.get("quality_decision_summary") != expected_quality_summary:
        raise ValueError(
            "v3 pilot approval quality decision summary is inconsistent"
        )
    validate_prior_run_metadata(
        validation,
        pilot_validation,
        pilot_config_path,
        160,
        "v3 pilot run",
    )


def enforce_v3_selector_review_gate(config: dict[str, Any]) -> Path | None:
    """Require the blinded selector review before the full generation run."""

    if config["stage"] != "full":
        return None
    configured = config.get("selector_review_summary_path")
    if not isinstance(configured, str) or not configured:
        raise ValueError("full v3 config requires selector_review_summary_path")
    summary_path = ROOT / configured
    final_manifest_path = summary_path.parent / "final_manifest.json"
    if not summary_path.is_file() or not final_manifest_path.is_file():
        raise FileNotFoundError(
            "v3 selector review is incomplete; summary and final_manifest are required"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    required_true = (
        "analysis_complete",
        "appropriateness_noninferiority_pass",
        "scenario_fit_noninferiority_pass",
        "agreement_gate_passed",
        "freeze_ready",
    )
    blockers = [field for field in required_true if summary.get(field) is not True]
    if summary.get("seed") != 20260710:
        blockers.append("seed")
    if summary.get("unresolved_adjudication_count") != 0:
        blockers.append("unresolved_adjudication_count")
    if summary.get("graph_missing_prerequisite_count") != 0:
        blockers.append("graph_missing_prerequisite_count")
    if blockers:
        raise RuntimeError(
            "v3 selector review has not passed the generation gate: "
            + ", ".join(blockers)
        )
    final_manifest = json.loads(final_manifest_path.read_text(encoding="utf-8"))
    if final_manifest.get("summary_sha256") != file_sha256(summary_path):
        raise ValueError("v3 selector final manifest is not bound to summary.json")
    if final_manifest.get("seed") != 20260710:
        raise ValueError("v3 selector final manifest seed mismatch")
    from experiments.analyze_v3_frontier_comparison import (
        frontier_analysis_source_sha256s,
        verify_v3_frontier_final_manifest,
    )

    verified_manifest = verify_v3_frontier_final_manifest(final_manifest_path)
    if verified_manifest.get("freeze_ready") is not True:
        raise RuntimeError("v3 selector final manifest is not freeze-ready")
    audit_configured = config.get("selector_audit_path")
    if not isinstance(audit_configured, str) or not audit_configured:
        raise ValueError("full v3 config requires selector_audit_path")
    audit_path = ROOT / audit_configured
    if not audit_path.is_file():
        raise FileNotFoundError(f"missing v3 selector audit: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if summary.get("selector_audit_sha256") != sha256_json(audit):
        raise ValueError("v3 selector review is not bound to the current 80-cell audit")
    if summary.get("analysis_source_sha256") != frontier_analysis_source_sha256s():
        raise ValueError("v3 selector review analysis sources changed after review")
    aggregate = audit.get("aggregate") if isinstance(audit, dict) else None
    if not isinstance(aggregate, dict):
        raise ValueError("v3 selector audit has no aggregate")
    stress = aggregate.get("prerequisite_gap", {}).get("flat", {})
    ordinary = aggregate.get("ordinary", {}).get("flat", {})
    if (
        audit.get("experiment_id") != config["experiment_id"]
        or aggregate.get("row_count") != 80
        or aggregate.get("graph_prerequisite_violation_count") != 0
        or ordinary.get("prerequisite_violation_count") != 0
        or int(stress.get("prerequisite_violation_count", 0)) <= 0
    ):
        raise RuntimeError("v3 selector audit did not pass the predeclared automatic gate")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config-v3.yaml"))
    parser.add_argument("--max-workers", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = load_v3_config(config_path)
    items = v3_grid_items(config)
    if args.dry_run:
        print(json.dumps({"experiment_id": config["experiment_id"], "stage": config["stage"], "calls": len(items)}, indent=2))
        return

    enforce_clean_git(config)
    mode_lock = enforce_mode_selection_lock(config)
    enforce_v3_full_run_locks(config, config_path)
    enforce_v3_selector_review_gate(config)
    load_generator_env()
    missing = [name for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "GENERATOR_MODEL") if not os.environ.get(name)]
    if missing:
        raise RuntimeError("missing generator environment variables: " + ", ".join(missing))
    endpoint = enforce_locked_generator_environment(
        mode_lock,
        generator_model=os.environ["GENERATOR_MODEL"],
        endpoint=os.environ["OPENAI_BASE_URL"],
    )
    endpoint = normalize_generator_endpoint(endpoint)
    os.environ["OPENAI_BASE_URL"] = endpoint
    revision = git_revision()
    if not revision:
        raise RuntimeError("cannot run v3 outside a Git revision")
    context = {
        "git_revision": revision,
        "config_sha256": file_sha256(config_path),
        "source_sha256": source_sha256s_v3(),
        "generation": config["generation"],
        "output_contract": config["output_contract"],
    }
    prompt_hashes = {
        (profile, scenario, condition): expected_v3_prompt_hash(
            profile, scenario, condition, config["output_contract"]
        )
        for profile, scenario, condition, _ in items
    }
    provenances = {
        item: build_v3_run_provenance(
            experiment_id=config["experiment_id"],
            profile=item[0],
            scenario=item[1],
            condition=item[2],
            index=item[3],
            model_name=os.environ["GENERATOR_MODEL"],
            endpoint=endpoint,
            generation_config=config["generation"],
            output_contract=config["output_contract"],
            config_sha256=context["config_sha256"],
            prompt_sha256=prompt_hashes[item[:3]],
            git_revision_value=revision,
            source_sha256=context["source_sha256"],
        )
        for item in items
    }
    runs_dir = ROOT / config["runs_dir"]
    raw_path = ROOT / config["results_raw"]
    rows: dict[int, dict[str, Any]] = {}
    paths: dict[int, Path] = {}
    pending: list[tuple[int, tuple[str, str, str, int]]] = []
    skipped = 0
    for number, item in enumerate(items):
        path = output_path_v3(runs_dir, *item)
        fingerprint = run_fingerprint(provenances[item])
        if not args.no_resume and reusable_v3_run(
            path,
            coordinate=item,
            experiment_id=config["experiment_id"],
            fingerprint=fingerprint,
        ):
            skipped += 1
            paths[number] = path
            rows[number] = raw_v3_row(path)
        else:
            pending.append((number, item))

    errors: list[dict[str, Any]] = []
    max_workers = args.max_workers or int(config.get("max_workers", 1))

    def run_item(numbered: tuple[int, tuple[str, str, str, int]]) -> tuple[int, Path]:
        number, item = numbered
        profile, scenario, condition, index = item
        return number, generate_one_v3(
            profile=profile,
            scenario=scenario,
            condition=condition,
            index=index,
            out_dir=runs_dir,
            experiment_id=config["experiment_id"],
            generation_config=config["generation"],
            output_contract=config["output_contract"],
            run_provenance=provenances[item],
        )

    if pending:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {executor.submit(run_item, item): item for item in pending}
            for future in as_completed(future_map):
                number, item = future_map[future]
                try:
                    _, path = future.result()
                    paths[number] = path
                    rows[number] = raw_v3_row(path)
                    print(f"[{len(paths)}/{len(items)}] complete {path.name}", flush=True)
                except Exception as error:
                    errors.append(
                        {
                            "number": number,
                            "profile": item[0],
                            "scenario": item[1],
                            "condition": item[2],
                            "i": item[3],
                            "error_type": type(error).__name__,
                            "error": str(error),
                            "traceback": traceback.format_exc(),
                        }
                    )
                _write_csv([rows[key] for key in sorted(rows)], raw_path, RAW_FIELDS_V3)

    _write_csv([rows[key] for key in sorted(rows)], raw_path, RAW_FIELDS_V3)
    error_path = raw_path.parent / "errors.csv"
    if errors:
        _write_csv(errors, error_path, list(errors[0]))
    elif error_path.exists():
        error_path.unlink()
    metadata_path = write_v3_metadata(
        config=config,
        config_path=config_path,
        paths=[paths[key] for key in sorted(paths)],
        skipped=skipped,
        errors=len(errors),
        context=context,
    )
    print(f"Wrote {raw_path} with {len(rows)} rows")
    print(f"Wrote {metadata_path}")
    if errors:
        raise SystemExit(f"{len(errors)} v3 generation calls failed; see {error_path}")


if __name__ == "__main__":
    main()
