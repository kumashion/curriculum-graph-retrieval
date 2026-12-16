"""Run the frozen personalization experiment grid, resumably and audibly."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import yaml

from experiments.analyze_frontier_review import (
    analyze_reviews,
    verify_final_review_manifest,
)
from generation.generate import (
    build_experimental_lessons,
    evaluate_dialogue,
    generate_one,
    git_revision,
    load_generator_env,
    messages_for,
    normalize_generation_config,
    output_path,
    sha256_json,
    weak_node_payload,
)


ROOT = Path(__file__).resolve().parents[1]
RAW_FIELDS = [
    "experiment_id",
    "profile",
    "source_profile",
    "counterfactual_profile",
    "scenario",
    "condition",
    "i",
    "target_cefr",
    "model_name",
    "prompt_sha256",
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

HASHED_INPUTS = [
    "data/cefr_lexicon.json",
    "data/grammar_constructions.json",
    "data/graph.json",
    "generation/prompts.py",
    "generation/generate.py",
    "learner/profiles.py",
    "retrieval/frontier.py",
    "eval/in_level.py",
    "eval/coverage.py",
    "eval/personalization.py",
    "eval/text.py",
    "experiments/run.py",
]
RUN_FINGERPRINT_SCHEMA_VERSION = 1
REQUIRED_GENERATION_METADATA = {
    "model_name",
    "response_model",
    "response_id",
    "base_url",
    "thinking",
    "reasoning_effort",
    "temperature",
    "top_p",
    "max_tokens",
    "timeout_seconds",
    "max_attempts",
    "attempt_count",
    "system_fingerprint",
    "finish_reason",
    "usage",
    "reasoning_present",
    "reasoning_length",
    "reasoning_sha256",
}
REQUIRED_RUN_FIELDS = {
    "schema_version",
    "experiment_id",
    "profile",
    "source_profile",
    "counterfactual_profile",
    "scenario",
    "condition",
    "index",
    "target_cefr",
    "generated_at",
    "git_revision",
    "generation",
    "messages",
    "prompt_sha256",
    "intended_lesson",
    "counterfactual_lesson",
    "visible_lesson",
    "dialogue",
    "metrics",
    "run_provenance",
    "run_fingerprint",
}
REQUIRED_RESUME_METRICS = {
    "in_level_rate_lower_bound",
    "same_cefr_counterfactual_selectivity",
    "intended_target_recall",
}


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    if not config.get("experiment_id"):
        raise ValueError("config must define a stable experiment_id")
    config["generation"] = normalize_generation_config(config.get("generation"))
    return config


def grid_items(config: dict[str, Any]) -> list[tuple[str, str, str, int]]:
    return [
        (profile, scenario, condition, index)
        for profile in config["profiles"]
        for scenario in config["scenarios"]
        for condition in config["conditions"]
        for index in range(int(config["n_per_cell"]))
    ]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_sha256s() -> dict[str, str]:
    missing = [relative for relative in HASHED_INPUTS if not (ROOT / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"missing fingerprint source inputs: {missing}")
    return {
        relative: file_sha256(ROOT / relative)
        for relative in HASHED_INPUTS
    }


def git_worktree_changes() -> list[str]:
    try:
        output = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("cannot inspect Git worktree state") from error
    return [line for line in output.splitlines() if line.strip()]


def enforce_clean_git(config: dict[str, Any]) -> None:
    if not config.get("require_clean_git"):
        return
    changes = git_worktree_changes()
    if changes:
        preview = ", ".join(changes[:5])
        raise RuntimeError(
            "experiment config requires a clean Git worktree; "
            f"commit or stash these changes first: {preview}"
        )


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid {label} JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")
    return payload


def normalize_generator_endpoint(value: Any) -> str:
    """Return a canonical API base URL without credentials or request parameters."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError("generator endpoint must be a non-empty URL")
    parsed = urlsplit(value.strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("generator endpoint must be an absolute HTTP(S) URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("generator endpoint must not contain userinfo")
    if parsed.query or parsed.fragment:
        raise ValueError("generator endpoint must not contain a query or fragment")
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("generator endpoint has an invalid port") from error
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    default_port = (parsed.scheme.lower(), port) in {("http", 80), ("https", 443)}
    netloc = host if port is None or default_port else f"{host}:{port}"
    path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme.lower(), netloc, path, "", ""))


def enforce_mode_selection_lock(config: dict[str, Any]) -> Path | None:
    """Verify the tracked decision lock against tracked mode-selection inputs."""

    required = config.get("mode_selection_lock_required", False)
    if type(required) is not bool:
        raise ValueError("mode_selection_lock_required must be true or false")
    if not required:
        return None
    configured_paths = {
        "lock": config.get("mode_selection_lock_path"),
        "config": config.get("mode_selection_config_path"),
        "record": config.get("mode_selection_record_path"),
    }
    if any(not isinstance(value, str) or not value.strip() for value in configured_paths.values()):
        raise ValueError(
            "mode-selection lock requires lock, config, and record paths"
        )
    lock_path = _project_path(str(configured_paths["lock"]))
    selection_config_path = _project_path(str(configured_paths["config"]))
    selection_record_path = _project_path(str(configured_paths["record"]))
    lock = _read_json_object(lock_path, "mode-selection lock")
    if lock.get("schema_version") != 1 or lock.get("status") != "locked":
        raise ValueError("mode-selection lock must have schema_version=1 and status='locked'")
    if lock.get("model_selection_record_status") != "LOCKED":
        raise ValueError("mode-selection lock must declare the record status as LOCKED")
    generator_model = lock.get("generator_model")
    if (
        not isinstance(generator_model, str)
        or not generator_model.strip()
        or generator_model != generator_model.strip()
    ):
        raise ValueError("mode-selection lock generator_model is invalid")
    locked_endpoint = lock.get("endpoint")
    if normalize_generator_endpoint(locked_endpoint) != locked_endpoint:
        raise ValueError("mode-selection lock endpoint is not canonical")

    selection_config = yaml.safe_load(selection_config_path.read_text(encoding="utf-8"))
    if not isinstance(selection_config, dict) or not selection_config.get("experiment_id"):
        raise ValueError("mode-selection config is invalid")
    selection_record = selection_record_path.read_text(encoding="utf-8")
    if re.search(r"\bPENDING\b", selection_record, flags=re.IGNORECASE):
        raise ValueError("mode-selection record still contains PENDING fields")
    if re.search(
        r"^Status:\s*(?:\*\*)?LOCKED(?:\*\*)?\s*$",
        selection_record,
        flags=re.IGNORECASE | re.MULTILINE,
    ) is None:
        raise ValueError("mode-selection record must contain a Status: LOCKED marker")
    exact_values = {
        "experiment_id": selection_config["experiment_id"],
        "mode_selection_config_sha256": file_sha256(selection_config_path),
        "model_selection_record_sha256": file_sha256(selection_record_path),
    }
    for field, expected in exact_values.items():
        if lock.get(field) != expected:
            raise ValueError(
                f"mode-selection lock {field} mismatch: expected {expected!r}"
            )
    selected_mode = lock.get("selected_mode")
    if selected_mode not in {"thinking", "nonthinking"}:
        raise ValueError("mode-selection lock selected_mode is invalid")
    record_mode_match = re.search(
        r"^\s*-\s*selected mode:\s*(?:\*\*)?`?"
        r"(thinking|nonthinking)`?(?:\*\*)?\s*$",
        selection_record,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if record_mode_match is None:
        raise ValueError("mode-selection record must contain a machine-readable selected mode")
    if record_mode_match.group(1).lower() != selected_mode:
        raise ValueError("mode-selection record and lock selected modes disagree")
    selected_generation = lock.get("selected_generation")
    try:
        normalized = normalize_generation_config(selected_generation)
    except ValueError as error:
        raise ValueError("mode-selection lock generation config is invalid") from error
    if selected_generation != normalized:
        raise ValueError("mode-selection lock generation config is not canonical")
    expected_thinking = "enabled" if selected_mode == "thinking" else "disabled"
    if normalized["thinking"] != expected_thinking:
        raise ValueError("mode-selection lock mode and generation config disagree")
    selection_modes = selection_config.get("modes")
    if not isinstance(selection_modes, dict) or selected_mode not in selection_modes:
        raise ValueError("mode-selection config does not define the selected mode")
    evaluated_generation = normalize_generation_config(selection_modes[selected_mode])
    if selection_modes[selected_mode] != evaluated_generation:
        raise ValueError("mode-selection config generation settings are not canonical")
    if normalized != evaluated_generation:
        raise ValueError(
            "mode-selection lock generation does not match the evaluated selected mode"
        )
    if normalized != config.get("generation"):
        raise ValueError(
            "experiment generation config does not match the locked selected mode"
        )
    return lock_path


def enforce_locked_generator_environment(
    mode_lock_path: Path | None,
    *,
    generator_model: str,
    endpoint: str,
) -> str:
    """Match the live generator identity to the evaluated, tracked decision."""

    normalized_endpoint = normalize_generator_endpoint(endpoint)
    if mode_lock_path is None:
        return normalized_endpoint
    lock = _read_json_object(mode_lock_path, "mode-selection lock")
    if generator_model != lock.get("generator_model"):
        raise RuntimeError(
            "GENERATOR_MODEL does not match the locked mode-selection model"
        )
    if normalized_endpoint != lock.get("endpoint"):
        raise RuntimeError(
            "OPENAI_BASE_URL does not match the locked mode-selection endpoint"
        )
    return normalized_endpoint


def enforce_pilot_approval_gate(
    config: dict[str, Any],
    mode_lock_path: Path | None,
) -> Path | None:
    """Verify a signed full-run approval against the exact validated pilot."""

    required = config.get("pilot_approval_required", False)
    if type(required) is not bool:
        raise ValueError("pilot_approval_required must be true or false")
    if not required:
        return None
    required_paths = {
        "approval": config.get("pilot_approval_path"),
        "pilot_config": config.get("pilot_config_path"),
        "pilot_validation": config.get("pilot_validation_path"),
    }
    if any(not isinstance(value, str) or not value.strip() for value in required_paths.values()):
        raise ValueError(
            "pilot approval requires approval, pilot config, and validation paths"
        )
    if mode_lock_path is None:
        raise ValueError("pilot approval requires a validated mode-selection lock")
    approval_path = _project_path(str(required_paths["approval"]))
    pilot_config_path = _project_path(str(required_paths["pilot_config"]))
    pilot_validation_path = _project_path(str(required_paths["pilot_validation"]))
    approval = _read_json_object(approval_path, "pilot approval")
    validation = _read_json_object(pilot_validation_path, "pilot validation")
    pilot_config = load_config(pilot_config_path)

    if approval.get("schema_version") != 1 or approval.get("status") != "approved":
        raise ValueError("pilot approval must have schema_version=1 and status='approved'")
    approved_by = approval.get("approved_by")
    if not isinstance(approved_by, str) or not approved_by.strip():
        raise ValueError("pilot approval requires a non-empty approved_by")
    approved_at = approval.get("approved_at_utc")
    if not isinstance(approved_at, str) or not approved_at.strip():
        raise ValueError("pilot approval requires approved_at_utc")
    try:
        parsed_timestamp = datetime.fromisoformat(approved_at.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("pilot approval approved_at_utc is invalid") from error
    if parsed_timestamp.tzinfo is None or parsed_timestamp.utcoffset() != timedelta(0):
        raise ValueError("pilot approval approved_at_utc must be a UTC timestamp")

    pilot_config_hash = file_sha256(pilot_config_path)
    mode_lock_hash = file_sha256(mode_lock_path)
    validation_hash = file_sha256(pilot_validation_path)
    exact_values = {
        "pilot_experiment_id": pilot_config["experiment_id"],
        "pilot_config_sha256": pilot_config_hash,
        "pilot_validation_sha256": validation_hash,
        "mode_selection_lock_sha256": mode_lock_hash,
    }
    for field, expected in exact_values.items():
        if approval.get(field) != expected:
            raise ValueError(f"pilot approval {field} mismatch: expected {expected!r}")
    if pilot_config["generation"] != config.get("generation"):
        raise ValueError("pilot and full generation configs must be identical")
    if len(grid_items(pilot_config)) != 200:
        raise ValueError("approved pilot config must define exactly 200 calls")

    validation_values = {
        "schema_version": 1,
        "status": "passed",
        "experiment_id": pilot_config["experiment_id"],
        "config_sha256": pilot_config_hash,
        "mode_selection_lock_sha256": mode_lock_hash,
        "expected_calls": 200,
        "completed_calls": 200,
        "error_count": 0,
        "shared_provenance_context_count": 1,
        "unique_run_fingerprint_count": 200,
        "raw_row_count": 200,
    }
    for field, expected in validation_values.items():
        if validation.get(field) != expected:
            raise ValueError(
                f"pilot validation {field} mismatch: expected {expected!r}"
            )
    for field in (
        "shared_provenance_context_sha256",
        "run_metadata_sha256",
        "raw_csv_sha256",
        "record_manifest_sha256",
    ):
        value = validation.get(field)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"pilot validation {field} is not a SHA-256 digest")
    shared_context = validation.get("shared_provenance_context")
    if not isinstance(shared_context, dict):
        raise ValueError("pilot validation is missing shared_provenance_context")
    if sha256_json(shared_context) != validation["shared_provenance_context_sha256"]:
        raise ValueError("pilot validation shared provenance context hash mismatch")
    mode_lock = _read_json_object(mode_lock_path, "mode-selection lock")
    context_values = {
        "model_name": mode_lock.get("generator_model"),
        "endpoint": mode_lock.get("endpoint"),
        "generation": config.get("generation"),
        "config_sha256": pilot_config_hash,
        "source_sha256": source_sha256s(),
    }
    for field, expected in context_values.items():
        if shared_context.get(field) != expected:
            raise ValueError(
                f"pilot validation shared provenance {field} mismatch"
            )
    format_summary = validation.get("format_adherence")
    rate = format_summary.get("rate") if isinstance(format_summary, dict) else None
    adherent_count = (
        format_summary.get("adherent_count")
        if isinstance(format_summary, dict)
        else None
    )
    if (
        not isinstance(format_summary, dict)
        or format_summary.get("passed") is not True
        or format_summary.get("required_rate") != 0.95
        or format_summary.get("turn_count_min") != 10
        or format_summary.get("turn_count_max") != 14
        or isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or not math.isfinite(float(rate))
        or not 0.95 <= float(rate) <= 1.0
        or isinstance(adherent_count, bool)
        or not isinstance(adherent_count, int)
        or not 190 <= adherent_count <= 200
        or float(rate) != adherent_count / 200
    ):
        raise ValueError("pilot validation format-adherence gate did not pass")
    return approval_path


def enforce_frontier_review_gate(config: dict[str, Any]) -> Path | None:
    """Recompute the trained-reviewer frontier gate before generation."""

    required = config.get("frontier_review_required", False)
    if type(required) is not bool:
        raise ValueError("frontier_review_required must be true or false")
    if not required:
        return None
    configured = config.get("frontier_review_dir")
    if not isinstance(configured, str) or not configured.strip():
        raise ValueError("frontier_review_required needs frontier_review_dir")
    review_dir = Path(configured)
    if not review_dir.is_absolute():
        review_dir = ROOT / review_dir
    required_paths = {
        "r1": review_dir / "frontier_review_R1.csv",
        "r2": review_dir / "frontier_review_R2.csv",
        "manifest": review_dir / "frontier_review_manifest.json",
        "final_manifest": review_dir / "frontier_review_final_manifest.json",
        "summary": review_dir / "frontier_review_summary.json",
        "detail": review_dir / "frontier_review_summary.csv",
        "queue": review_dir / "frontier_adjudication_queue.csv",
    }
    missing = [str(path) for path in required_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "frontier review gate is incomplete; missing: " + ", ".join(missing)
        )
    computed, _, _ = analyze_reviews(
        required_paths["r1"],
        required_paths["r2"],
        adjudication_path=required_paths["queue"],
    )
    finalized = verify_final_review_manifest(required_paths["final_manifest"])
    stored = json.loads(required_paths["summary"].read_text(encoding="utf-8"))
    if stored != computed:
        raise ValueError(
            "stored frontier review summary does not match the reviewer packets, "
            "adjudication, and current graph"
        )
    if computed.get("generation_ready") is not True:
        blockers = computed.get("generation_ready_blockers") or []
        raise RuntimeError(
            "frontier review has not passed the generation gate: "
            + ", ".join(str(value) for value in blockers)
        )
    if finalized.get("generation_ready") is not True:
        raise RuntimeError("final frontier review manifest is not generation-ready")
    return review_dir


def build_run_provenance(
    *,
    experiment_id: str,
    profile: str,
    scenario: str,
    condition: str,
    index: int,
    model_name: str,
    endpoint: str,
    generation_config: dict[str, Any],
    config_sha256: str,
    prompt_sha256: str,
    git_revision_value: str,
    source_sha256: dict[str, str],
) -> dict[str, Any]:
    """Return every immutable input covered by a run fingerprint."""

    if not model_name or not endpoint or not git_revision_value:
        raise ValueError("run provenance requires model, endpoint, and git revision")
    if not config_sha256 or not prompt_sha256 or not source_sha256:
        raise ValueError("run provenance requires config, prompt, and source hashes")
    return {
        "schema_version": RUN_FINGERPRINT_SCHEMA_VERSION,
        "coordinate": {
            "experiment_id": experiment_id,
            "profile": profile,
            "scenario": scenario,
            "condition": condition,
            "index": index,
        },
        "model_name": model_name,
        "endpoint": endpoint,
        "generation": normalize_generation_config(generation_config),
        "config_sha256": config_sha256,
        "prompt_sha256": prompt_sha256,
        "git_revision": git_revision_value,
        "source_sha256": dict(sorted(source_sha256.items())),
    }


def run_fingerprint(provenance: dict[str, Any]) -> str:
    return sha256_json(provenance)


def expected_prompt_hash(profile: str, scenario: str, condition: str) -> str:
    intended, counterfactual, code, _, target_cefr = build_experimental_lessons(
        profile, scenario
    )
    messages, _ = messages_for(
        condition,
        scenario,
        target_cefr,
        intended,
        counterfactual,
        weak_node_payload(code),
    )
    return sha256_json(messages)


def reusable_run(
    path: Path,
    *,
    experiment_id: str,
    profile: str,
    scenario: str,
    condition: str,
    index: int,
    run_fingerprint_value: str | None = None,
    model_name: str | None = None,
    prompt_hash: str | None = None,
) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not run_fingerprint_value:
        return False
    if not REQUIRED_RUN_FIELDS.issubset(payload):
        return False
    if not all(
        [
            payload.get("schema_version") == 2,
            payload.get("experiment_id") == experiment_id,
            payload.get("profile") == profile,
            payload.get("scenario") == scenario,
            payload.get("condition") == condition,
            payload.get("index") == index,
        ]
    ):
        return False
    provenance = payload.get("run_provenance")
    generation = payload.get("generation")
    messages = payload.get("messages")
    metrics = payload.get("metrics")
    if not isinstance(provenance, dict) or not isinstance(generation, dict):
        return False
    if not isinstance(messages, list) or not messages:
        return False
    if not isinstance(metrics, dict) or not REQUIRED_RESUME_METRICS.issubset(metrics):
        return False
    if not isinstance(payload.get("dialogue"), str) or not payload["dialogue"].strip():
        return False
    if not REQUIRED_GENERATION_METADATA.issubset(generation):
        return False

    fingerprint = run_fingerprint(provenance)
    if fingerprint != run_fingerprint_value or payload.get("run_fingerprint") != fingerprint:
        return False
    coordinate = {
        "experiment_id": experiment_id,
        "profile": profile,
        "scenario": scenario,
        "condition": condition,
        "index": index,
    }
    if provenance.get("coordinate") != coordinate:
        return False
    prompt_sha256 = payload.get("prompt_sha256")
    if (
        prompt_sha256 != provenance.get("prompt_sha256")
        or prompt_sha256 != sha256_json(messages)
    ):
        return False
    if payload.get("git_revision") != provenance.get("git_revision"):
        return False

    try:
        generation_config = normalize_generation_config(provenance.get("generation"))
    except ValueError:
        return False
    if generation.get("model_name") != provenance.get("model_name"):
        return False
    if generation.get("base_url") != provenance.get("endpoint"):
        return False
    if generation.get("thinking") != generation_config["thinking"]:
        return False
    if generation.get("reasoning_effort") != generation_config["reasoning_effort"]:
        return False
    if generation.get("temperature") != generation_config["temperature"]:
        return False
    if generation.get("top_p") != generation_config["top_p"]:
        return False
    for metadata_field, config_field in (
        ("max_tokens", "max_tokens"),
        ("timeout_seconds", "timeout_seconds"),
        ("max_attempts", "max_attempts"),
    ):
        if generation.get(metadata_field) != generation_config[config_field]:
            return False
    attempt_count = generation.get("attempt_count")
    if (
        isinstance(attempt_count, bool)
        or not isinstance(attempt_count, int)
        or not 1 <= attempt_count <= generation_config["max_attempts"]
    ):
        return False
    if generation.get("finish_reason") != "stop":
        return False

    reasoning_present = generation.get("reasoning_present")
    reasoning_length = generation.get("reasoning_length")
    reasoning_sha256 = generation.get("reasoning_sha256")
    if not isinstance(reasoning_present, bool):
        return False
    if isinstance(reasoning_length, bool) or not isinstance(reasoning_length, int):
        return False
    if reasoning_present:
        if reasoning_length <= 0 or not isinstance(reasoning_sha256, str):
            return False
        if len(reasoning_sha256) != 64:
            return False
    elif reasoning_length != 0 or reasoning_sha256 is not None:
        return False
    return True


def ensure_metrics(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics") or {}
    required = {
        "in_level_rate_lower_bound",
        "same_cefr_counterfactual_selectivity",
        "intended_target_recall",
    }
    if required.issubset(metrics):
        return payload

    intended = payload.get("intended_lesson") or payload.get("lesson")
    counterfactual = payload.get("counterfactual_lesson")
    visible = payload.get("visible_lesson")
    if intended is None or counterfactual is None:
        intended, counterfactual, _, _, _ = build_experimental_lessons(
            payload["profile"], payload["scenario"]
        )
    payload["metrics"] = evaluate_dialogue(
        payload["dialogue"],
        payload["target_cefr"],
        intended,
        counterfactual_lesson=counterfactual,
        visible_lesson=visible,
    )
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def raw_row(path: Path) -> dict[str, Any]:
    payload = ensure_metrics(path)
    metrics = payload["metrics"]
    generation = payload.get("generation") or {}
    row = {
        "experiment_id": payload.get("experiment_id"),
        "profile": payload["profile"],
        "source_profile": payload.get("source_profile", payload["profile"]),
        "counterfactual_profile": payload.get("counterfactual_profile"),
        "scenario": payload["scenario"],
        "condition": payload["condition"],
        "i": payload["index"],
        "target_cefr": payload["target_cefr"],
        "model_name": generation.get("model_name"),
        "prompt_sha256": payload.get("prompt_sha256"),
    }
    for field in RAW_FIELDS:
        if field not in row:
            row[field] = metrics.get(field, "")
    return row


def write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def package_versions() -> dict[str, str | None]:
    packages = ["networkx", "spacy", "scipy", "openai", "rdflib", "wordfreq"]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def write_metadata(
    paths: list[Path],
    metadata_path: Path,
    config_path: Path,
    config: dict[str, Any],
    total_calls: int,
    skipped_calls: int,
    error_count: int,
    run_context: dict[str, Any] | None = None,
) -> None:
    response_models = sorted(
        {
            (json.loads(path.read_text(encoding="utf-8")).get("generation") or {}).get(
                "response_model"
            )
            for path in paths
            if path.exists()
        }
        - {None}
    )
    context = run_context or {
        "git_revision": git_revision(),
        "config_sha256": file_sha256(config_path),
        "source_sha256": source_sha256s(),
        "generation": normalize_generation_config(config.get("generation")),
    }
    payload = {
        "written_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": config["experiment_id"],
        "generator_model": os.environ.get("GENERATOR_MODEL"),
        "openai_base_url": os.environ.get("OPENAI_BASE_URL"),
        "response_models": response_models,
        "git_revision": context["git_revision"],
        "config_path": str(config_path.resolve()),
        "config_sha256": context["config_sha256"],
        "source_sha256": context["source_sha256"],
        "generation": context["generation"],
        "run_fingerprint_schema_version": RUN_FINGERPRINT_SCHEMA_VERSION,
        "package_versions": package_versions(),
        "profiles": config["profiles"],
        "scenarios": config["scenarios"],
        "conditions": config["conditions"],
        "n_per_cell": int(config["n_per_cell"]),
        "max_workers": int(config.get("max_workers", 1)),
        "total_grid_calls": total_calls,
        "skipped_valid_existing_files": skipped_calls,
        "completed_files": len(paths),
        "error_count": error_count,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config.yaml"))
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    enforce_clean_git(config)
    mode_lock_path = enforce_mode_selection_lock(config)
    enforce_pilot_approval_gate(config, mode_lock_path)
    enforce_frontier_review_gate(config)
    load_generator_env()
    missing_environment = [
        name
        for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "GENERATOR_MODEL")
        if not os.environ.get(name)
    ]
    if missing_environment:
        raise RuntimeError(
            "missing generator environment variables: "
            + ", ".join(missing_environment)
        )
    model_name = os.environ["GENERATOR_MODEL"]
    endpoint = enforce_locked_generator_environment(
        mode_lock_path,
        generator_model=model_name,
        endpoint=os.environ["OPENAI_BASE_URL"],
    )
    os.environ["OPENAI_BASE_URL"] = endpoint
    current_git_revision = git_revision()
    if not current_git_revision:
        raise RuntimeError("cannot run a frozen experiment outside a Git revision")
    run_context = {
        "git_revision": current_git_revision,
        "config_sha256": file_sha256(config_path),
        "source_sha256": source_sha256s(),
        "generation": config["generation"],
    }

    runs_dir = ROOT / config.get("runs_dir", "runs")
    raw_path = ROOT / config.get("results_raw", "results/raw.csv")
    result_dir = raw_path.parent
    metadata_path = result_dir / "run_metadata.json"
    error_path = result_dir / "errors.csv"
    items = grid_items(config)
    max_workers = args.max_workers or int(config.get("max_workers", 1))
    total_calls = len(items)
    prompt_hashes = {
        (profile, scenario, condition): expected_prompt_hash(profile, scenario, condition)
        for profile in config["profiles"]
        for scenario in config["scenarios"]
        for condition in config["conditions"]
    }
    provenances = {
        (profile, scenario, condition, index): build_run_provenance(
            experiment_id=config["experiment_id"],
            profile=profile,
            scenario=scenario,
            condition=condition,
            index=index,
            model_name=model_name,
            endpoint=endpoint,
            generation_config=config["generation"],
            config_sha256=run_context["config_sha256"],
            prompt_sha256=prompt_hashes[(profile, scenario, condition)],
            git_revision_value=current_git_revision,
            source_sha256=run_context["source_sha256"],
        )
        for profile, scenario, condition, index in items
    }

    rows_by_order: dict[int, dict[str, Any]] = {}
    completed_paths: list[Path] = []
    errors: list[dict[str, Any]] = []
    skipped = 0
    pending = []
    for number, (profile, scenario, condition, index) in enumerate(items, start=1):
        path = output_path(runs_dir, profile, scenario, condition, index)
        provenance = provenances[(profile, scenario, condition, index)]
        can_reuse = reusable_run(
            path,
            experiment_id=config["experiment_id"],
            profile=profile,
            scenario=scenario,
            condition=condition,
            index=index,
            run_fingerprint_value=run_fingerprint(provenance),
        )
        if can_reuse and not args.no_resume:
            skipped += 1
            rows_by_order[number] = raw_row(path)
            completed_paths.append(path)
        else:
            pending.append((number, profile, scenario, condition, index))

    print(
        f"experiment_id={config['experiment_id']} model={model_name} calls={total_calls} "
        f"reused={skipped} new={len(pending)} workers={max_workers}",
        flush=True,
    )

    def run_item(item: tuple[int, str, str, str, int]) -> tuple[int, Path]:
        number, profile, scenario, condition, index = item
        provenance = provenances[(profile, scenario, condition, index)]
        generated_path = generate_one(
            profile=profile,
            scenario=scenario,
            condition=condition,
            index=index,
            out_dir=runs_dir,
            evaluate=True,
            experiment_id=config["experiment_id"],
            generation_config=config["generation"],
            run_provenance=provenance,
        )
        return number, generated_path

    if pending:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_items = {executor.submit(run_item, item): item for item in pending}
            for future in as_completed(future_items):
                item = future_items[future]
                number, profile, scenario, condition, index = item
                try:
                    _, path = future.result()
                    rows_by_order[number] = raw_row(path)
                    completed_paths.append(path)
                    print(f"[{len(completed_paths)}/{total_calls}] complete {path.name}", flush=True)
                except Exception as error:  # preserve the rest of a costly batch
                    errors.append(
                        {
                            "number": number,
                            "profile": profile,
                            "scenario": scenario,
                            "condition": condition,
                            "i": index,
                            "error_type": type(error).__name__,
                            "error": str(error),
                            "traceback": traceback.format_exc(),
                        }
                    )
                rows = [rows_by_order[key] for key in sorted(rows_by_order)]
                write_csv(rows, raw_path, RAW_FIELDS)

    rows = [rows_by_order[key] for key in sorted(rows_by_order)]
    write_csv(rows, raw_path, RAW_FIELDS)
    if errors:
        write_csv(errors, error_path, list(errors[0]))
    elif error_path.exists():
        error_path.unlink()
    write_metadata(
        completed_paths,
        metadata_path,
        config_path,
        {**config, "max_workers": max_workers},
        total_calls,
        skipped,
        len(errors),
        run_context,
    )
    print(f"Wrote {raw_path} with {len(rows)} rows", flush=True)
    print(f"Wrote {metadata_path}", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} generation calls failed; see {error_path}")


if __name__ == "__main__":
    main()
