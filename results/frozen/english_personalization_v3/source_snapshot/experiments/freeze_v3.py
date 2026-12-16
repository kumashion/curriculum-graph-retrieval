"""Freeze v3 evidence only after every generation and human gate passes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.analyze_annotations_v3 import (
    NATURALNESS_QWK_GATE,
    TARGET_AC1_GATE,
    build_v3_automatic_proxy_comparison,
    build_v3_adjudication_queue,
    build_v3_agreement,
    build_v3_human_condition_summary,
    build_v3_human_outcomes,
    build_v3_human_target_decisions,
    build_v3_review_manifest,
    build_v3_secondary_comparisons,
    human_analysis_source_sha256s_v3,
    paired_unit_bootstrap,
    validate_v3_annotation_inputs,
)
from experiments.analyze_v3 import read_v3_raw, validate_v3_raw_grid
from experiments.export_annotations_v3 import (
    build_v3_annotation_materials,
    load_v3_run_grid,
    select_v3_human_sample,
)
from experiments.run import enforce_clean_git, run_fingerprint
from experiments.run_v3 import (
    HASHED_INPUTS_V3,
    enforce_v3_full_run_locks,
    enforce_v3_selector_review_gate,
    file_sha256,
    load_v3_config,
    reusable_v3_run,
    source_sha256s_v3,
    validate_v3_run_bundle,
)
from generation.generate import sha256_json
from generation.generate_v3 import expected_v3_messages
from generation.prompts_v3 import V3_OUTPUT_CONTRACT
from experiments.review_markdown_v3 import (
    PLAIN_REVIEW_FORMAT,
    PLAIN_REVIEW_VERSION,
    TARGET_JUDGMENT_FIELD,
    validate_completed_v3_markdown_review,
    validate_v3_adjudication_markdown,
)


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_RESULT_FILES_V3 = (
    "raw.csv",
    "run_metadata.json",
    "v3_summary.json",
    "condition_summary.csv",
    "automatic_comparisons.csv",
    "analysis_protocol.json",
    "runtime_cache_duplicate_audit.json",
)
REQUIRED_HUMAN_FILES_V3 = (
    "agreement.csv",
    "adjudication_queue.json",
    "human_outcomes.csv",
    "human_target_decisions.csv",
    "human_condition_summary.csv",
    "confirmatory_comparisons.csv",
    "secondary_comparisons.csv",
    "automatic_proxy_comparison.csv",
    "human_summary.json",
)
PUBLIC_REVIEW_MANIFEST_SCHEMA_V3 = 1
V3_REVIEW_MANIFEST_FILENAME = "review_manifest.json"
V3_PLAIN_ADJUDICATION_TEMPLATE = "adjudication.md"
V3_PLAIN_REVIEW_PUBLIC_FILES = frozenset(
    {
        "review_R1.md",
        "review_R2.md",
        "completed/review_R1_completed.md",
        "completed/review_R2_completed.md",
    }
)
V3_PLAIN_REVIEW_LOCAL_ONLY_FILES = frozenset({"README.md"})
V3_RUN_TOP_LEVEL_FIELDS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "profile",
        "profile_label",
        "source_profile",
        "counterfactual_profile",
        "scenario",
        "condition",
        "index",
        "target_cefr",
        "generated_at",
        "git_revision",
        "generation",
        "output_contract",
        "messages",
        "prompt_sha256",
        "intended_lesson",
        "counterfactual_lesson",
        "visible_lesson",
        "intended_selection_audit",
        "counterfactual_selection_audit",
        "eval_lesson_target_ids",
        "dialogue",
        "metrics",
        "run_provenance",
        "run_fingerprint",
    }
)
V3_GENERATION_FIELDS = frozenset(
    {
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
        "content_validation_failures",
        "retry_counts",
        "final_request_elapsed_seconds",
        "total_call_elapsed_seconds",
        "system_fingerprint",
        "finish_reason",
        "usage",
        "reasoning_present",
        "reasoning_length",
        "reasoning_sha256",
    }
)
V3_USAGE_FIELDS = frozenset(
    {
        "completion_tokens",
        "prompt_tokens",
        "total_tokens",
        "completion_tokens_details",
        "prompt_tokens_details",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    }
)
V3_COMPLETION_TOKEN_DETAIL_FIELDS = frozenset(
    {
        "accepted_prediction_tokens",
        "audio_tokens",
        "reasoning_tokens",
        "rejected_prediction_tokens",
    }
)
V3_PROMPT_TOKEN_DETAIL_FIELDS = frozenset({"audio_tokens", "cached_tokens"})
SOURCE_SNAPSHOT_V3 = (
    "data/v3_scenarios.json",
    "learner/profiles_v3.py",
    "retrieval/frontier_v3.py",
    "generation/prompts_v3.py",
    "generation/generate_v3.py",
    "experiments/run_v3.py",
    "experiments/audit_v3_selectors.py",
    "experiments/export_v3_frontier_comparison.py",
    "experiments/analyze_v3_frontier_comparison.py",
    "experiments/lock_v3_protocol.py",
    "experiments/analyze_v3.py",
    "experiments/audit_v3_runtime.py",
    "experiments/export_annotations_v3.py",
    "experiments/review_markdown_v3.py",
    "experiments/analyze_annotations_v3.py",
    "experiments/analyze_annotations.py",
    "experiments/freeze_v3.py",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _validate_csv_rows(
    path: Path, expected_rows: list[dict[str, Any]], label: str
) -> None:
    fields: list[str] = []
    for row in expected_rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    expected = [
        {
            key: "" if row.get(key) is None else str(row.get(key))
            for key in fields
        }
        for row in expected_rows
    ]
    if _read_csv(path) != expected:
        raise ValueError(f"stored v3 {label} differs from recomputed evidence")


def _validate_annotation_export_revision(manifest: dict[str, Any]) -> None:
    revision = manifest.get("export_git_revision")
    source_map = manifest.get("export_source_sha256")
    if (
        not isinstance(revision, str)
        or not revision
        or not isinstance(source_map, dict)
        or not source_map
    ):
        raise ValueError("v3 annotation export revision binding is missing")
    result = subprocess.run(
        ["git", "diff", "--quiet", revision, "--", *source_map],
        cwd=ROOT,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(
            "v3 annotation export sources differ from their recorded Git revision"
        )


def _validate_v3_reliability_summary(
    summary: dict[str, Any], naturalness_qwk: float, target_ac1: float
) -> None:
    expected_benchmarks_met = (
        math.isfinite(naturalness_qwk)
        and naturalness_qwk >= NATURALNESS_QWK_GATE
        and target_ac1 >= TARGET_AC1_GATE
    )
    try:
        stored_naturalness_qwk = float(summary.get("naturalness_qwk"))
        stored_target_ac1 = float(summary.get("target_indicator_ac1"))
    except (TypeError, ValueError) as error:
        raise ValueError("v3 human reliability summary is not numeric") from error
    qwk_matches = stored_naturalness_qwk == naturalness_qwk or (
        math.isnan(stored_naturalness_qwk) and math.isnan(naturalness_qwk)
    )
    if (
        not qwk_matches
        or stored_target_ac1 != target_ac1
        or summary.get("naturalness_qwk_gate") != NATURALNESS_QWK_GATE
        or summary.get("target_indicator_ac1_gate") != TARGET_AC1_GATE
        or summary.get("reviewer_agreement_benchmarks_met")
        is not expected_benchmarks_met
        or summary.get("reviewer_repeat_review_required") is not False
    ):
        raise ValueError("v3 human reliability summary differs from recomputed evidence")


def validate_v3_run_privacy_schema(
    payload: dict[str, Any], path: Path
) -> dict[str, Any]:
    """Allow hashed reasoning metadata while rejecting raw/extra response fields."""

    if set(payload) != V3_RUN_TOP_LEVEL_FIELDS:
        raise ValueError(f"v3 run has unexpected top-level fields: {path}")
    generation = payload.get("generation")
    if not isinstance(generation, dict) or set(generation) != V3_GENERATION_FIELDS:
        raise ValueError(f"v3 run generation metadata is not privacy-safe: {path}")
    usage = generation.get("usage")
    completion_details = (
        usage.get("completion_tokens_details") if isinstance(usage, dict) else None
    )
    prompt_details = (
        usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
    )
    reasoning_sha256 = generation.get("reasoning_sha256")
    if (
        not isinstance(usage, dict)
        or set(usage) != V3_USAGE_FIELDS
        or not isinstance(completion_details, dict)
        or set(completion_details) != V3_COMPLETION_TOKEN_DETAIL_FIELDS
        or not isinstance(prompt_details, dict)
        or set(prompt_details) != V3_PROMPT_TOKEN_DETAIL_FIELDS
        or type(generation.get("reasoning_present")) is not bool
        or isinstance(generation.get("reasoning_length"), bool)
        or not isinstance(generation.get("reasoning_length"), int)
        or generation["reasoning_length"] < 0
        or not isinstance(reasoning_sha256, str)
        or len(reasoning_sha256) != 64
        or any(character not in "0123456789abcdef" for character in reasoning_sha256)
    ):
        raise ValueError(f"v3 run generation metadata is not privacy-safe: {path}")
    return generation


def validate_v3_run_protocol_content(
    payload: dict[str, Any], coordinate: tuple[str, str, str, int]
) -> str:
    """Bind a stored run to the current deterministic prompt/retrieval contract."""

    profile, scenario, condition, _ = coordinate
    (
        expected_messages,
        expected_intended,
        expected_counterfactual,
        expected_visible,
        expected_counterpart,
        expected_cefr,
    ) = expected_v3_messages(profile, scenario, condition)
    expected_fields = {
        "source_profile": profile,
        "counterfactual_profile": expected_counterpart,
        "target_cefr": expected_cefr,
        "messages": expected_messages,
        "intended_lesson": expected_intended,
        "counterfactual_lesson": expected_counterfactual,
        "visible_lesson": expected_visible,
        "output_contract": V3_OUTPUT_CONTRACT,
    }
    changed = [
        field
        for field, expected in expected_fields.items()
        if payload.get(field) != expected
    ]
    if changed:
        raise ValueError(
            "v3 run differs from the frozen prompt/retrieval contract: "
            + ", ".join(changed)
        )
    return sha256_json(expected_messages)


def validate_v3_run_provenance(
    config: dict[str, Any],
    config_path: Path,
    runs_dir: Path,
    metadata: dict[str, Any],
) -> list[Path]:
    indexed = load_v3_run_grid(config, runs_dir)
    if len(indexed) != 800:
        raise ValueError(f"v3 freeze requires 800 runs, found {len(indexed)}")
    model_endpoint_generation: set[str] = set()
    response_ids: set[str] = set()
    dialogues: set[str] = set()
    source_maps: set[str] = set()
    records: list[Path] = []
    for coordinate, record in indexed.items():
        payload = record["payload"]
        path = record["path"]
        generation = validate_v3_run_privacy_schema(payload, path)
        provenance = payload.get("run_provenance")
        if generation.get("finish_reason") != "stop":
            raise ValueError(f"v3 run does not finish with stop: {path}")
        if not isinstance(provenance, dict):
            raise ValueError(f"v3 run has no strict provenance: {path}")
        expected_prompt_hash = validate_v3_run_protocol_content(payload, coordinate)
        expected_coordinate = {
            "experiment_id": config["experiment_id"],
            "profile": coordinate[0],
            "scenario": coordinate[1],
            "condition": coordinate[2],
            "index": coordinate[3],
        }
        if provenance.get("coordinate") != expected_coordinate:
            raise ValueError(f"v3 provenance coordinate mismatch: {path}")
        fingerprint = run_fingerprint(provenance)
        if payload.get("run_fingerprint") != fingerprint:
            raise ValueError(f"v3 run fingerprint mismatch: {path}")
        if not reusable_v3_run(
            path,
            coordinate=coordinate,
            experiment_id=config["experiment_id"],
            fingerprint=fingerprint,
        ):
            raise ValueError(f"v3 run fails strict resume/provenance validation: {path}")
        if payload.get("prompt_sha256") != expected_prompt_hash:
            raise ValueError(f"v3 prompt hash mismatch: {path}")
        if provenance.get("prompt_sha256") != payload.get("prompt_sha256"):
            raise ValueError(f"v3 provenance prompt hash mismatch: {path}")
        if provenance.get("config_sha256") != file_sha256(config_path):
            raise ValueError(f"v3 run config hash mismatch: {path}")
        if provenance.get("git_revision") != payload.get("git_revision"):
            raise ValueError(f"v3 run Git revision mismatch: {path}")
        source_maps.add(json.dumps(provenance.get("source_sha256"), sort_keys=True))
        model_endpoint_generation.add(
            json.dumps(
                {
                    "model": provenance.get("model_name"),
                    "endpoint": provenance.get("endpoint"),
                    "generation": provenance.get("generation"),
                    "output_contract": provenance.get("output_contract"),
                    "git_revision": provenance.get("git_revision"),
                },
                sort_keys=True,
            )
        )
        response_id = generation.get("response_id")
        if not isinstance(response_id, str) or not response_id or response_id in response_ids:
            raise ValueError(f"v3 response ids must be non-empty and unique: {path}")
        response_ids.add(response_id)
        dialogue = payload["dialogue"].strip()
        if dialogue in dialogues:
            raise ValueError(f"v3 dialogues must be unique: {path}")
        dialogues.add(dialogue)
        records.append(path)
    if len(model_endpoint_generation) != 1 or len(source_maps) != 1:
        raise ValueError("v3 run bundle contains mixed provenance")
    frozen_context = json.loads(next(iter(model_endpoint_generation)))
    current_sources = source_sha256s_v3()
    if json.loads(next(iter(source_maps))) != current_sources:
        raise ValueError("v3 generation source hashes changed before freeze")
    if metadata.get("source_sha256") != current_sources:
        raise ValueError("v3 run metadata source hashes differ from current sources")
    for metadata_field, expected in (
        ("generator_model", frozen_context["model"]),
        ("openai_base_url", frozen_context["endpoint"]),
        ("generation", frozen_context["generation"]),
        ("output_contract", frozen_context["output_contract"]),
        ("git_revision", frozen_context["git_revision"]),
        ("config_sha256", file_sha256(config_path)),
    ):
        if metadata.get(metadata_field) != expected:
            raise ValueError(f"v3 run metadata {metadata_field} differs from run records")
    if metadata.get("completed_files") != 800 or metadata.get("total_grid_calls") != 800 or metadata.get("error_count") != 0:
        raise ValueError("v3 run metadata does not document 800/800 with zero errors")
    if metadata.get("experiment_id") != config["experiment_id"]:
        raise ValueError("v3 run metadata experiment mismatch")
    return sorted(records)


def validate_v3_human_evidence(
    config_path: Path,
    annotation_dir: Path,
    plain_review_dir: Path,
    human_dir: Path,
    runs_dir: Path,
) -> dict[str, Any]:
    validated = validate_v3_annotation_inputs(config_path, annotation_dir)
    _validate_annotation_export_revision(validated["manifest"])
    indexed = load_v3_run_grid(validated["config"], runs_dir)
    selected = select_v3_human_sample(
        indexed,
        validated["config"],
        seed=int(validated["manifest"]["seed"]),
    )
    expected_items, expected_key_rows = build_v3_annotation_materials(
        selected,
        experiment_id=validated["config"]["experiment_id"],
        runs_dir=runs_dir,
        seed=int(validated["manifest"]["seed"]),
    )
    if (
        validated["packets"]["R1"]["items"] != expected_items
        or validated["packets"]["R2"]["items"] != expected_items
        or validated["key_rows"] != expected_key_rows
    ):
        raise ValueError("v3 human sample differs from the frozen seed design")
    selected_digest = hashlib.sha256(
        json.dumps(
            sorted(
                (
                    row["run_file"],
                    file_sha256(runs_dir / row["run_file"]),
                )
                for row in validated["key_rows"]
            ),
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if selected_digest != validated["manifest"].get("selected_run_records_sha256"):
        raise ValueError("v3 selected run records changed after annotation export")
    reviews = {
        reviewer_id: validate_completed_v3_markdown_review(
            plain_review_dir
            / "completed"
            / f"review_{reviewer_id}_completed.md",
            reviewer_id=reviewer_id,
            template_path=plain_review_dir / f"review_{reviewer_id}.md",
            packet=validated["packets"][reviewer_id],
        )
        for reviewer_id in ("R1", "R2")
    }
    agreement = build_v3_agreement(reviews["R1"], reviews["R2"])
    queue = build_v3_adjudication_queue(reviews["R1"], reviews["R2"], validated)
    stored_queue = json.loads((human_dir / "adjudication_queue.json").read_text(encoding="utf-8"))
    if stored_queue != queue:
        raise ValueError("stored v3 adjudication queue differs from first-pass ratings")
    resolutions = (
        validate_v3_adjudication_markdown(
            plain_review_dir / "completed" / "adjudication_completed.md",
            queue,
            validated["config"]["experiment_id"],
        )
        if queue
        else {}
    )
    target_decisions = build_v3_human_target_decisions(
        validated, reviews["R1"], reviews["R2"], resolutions
    )
    outcomes = build_v3_human_outcomes(
        validated,
        reviews["R1"],
        reviews["R2"],
        resolutions,
        target_decisions=target_decisions,
    )
    cs = paired_unit_bootstrap(
        outcomes,
        "human_same_cefr_counterfactual_selectivity",
        seed=int(validated["manifest"]["seed"]),
    )
    naturalness = paired_unit_bootstrap(
        outcomes,
        "naturalness_rating_1to5",
        seed=int(validated["manifest"]["seed"]) ^ 0x5A17,
    )
    cs.update(
        {
            "analysis_role": "confirmatory",
            "decision_rule": "ci95_low_gt_0",
            "gate_pass": cs["cluster_bootstrap_ci95_low"] > 0,
        }
    )
    naturalness.update(
        {
            "analysis_role": "confirmatory_guardrail",
            "noninferiority_margin": -0.5,
            "decision_rule": "ci95_low_gt_margin",
            "gate_pass": naturalness["cluster_bootstrap_ci95_low"] > -0.5,
        }
    )
    condition_summary = build_v3_human_condition_summary(
        outcomes, seed=int(validated["manifest"]["seed"])
    )
    secondary_comparisons = build_v3_secondary_comparisons(
        outcomes, seed=int(validated["manifest"]["seed"])
    )
    automatic_proxy_comparison = build_v3_automatic_proxy_comparison(
        target_decisions
    )
    recomputed_csv = {
        "agreement.csv": agreement,
        "human_outcomes.csv": outcomes,
        "human_target_decisions.csv": target_decisions,
        "human_condition_summary.csv": condition_summary,
        "confirmatory_comparisons.csv": [cs, naturalness],
        "secondary_comparisons.csv": secondary_comparisons,
        "automatic_proxy_comparison.csv": automatic_proxy_comparison,
    }
    for name, rows in recomputed_csv.items():
        _validate_csv_rows(human_dir / name, rows, name)
    summary = json.loads((human_dir / "human_summary.json").read_text(encoding="utf-8"))
    if (
        summary.get("schema_version") != 4
        or summary.get("analysis_complete") is not True
        or summary.get("unresolved_adjudication_count") != 0
    ):
        raise ValueError("v3 human analysis is incomplete")
    if summary.get("sampled_outputs") != 80 or summary.get("sampled_profile_pair_scenario_units") != 40:
        raise ValueError("v3 human analysis has incorrect sampling coverage")
    expected_counts = {
        "agreement.csv": len(agreement),
        "adjudication_queue.json": len(queue),
        "human_outcomes.csv": len(outcomes),
        "human_target_decisions.csv": len(target_decisions),
        "human_condition_summary.csv": len(condition_summary),
        "confirmatory_comparisons.csv": 2,
        "secondary_comparisons.csv": len(secondary_comparisons),
        "automatic_proxy_comparison.csv": len(automatic_proxy_comparison),
        V3_REVIEW_MANIFEST_FILENAME: 1,
    }
    if (
        summary.get("sampled_target_decisions") != 480
        or summary.get("human_outcome_count") != 80
        or summary.get("human_target_decision_count") != 480
        or summary.get("human_condition_summary_count") != len(condition_summary)
        or summary.get("confirmatory_comparison_count") != 2
        or summary.get("secondary_comparison_count") != len(secondary_comparisons)
        or summary.get("automatic_proxy_comparison_count")
        != len(automatic_proxy_comparison)
        or summary.get("headline_gate_count") != 2
        or summary.get("human_artifact_counts") != expected_counts
    ):
        raise ValueError("v3 human analysis artifact contract is incomplete")
    naturalness_qwk = next(
        float(row["quadratic_weighted_kappa"])
        for row in agreement
        if row["metric"] == "naturalness_rating_1to5"
    )
    target_ac1 = next(
        float(row["gwet_ac1"])
        for row in agreement
        if row["metric"] == "human_target_indicator"
    )
    _validate_v3_reliability_summary(summary, naturalness_qwk, target_ac1)
    expected_gate = (
        cs["cluster_bootstrap_ci95_low"] > 0
        and naturalness["cluster_bootstrap_ci95_low"] > -0.5
    )
    if not expected_gate or summary.get("evidence_gate_pass") is not True:
        raise ValueError("v3 human headline evidence gate did not pass")
    if summary.get("annotation_manifest_sha256") != file_sha256(validated["manifest_path"]):
        raise ValueError("v3 human summary manifest binding mismatch")
    if summary.get("annotation_key_sha256") != file_sha256(validated["key_path"]):
        raise ValueError("v3 human summary private-key binding mismatch")
    if summary.get("config_sha256") != file_sha256(config_path):
        raise ValueError("v3 human summary config binding mismatch")
    if (
        validated["manifest"].get("seed") != validated["config"]["seed"]
        or summary.get("seed") != validated["config"]["seed"]
    ):
        raise ValueError("v3 human evidence seed binding mismatch")
    if summary.get("analysis_source_sha256") != human_analysis_source_sha256s_v3():
        raise ValueError("v3 human analysis sources changed before freeze")
    review_manifest_path = human_dir / V3_REVIEW_MANIFEST_FILENAME
    stored_review_manifest = json.loads(
        review_manifest_path.read_text(encoding="utf-8")
    )
    expected_review_manifest = build_v3_review_manifest(
        validated=validated,
        config_path=config_path,
        annotation_dir=annotation_dir,
        reviews=reviews,
        queue=queue,
        adjudication_template_path=(
            human_dir / "adjudication.md" if queue else None
        ),
        adjudication_completed_path=(
            plain_review_dir / "completed" / "adjudication_completed.md"
            if queue
            else None
        ),
    )
    if stored_review_manifest != expected_review_manifest:
        raise ValueError("v3 public review manifest differs from recomputed evidence")
    expected_human_artifacts = {
        name: file_sha256(human_dir / name)
        for name in (
            "agreement.csv",
            "adjudication_queue.json",
            "human_outcomes.csv",
            "human_target_decisions.csv",
            "human_condition_summary.csv",
            "confirmatory_comparisons.csv",
            "secondary_comparisons.csv",
            "automatic_proxy_comparison.csv",
            V3_REVIEW_MANIFEST_FILENAME,
        )
    }
    if summary.get("human_artifacts") != expected_human_artifacts:
        raise ValueError("v3 human result artifacts changed after analysis")
    for reviewer_id in ("R1", "R2"):
        if (
            summary.get("review_templates", {}).get(reviewer_id)
            != file_sha256(reviews[reviewer_id]["template_path"])
            or summary.get("completed_reviews", {}).get(reviewer_id)
            != file_sha256(reviews[reviewer_id]["path"])
        ):
            raise ValueError(
                f"v3 human summary plain-review binding mismatch: {reviewer_id}"
            )
    if (
        summary.get("review_source_format") != PLAIN_REVIEW_FORMAT
        or summary.get("review_source_version") != PLAIN_REVIEW_VERSION
        or summary.get("review_manifest_sha256")
        != file_sha256(review_manifest_path)
        or summary.get("adjudication_queue_sha256")
        != stored_review_manifest["adjudication"]["queue_sha256"]
        or summary.get("adjudication_sha256")
        != stored_review_manifest["adjudication"]["completed_sha256"]
    ):
        raise ValueError("v3 human summary plain-review manifest binding mismatch")
    return summary


def _copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _v3_plain_review_freeze_files(
    plain_review_dir: Path, *, adjudication_queue_count: int
) -> list[str]:
    public = set(V3_PLAIN_REVIEW_PUBLIC_FILES)
    if adjudication_queue_count:
        public.add("completed/adjudication_completed.md")
    expected_local = {*public, *V3_PLAIN_REVIEW_LOCAL_ONLY_FILES}
    discovered = list(plain_review_dir.rglob("*"))
    if any(path.is_symlink() for path in discovered):
        raise ValueError("v3 plain review evidence must not contain symbolic links")
    actual = {
        path.relative_to(plain_review_dir).as_posix()
        for path in discovered
        if path.is_file()
    }
    if actual != expected_local:
        missing = sorted(expected_local - actual)
        extra = sorted(actual - expected_local)
        raise ValueError(
            f"v3 plain review directory is not a strict evidence set; "
            f"missing={missing}, extra={extra}"
        )
    return sorted(public)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _review_packet_hash_maps_are_valid(internal: dict[str, Any]) -> bool:
    for field in ("review_packet_file_sha256", "review_packet_payload_sha256"):
        hashes = internal.get(field)
        if (
            not isinstance(hashes, dict)
            or set(hashes) != {"R1", "R2"}
            or any(not _is_sha256(hashes[reviewer]) for reviewer in ("R1", "R2"))
        ):
            return False
    return True


def validate_v3_public_review_manifest(target: Path) -> dict[str, Any]:
    """Verify the single analyzer-produced public review manifest and subtree."""

    target = target.resolve()
    review_dir = target / "results" / "plain_dialogue_review"
    human_dir = target / "results" / "human_results"
    manifest_path = review_dir / "review_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary_path = human_dir / "human_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    queue_path = human_dir / "adjudication_queue.json"
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    if not isinstance(queue, list):
        raise ValueError("frozen v3 adjudication queue must be a list")

    expected_review_files = set(V3_PLAIN_REVIEW_PUBLIC_FILES)
    if queue:
        expected_review_files.add(V3_PLAIN_ADJUDICATION_TEMPLATE)
        expected_review_files.add("completed/adjudication_completed.md")
    actual_review_files = {
        path.relative_to(review_dir).as_posix()
        for path in review_dir.rglob("*")
        if path.is_file() and path != manifest_path
    }
    review_hashes = {
        relative: file_sha256(review_dir / relative)
        for relative in sorted(expected_review_files)
    }
    actual_human_files = {
        path.relative_to(human_dir).as_posix()
        for path in human_dir.rglob("*")
        if path.is_file()
    }
    expected_human_artifacts = {
        name: file_sha256(human_dir / name)
        for name in REQUIRED_HUMAN_FILES_V3
        if name != "human_summary.json"
    }
    expected_human_artifacts[V3_REVIEW_MANIFEST_FILENAME] = file_sha256(
        manifest_path
    )
    adjudication = manifest.get("adjudication")
    internal = manifest.get("internal_provenance_binding")
    target_judgment = manifest.get("target_judgment")
    verification_scope = manifest.get("verification_scope")
    expected_completed_sha256 = (
        file_sha256(review_dir / "completed" / "adjudication_completed.md")
        if queue
        else None
    )
    if (
        manifest.get("schema_version") != PUBLIC_REVIEW_MANIFEST_SCHEMA_V3
        or summary.get("schema_version") != 4
        or manifest.get("experiment_id") != summary.get("experiment_id")
        or manifest.get("instrument_format") != PLAIN_REVIEW_FORMAT
        or manifest.get("instrument_format")
        != summary.get("review_source_format")
        or manifest.get("instrument_version") != PLAIN_REVIEW_VERSION
        or manifest.get("instrument_version")
        != summary.get("review_source_version")
        or target_judgment
        != {
            "field": TARGET_JUDGMENT_FIELD,
            "type": "binary",
            "positive_definition": "present_correct_and_natural_in_context",
            "component_judgments_collected": False,
        }
        or manifest.get("reviewer_attestation_required") is not False
        or manifest.get("reviewer_ids") != ["R1", "R2"]
        or manifest.get("reviewed_item_count_per_reviewer") != 80
        or manifest.get("reviewed_target_count_per_reviewer") != 480
        or verification_scope
        != {
            "raw_review_to_condition_mapping_requires_private_key": True,
            "published_adjudicated_outcomes_include_unblinded_mapping": True,
            "aggregate_statistics_recomputable_from_published_outcomes": True,
        }
        or actual_review_files != expected_review_files
        or actual_human_files != set(REQUIRED_HUMAN_FILES_V3)
        or manifest.get("source_sha256")
        != summary.get("analysis_source_sha256")
        or not isinstance(manifest.get("source_git_revision"), str)
        or not manifest.get("source_git_revision")
        or manifest.get("source_git_revision")
        != summary.get("analysis_git_revision")
        or summary.get("human_artifacts") != expected_human_artifacts
        or summary.get("review_manifest_sha256") != file_sha256(manifest_path)
        or not isinstance(adjudication, dict)
        or adjudication.get("queue_count") != len(queue)
        or not _is_sha256(adjudication.get("queue_sha256"))
        or adjudication.get("queue_sha256")
        != summary.get("adjudication_queue_sha256")
        or adjudication.get("completed_sha256") != expected_completed_sha256
        or summary.get("adjudication_sha256") != expected_completed_sha256
        or (
            queue
            and adjudication.get("template_sha256")
            != file_sha256(review_dir / V3_PLAIN_ADJUDICATION_TEMPLATE)
        )
        or (not queue and adjudication.get("template_sha256") is not None)
        or not isinstance(internal, dict)
        or internal.get("config_sha256") != file_sha256(target / "config.yaml")
        or not _is_sha256(internal.get("annotation_manifest_sha256"))
        or not _is_sha256(internal.get("annotation_key_sha256"))
        or not _review_packet_hash_maps_are_valid(internal)
        or (target / "results" / "annotations").exists()
        or any(path.suffix.lower() == ".html" for path in review_dir.rglob("*"))
    ):
        raise ValueError("frozen v3 public review manifest is inconsistent")

    for reviewer_id in ("R1", "R2"):
        template_name = f"review_{reviewer_id}.md"
        completed_name = f"completed/review_{reviewer_id}_completed.md"
        if (
            manifest.get("review_templates", {}).get(reviewer_id)
            != review_hashes[template_name]
            or manifest.get("completed_reviews", {}).get(reviewer_id)
            != review_hashes[completed_name]
            or summary.get("review_templates", {}).get(reviewer_id)
            != review_hashes[template_name]
            or summary.get("completed_reviews", {}).get(reviewer_id)
            != review_hashes[completed_name]
        ):
            raise ValueError("frozen v3 summary differs from public review files")
    return manifest


def validate_v3_automatic_bundle_gate(
    automatic_summary: dict[str, Any], bundle: dict[str, Any]
) -> None:
    """Require the stored automatic decision to match the verified bundle."""

    if bundle.get("format_gate_pass") is not True:
        raise ValueError("v3 verified bundle fails the output-contract format gate")
    if (
        automatic_summary.get("row_count") != 800
        or automatic_summary.get("format_gate_pass")
        != bundle.get("format_gate_pass")
        or automatic_summary.get("format_gate_scope")
        != bundle.get("format_gate_scope")
        or automatic_summary.get("attempt_level_output_contract_role")
        != bundle.get("attempt_level_output_contract_role")
        or automatic_summary.get("truncation_gate_pass") is not True
        or automatic_summary.get("accepted_exact_12_turn_rate")
        != bundle["accepted_exact_12_turn_rate"]
        or automatic_summary.get("attempt_level_output_contract_rate")
        != bundle["attempt_level_output_contract_rate"]
        or automatic_summary.get("attempt_level_output_contract_rate_by_condition")
        != bundle["attempt_level_output_contract_rate_by_condition"]
        or automatic_summary.get("run_record_manifest_sha256")
        != bundle["run_record_manifest_sha256"]
        or automatic_summary.get("retry_audit") != bundle["retry_audit"]
    ):
        raise ValueError("v3 automatic analysis gate is incomplete")


def freeze_v3(config_path: Path, destination_root: Path) -> Path:
    config_path = config_path.resolve()
    config = load_v3_config(config_path)
    if config["stage"] != "full":
        raise ValueError("only the full v3 experiment can be frozen")
    enforce_clean_git(config)
    enforce_v3_full_run_locks(config, config_path)
    selector_summary = enforce_v3_selector_review_gate(config)
    result_dir = (ROOT / config["results_raw"]).parent
    runs_dir = ROOT / config["runs_dir"]
    annotation_dir = result_dir / "annotations"
    plain_review_dir = result_dir / "plain_dialogue_review"
    human_dir = result_dir / "human_results"
    for name in REQUIRED_RESULT_FILES_V3:
        if not (result_dir / name).is_file():
            raise FileNotFoundError(f"missing v3 result file: {name}")
    for name in REQUIRED_HUMAN_FILES_V3:
        if not (human_dir / name).is_file():
            raise FileNotFoundError(f"missing v3 human result file: {name}")
    if not (human_dir / V3_REVIEW_MANIFEST_FILENAME).is_file():
        raise FileNotFoundError("missing v3 analyzer-produced review manifest")
    metadata = json.loads((result_dir / "run_metadata.json").read_text(encoding="utf-8"))
    bundle = validate_v3_run_bundle(config, config_path)
    if bundle["truncation_gate_pass"] is not True:
        raise ValueError("v3 run bundle contains a truncated generation attempt")
    records = validate_v3_run_provenance(config, config_path, runs_dir, metadata)
    raw = read_v3_raw(result_dir / "raw.csv")
    validate_v3_raw_grid(raw, config)
    exact_rate = sum(row["format_exact_12_turn"] for row in raw) / len(raw)
    if exact_rate < 0.95:
        raise ValueError(f"v3 exact 12-turn format gate failed: {exact_rate:.3f}")
    automatic_summary = json.loads((result_dir / "v3_summary.json").read_text(encoding="utf-8"))
    validate_v3_automatic_bundle_gate(automatic_summary, bundle)
    analysis_protocol = json.loads(
        (result_dir / "analysis_protocol.json").read_text(encoding="utf-8")
    )
    expected_analysis_source = {
        relative: file_sha256(ROOT / relative)
        for relative in (
            "experiments/analyze_v3.py",
            "experiments/run_v3.py",
        )
    }
    if (
        analysis_protocol.get("schema_version") != 4
        or analysis_protocol.get("experiment_id") != config["experiment_id"]
        or analysis_protocol.get("config_sha256") != file_sha256(config_path)
        or analysis_protocol.get("analysis_source_sha256")
        != expected_analysis_source
    ):
        raise ValueError("v3 automatic analysis protocol changed before freeze")
    expected_automatic_artifacts = {
        name: file_sha256(result_dir / name)
        for name in (
            "v3_summary.json",
            "condition_summary.csv",
            "automatic_comparisons.csv",
        )
    }
    if analysis_protocol.get("analysis_artifacts") != expected_automatic_artifacts:
        raise ValueError("v3 automatic analysis artifacts changed after analysis")
    human_summary = validate_v3_human_evidence(
        config_path,
        annotation_dir,
        plain_review_dir,
        human_dir,
        runs_dir,
    )
    plain_review_freeze_files = _v3_plain_review_freeze_files(
        plain_review_dir,
        adjudication_queue_count=int(human_summary["adjudication_queue_count"]),
    )

    target = destination_root.resolve() / config["experiment_id"]
    if target.exists():
        raise FileExistsError(f"refusing to replace frozen v3 evidence: {target}")
    target.mkdir(parents=True)
    _copy(config_path, target / "config.yaml")
    for name in REQUIRED_RESULT_FILES_V3:
        _copy(result_dir / name, target / "results" / name)
    for name in REQUIRED_HUMAN_FILES_V3:
        _copy(human_dir / name, target / "results" / "human_results" / name)
    # Copy only the canonical plain instrument and completed decisions. The
    # HTML apps, repeated rubric copies, blind key, and source packets remain
    # local and are represented publicly only by safe hashes in the manifest.
    public_review_target = target / "results" / "plain_dialogue_review"
    for relative in plain_review_freeze_files:
        _copy(
            plain_review_dir / relative,
            public_review_target / relative,
        )
    if human_summary["adjudication_queue_count"]:
        _copy(
            human_dir / V3_PLAIN_ADJUDICATION_TEMPLATE,
            public_review_target / V3_PLAIN_ADJUDICATION_TEMPLATE,
        )
    review_manifest_path = public_review_target / "review_manifest.json"
    _copy(
        human_dir / V3_REVIEW_MANIFEST_FILENAME,
        review_manifest_path,
    )
    for record in records:
        _copy(record, target / "runs" / record.name)
    if selector_summary is not None:
        shutil.copytree(selector_summary.parent, target / "selector_review")
    selector_audit = ROOT / "results" / "v3-selector-audit"
    if selector_audit.is_dir():
        shutil.copytree(selector_audit, target / "selector_audit")
    for configured in (
        config.get("protocol_lock_path"),
        config.get("pilot_approval_path"),
        config.get("pilot_validation_path"),
        config.get("mode_selection_lock_path"),
    ):
        if isinstance(configured, str) and (ROOT / configured).is_file():
            _copy(ROOT / configured, target / "decisions" / Path(configured).name)
    for relative in dict.fromkeys((*HASHED_INPUTS_V3, *SOURCE_SNAPSHOT_V3)):
        if (ROOT / relative).is_file():
            _copy(ROOT / relative, target / "source_snapshot" / relative)
    hashed_files = sorted(path for path in target.rglob("*") if path.is_file())
    manifest = {
        "schema_version": 4,
        "experiment_id": config["experiment_id"],
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "run_record_manifest_sha256": metadata["run_record_manifest_sha256"],
        "review_manifest": {
            "path": "results/plain_dialogue_review/review_manifest.json",
            "sha256": file_sha256(review_manifest_path),
        },
        "human_summary": {
            "path": "results/human_results/human_summary.json",
            "sha256": file_sha256(
                target / "results" / "human_results" / "human_summary.json"
            ),
        },
        "files": {
            path.relative_to(target).as_posix(): file_sha256(path)
            for path in hashed_files
        },
        "excluded_artifacts": [
            "abandoned dialogue-review HTML applications",
            "duplicated reviewer rubric copies",
            "private pre-review annotation key",
            "reviewer identity/private keys",
            "raw reasoning content",
        ],
    }
    (target / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    validate_v3_public_review_manifest(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config-v3.yaml"))
    parser.add_argument("--destination", default=str(ROOT / "results" / "frozen"))
    args = parser.parse_args()
    print(f"Frozen v3 evidence: {freeze_v3(Path(args.config), Path(args.destination))}")


if __name__ == "__main__":
    main()
