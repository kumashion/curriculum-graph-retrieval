"""Freeze one complete experiment as an immutable, auditable evidence bundle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.analyze import (
    ANALYSIS_SOURCE_FILES,
    CONFIRMATORY_CONTRASTS,
    analysis_git_revision,
    analysis_source_sha256s,
    load_config,
    read_raw,
    validate_grid,
)
from experiments.analyze_annotations import (
    GUARDRAIL_ROLE_LOCK_PATH,
    HUMAN_ANALYSIS_SOURCE_FILES,
    ORDINAL_FIELDS,
    SECONDARY_HUMAN_CONTRASTS,
    guardrail_noninferiority_status,
    human_analysis_source_sha256s,
    load_guardrail_role_lock,
)
from experiments.run import (
    HASHED_INPUTS,
    REQUIRED_GENERATION_METADATA,
    enforce_clean_git,
    enforce_frontier_review_gate,
    enforce_mode_selection_lock,
    enforce_pilot_approval_gate,
    file_sha256,
    grid_items,
    run_fingerprint,
    source_sha256s,
)
from generation.generate import git_revision, sha256_json


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_RESULT_FILES = [
    "raw.csv",
    "summary.csv",
    "comparisons.csv",
    "cell_breakdown.csv",
    "run_metadata.json",
    "analysis_protocol.json",
]
OPTIONAL_RESULT_FILES = [
    "errors.csv",
    "annotation_items.csv",
    "annotations.csv",
    "adjudicated_targets.csv",
    "fig_counterfactual_selectivity.png",
    "fig_frontier_recall.png",
]
FULL_HUMAN_CROSSCHECK_FILES = [
    "human_outcomes.csv",
    "confirmatory_comparisons.csv",
]
SOURCE_SNAPSHOT_FILES = [
    "experiments/run.py",
    "experiments/analyze.py",
    "experiments/plots.py",
    "experiments/export_annotations.py",
    "experiments/analyze_annotations.py",
    "experiments/export_frontier_review.py",
    "experiments/analyze_frontier_review.py",
    "experiments/validate_pilot.py",
    "experiments/config-model-selection.yaml",
    "experiments/freeze.py",
    "experiments/audit_retrieval.py",
    "paper_output/EXPERIMENT_PROTOCOL.md",
    "paper_output/ANNOTATION_GUIDE.md",
    "paper_output/ANNOTATION_CALIBRATION_LOG.md",
    "paper_output/human_guardrail_role_lock.json",
    "paper_output/FRONTIER_REVIEW_GUIDE.md",
    "paper_output/REVIEWER_QUALIFICATIONS.md",
    "paper_output/PILOT_REVISIONS.md",
]


def _copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _copy_annotation_artifacts_without_private_key(
    annotation_dir: Path, destination: Path
) -> dict[str, str]:
    """Copy reviewer evidence while keeping the unblinding key local-only."""

    if not annotation_dir.is_dir():
        return {}
    manifest_path = annotation_dir / "private" / "annotation_manifest.json"
    key_path = annotation_dir / "private" / "annotation_key.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"annotation directory is missing its manifest: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reviewer_ids = manifest.get("reviewer_ids")
    if not isinstance(reviewer_ids, list) or len(reviewer_ids) != 2:
        raise ValueError("annotation manifest must name two reviewer packets")
    destination.mkdir(parents=True, exist_ok=True)
    for reviewer_id in reviewer_ids:
        source = annotation_dir / f"reviewer_{reviewer_id}"
        if not source.is_dir():
            raise FileNotFoundError(f"missing reviewer packet: {source}")
        shutil.copytree(source, destination / source.name)
    _copy(
        manifest_path,
        destination / "private" / "annotation_manifest.json",
    )
    excluded: dict[str, str] = {}
    if key_path.is_file():
        excluded["results/annotations/private/annotation_key.csv"] = file_sha256(
            key_path
        )
    return excluded


def validate_run_records(
    runs_dir: Path,
    config: dict[str, Any],
    *,
    require_complete_provenance: bool = False,
) -> list[Path]:
    records = sorted(runs_dir.glob("*.json"))
    expected_count = len(grid_items(config))
    if len(records) != expected_count:
        raise ValueError(
            f"run-record count mismatch: expected {expected_count}, found {len(records)}"
        )

    observed = set()
    for path in records:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 2:
            raise ValueError(f"not a v2 run record: {path}")
        if payload.get("experiment_id") != config["experiment_id"]:
            raise ValueError(f"experiment id mismatch in {path}")
        if not payload.get("messages") or not payload.get("prompt_sha256"):
            raise ValueError(f"missing prompt provenance in {path}")
        if not payload.get("dialogue") or not payload.get("metrics"):
            raise ValueError(f"incomplete generation record: {path}")
        if require_complete_provenance:
            generation = payload.get("generation")
            if not isinstance(generation, dict):
                raise ValueError(f"missing generation provenance in {path}")
            missing_generation = sorted(
                REQUIRED_GENERATION_METADATA - set(generation)
            )
            if missing_generation:
                raise ValueError(
                    f"incomplete generation provenance in {path}: "
                    f"missing={missing_generation}"
                )
            for field in ("model_name", "response_model", "base_url"):
                if not generation.get(field):
                    raise ValueError(
                        f"incomplete generation provenance in {path}: {field}"
                    )
            if generation.get("finish_reason") != "stop":
                raise ValueError(
                    f"cannot freeze non-stop generation in {path}: "
                    f"finish_reason={generation.get('finish_reason')!r}"
                )
            for field in ("generated_at", "git_revision"):
                if not payload.get(field):
                    raise ValueError(f"missing {field} provenance in {path}")
            provenance = payload.get("run_provenance")
            if not isinstance(provenance, dict):
                raise ValueError(f"missing run_provenance in {path}")
            fingerprint = run_fingerprint(provenance)
            if payload.get("run_fingerprint") != fingerprint:
                raise ValueError(f"run fingerprint mismatch in {path}")
            if provenance.get("prompt_sha256") != payload.get("prompt_sha256"):
                raise ValueError(f"prompt provenance mismatch in {path}")
            if payload.get("prompt_sha256") != sha256_json(payload["messages"]):
                raise ValueError(f"prompt content hash mismatch in {path}")
            if provenance.get("git_revision") != payload.get("git_revision"):
                raise ValueError(f"git revision provenance mismatch in {path}")
            if not provenance.get("config_sha256") or not provenance.get(
                "source_sha256"
            ):
                raise ValueError(f"incomplete hashed provenance in {path}")
            coordinate = {
                "experiment_id": payload["experiment_id"],
                "profile": payload["profile"],
                "scenario": payload["scenario"],
                "condition": payload["condition"],
                "index": int(payload["index"]),
            }
            if provenance.get("coordinate") != coordinate:
                raise ValueError(f"run coordinate provenance mismatch in {path}")
            if provenance.get("model_name") != generation.get("model_name"):
                raise ValueError(f"run model provenance mismatch in {path}")
            if provenance.get("endpoint") != generation.get("base_url"):
                raise ValueError(f"run endpoint provenance mismatch in {path}")
            generation_config = provenance.get("generation")
            if not isinstance(generation_config, dict):
                raise ValueError(f"missing generation config provenance in {path}")
            for metadata_field, config_field in (
                ("thinking", "thinking"),
                ("reasoning_effort", "reasoning_effort"),
                ("temperature", "temperature"),
                ("top_p", "top_p"),
                ("max_tokens", "max_tokens"),
                ("timeout_seconds", "timeout_seconds"),
                ("max_attempts", "max_attempts"),
            ):
                if generation.get(metadata_field) != generation_config.get(
                    config_field
                ):
                    raise ValueError(
                        f"generation config provenance mismatch in {path}: "
                        f"{metadata_field}"
                    )
        key = (
            payload["profile"],
            payload["scenario"],
            payload["condition"],
            int(payload["index"]),
        )
        if key in observed:
            raise ValueError(f"duplicate run record: {key}")
        observed.add(key)

    expected = set(grid_items(config))
    if observed != expected:
        raise ValueError(
            f"run grid mismatch: missing={len(expected - observed)} "
            f"extra={len(observed - expected)}"
        )
    return records


def requires_human_evidence(config: dict[str, Any]) -> bool:
    """Read the explicit human-evaluation gate from an experiment config."""

    required = config.get("human_evaluation_required")
    if type(required) is not bool:
        raise ValueError(
            "config must explicitly set human_evaluation_required to true or false"
        )
    return required


def requires_strict_generation_provenance(config: dict[str, Any]) -> bool:
    required = config.get("strict_generation_provenance")
    if type(required) is not bool:
        raise ValueError(
            "config must explicitly set strict_generation_provenance to true or false"
        )
    return required


def validate_run_metadata(
    metadata: dict[str, Any],
    config: dict[str, Any],
    config_path: Path,
) -> None:
    expected_count = len(grid_items(config))
    exact_values = {
        "experiment_id": config["experiment_id"],
        "profiles": config["profiles"],
        "scenarios": config["scenarios"],
        "conditions": config["conditions"],
        "n_per_cell": int(config["n_per_cell"]),
        "total_grid_calls": expected_count,
        "completed_files": expected_count,
        "error_count": 0,
        "config_sha256": file_sha256(config_path),
    }
    for field, expected in exact_values.items():
        if metadata.get(field) != expected:
            raise ValueError(
                f"run metadata {field} mismatch: expected {expected!r}, "
                f"found {metadata.get(field)!r}"
            )
    if "generation" in config and metadata.get("generation") != config["generation"]:
        raise ValueError("run metadata generation config mismatch")
    for field in (
        "written_at",
        "generator_model",
        "openai_base_url",
        "git_revision",
        "response_models",
        "source_sha256",
        "package_versions",
    ):
        if not metadata.get(field):
            raise ValueError(f"run metadata is missing provenance field {field}")


def validate_run_bundle_provenance(
    run_records: list[Path], metadata: dict[str, Any]
) -> None:
    for path in run_records:
        payload = json.loads(path.read_text(encoding="utf-8"))
        provenance = payload["run_provenance"]
        if provenance.get("config_sha256") != metadata.get("config_sha256"):
            raise ValueError(f"run/config provenance mismatch in {path}")
        if provenance.get("git_revision") != metadata.get("git_revision"):
            raise ValueError(f"run/git provenance mismatch in {path}")
        if provenance.get("source_sha256") != metadata.get("source_sha256"):
            raise ValueError(f"run/source provenance mismatch in {path}")
        if provenance.get("generation") != metadata.get("generation"):
            raise ValueError(f"run/generation provenance mismatch in {path}")
        if provenance.get("model_name") != metadata.get("generator_model"):
            raise ValueError(f"run/model provenance mismatch in {path}")
        if provenance.get("endpoint") != metadata.get("openai_base_url"):
            raise ValueError(f"run/endpoint provenance mismatch in {path}")


def validate_current_generation_environment(metadata: dict[str, Any]) -> None:
    current_revision = git_revision()
    if not current_revision:
        raise RuntimeError("cannot determine freeze-time Git revision")
    current_sources = source_sha256s()
    if metadata.get("source_sha256") != current_sources:
        raise ValueError(
            "freeze-time generation source hashes differ from run metadata"
        )


def validate_analysis_protocol(result_dir: Path) -> None:
    path = result_dir / "analysis_protocol.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing automatic analysis protocol: {path}")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("analysis_git_revision") != analysis_git_revision():
        raise ValueError("automatic analysis Git revision differs at freeze time")
    current_sources = analysis_source_sha256s()
    if set(current_sources) != set(ANALYSIS_SOURCE_FILES):
        raise AssertionError("automatic analysis source contract is inconsistent")
    if protocol.get("analysis_source_sha256") != current_sources:
        raise ValueError("automatic analysis source hashes differ at freeze time")


def validate_human_analysis_provenance(summary: dict[str, Any]) -> None:
    if summary.get("analysis_git_revision") != analysis_git_revision():
        raise ValueError("human analysis Git revision differs at freeze time")
    current_sources = human_analysis_source_sha256s()
    if set(current_sources) != set(HUMAN_ANALYSIS_SOURCE_FILES):
        raise AssertionError("human analysis source contract is inconsistent")
    if summary.get("analysis_source_sha256") != current_sources:
        raise ValueError("human analysis source hashes differ at freeze time")
    role_lock = load_guardrail_role_lock()
    if summary.get("guardrail_role_lock_sha256") != file_sha256(
        GUARDRAIL_ROLE_LOCK_PATH
    ):
        raise ValueError("human guardrail role lock hash differs at freeze time")
    expected_roles = {
        metric: values["claim_role"]
        for metric, values in role_lock["ordinal_metrics"].items()
    }
    if summary.get("ordinal_claim_roles") != expected_roles:
        raise ValueError("human ordinal claim roles differ from the role lock")
    if summary.get("guardrail_decision_type") != role_lock["decision_type"]:
        raise ValueError("human guardrail decision type differs from the role lock")
    if summary.get("target_binary_role") != role_lock["target_binary_role"]:
        raise ValueError("human target role differs from the role lock")
    if summary.get("experiment_id") == role_lock.get("experiment_id"):
        gate = role_lock["ordinal_agreement_gate"]
        if summary.get("bootstrap_iterations") != gate["bootstrap_iterations"]:
            raise ValueError("human bootstrap iterations differ from the role lock")
        if summary.get("bootstrap_seed") != gate["seed"]:
            raise ValueError("human bootstrap seed differs from the role lock")


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def _selected_run_records_digest(key_rows: list[dict[str, str]], runs_dir: Path) -> str:
    records = []
    for relative in sorted({row.get("run_file", "") for row in key_rows}):
        if not relative:
            raise ValueError("annotation key contains an empty run_file")
        path = (runs_dir / relative).resolve()
        if not path.is_relative_to(runs_dir.resolve()) or not path.is_file():
            raise ValueError(f"annotation key references invalid run file {relative!r}")
        records.append((relative, file_sha256(path)))
    payload = json.dumps(records, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _verify_hash_map(base: Path, values: Any, label: str) -> None:
    if not isinstance(values, dict) or not values:
        raise ValueError(f"{label} hash map is missing")
    resolved_base = base.resolve()
    for relative, expected_hash in values.items():
        path = (base / relative).resolve()
        if not path.is_relative_to(resolved_base) or not path.is_file():
            raise ValueError(f"{label} references invalid file {relative!r}")
        if file_sha256(path) != expected_hash:
            raise ValueError(f"{label} hash mismatch for {relative}")


def _require_locked_float(actual: Any, expected: Any, label: str) -> None:
    try:
        actual_number = float(actual)
        expected_number = float(expected)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not numeric") from exc
    if abs(actual_number - expected_number) > 1e-12:
        raise ValueError(f"{label} differs from the human guardrail role lock")


def _validate_human_role_artifacts(
    summary: dict[str, Any], human_dir: Path, role_lock: dict[str, Any]
) -> None:
    secondary_rows = _read_csv(human_dir / "secondary_comparisons.csv")
    if summary.get("secondary_comparison_count") != len(secondary_rows):
        raise ValueError("human secondary comparison count mismatch")
    if not secondary_rows:
        raise ValueError("human secondary comparisons are missing")
    expected_secondary = {
        (contrast, first, second, metric)
        for contrast, first, second, metric in SECONDARY_HUMAN_CONTRASTS
    }
    actual_secondary = {
        (
            row.get("contrast"),
            row.get("first_condition"),
            row.get("second_condition"),
            row.get("metric"),
        )
        for row in secondary_rows
    }
    if len(secondary_rows) != len(SECONDARY_HUMAN_CONTRASTS) or (
        actual_secondary != expected_secondary
    ):
        raise ValueError("human secondary comparison contract is incomplete")
    ordinal_rows = [
        row for row in secondary_rows if row.get("metric") in ORDINAL_FIELDS
    ]
    if len(ordinal_rows) != len(ORDINAL_FIELDS) or {
        row.get("metric") for row in ordinal_rows
    } != set(ORDINAL_FIELDS):
        raise ValueError("human ordinal guardrail rows are incomplete")
    margin = float(role_lock["guardrail_noninferiority_margin_points"])
    for row in secondary_rows:
        if (
            row.get("family") != "secondary_human"
            or row.get("adjustment") != "none"
            or row.get("analysis_role") != "secondary"
        ):
            raise ValueError("human secondary comparison provenance is incomplete")
        metric = row.get("metric")
        if metric not in ORDINAL_FIELDS:
            if (
                row.get("claim_role") != "secondary"
                or row.get("noninferiority_margin")
                or row.get("guardrail_status")
            ):
                raise ValueError("non-ordinal secondary comparison role is invalid")
            continue
        role = role_lock["ordinal_metrics"][metric]["claim_role"]
        if row.get("claim_role") != role:
            raise ValueError(f"human ordinal claim role mismatch for {metric}")
        if role == "exploratory":
            if (
                row.get("noninferiority_margin")
                or row.get("guardrail_status") != "exploratory"
            ):
                raise ValueError(f"exploratory guardrail fields are invalid for {metric}")
            continue
        _require_locked_float(
            row.get("noninferiority_margin"), margin, f"{metric} margin"
        )
        try:
            ci_low = float(row.get("cluster_bootstrap_ci95_low", ""))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{metric} guardrail confidence bound is invalid") from exc
        expected_status = guardrail_noninferiority_status(ci_low, margin)
        if row.get("guardrail_status") != expected_status:
            raise ValueError(f"human guardrail status mismatch for {metric}")

    if summary.get("experiment_id") != role_lock.get("experiment_id"):
        return
    if summary.get("annotation_inputs") != role_lock.get("annotation_inputs"):
        raise ValueError("canonical annotation inputs differ from the role lock")
    artifacts = summary.get("human_artifacts")
    if not isinstance(artifacts, dict) or artifacts.get("agreement.csv") != role_lock.get(
        "agreement_csv_sha256"
    ):
        raise ValueError("canonical agreement artifact differs from the role lock")
    agreement_rows = _read_csv(human_dir / "agreement.csv")
    agreement_by_key = {
        (row.get("scope"), row.get("metric")): row for row in agreement_rows
    }
    for metric, values in role_lock["ordinal_metrics"].items():
        row = agreement_by_key.get(("output", metric))
        if row is None:
            raise ValueError(f"canonical ordinal agreement row is missing for {metric}")
        _require_locked_float(
            row.get("quadratic_weighted_kappa"),
            values["quadratic_weighted_kappa"],
            f"{metric} agreement",
        )
    for metric, values in role_lock["target_metrics"].items():
        row = agreement_by_key.get(("target_overall", metric))
        if row is None:
            raise ValueError(f"canonical target agreement row is missing for {metric}")
        for statistic in ("raw_agreement", "cohen_kappa", "gwet_ac1"):
            _require_locked_float(
                row.get(statistic),
                values[statistic],
                f"{metric} {statistic}",
            )


def validate_full_human_evidence(
    config_path: Path,
    result_dir: Path,
    runs_dir: Path,
    config: dict[str, Any],
) -> None:
    annotation_dir = result_dir / "annotations"
    human_dir = result_dir / "human_results"
    manifest_path = annotation_dir / "private" / "annotation_manifest.json"
    key_path = annotation_dir / "private" / "annotation_key.csv"
    summary_path = human_dir / "human_summary.json"
    for path in (manifest_path, key_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(f"missing full-run human evidence: {path}")
    for name in FULL_HUMAN_CROSSCHECK_FILES:
        path = result_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing full-run human cross-check: {path}")
    stray_keys = [
        path
        for path in annotation_dir.rglob("annotation_key.csv")
        if path.resolve() != key_path.resolve()
    ]
    if stray_keys:
        raise ValueError(f"private annotation key is not isolated: {stray_keys}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if manifest.get("experiment_id") != config["experiment_id"]:
        raise ValueError("annotation manifest experiment_id mismatch")
    if summary.get("experiment_id") != config["experiment_id"]:
        raise ValueError("human summary experiment_id mismatch")
    if summary.get("config_sha256") != file_sha256(config_path):
        raise ValueError("human summary config hash mismatch")
    validate_human_analysis_provenance(summary)
    reviewer_ids = manifest.get("reviewer_ids")
    if (
        not isinstance(reviewer_ids, list)
        or len(reviewer_ids) != 2
        or len(set(reviewer_ids)) != 2
        or summary.get("reviewer_ids") != reviewer_ids
    ):
        raise ValueError("full run requires two distinct completed reviewers")

    sample_per_cell = int(manifest.get("sample_per_cell", 0))
    if sample_per_cell < 1:
        raise ValueError("full run requires at least one human sample per cell")
    expected_outputs = (
        len(config["profiles"])
        * len(config["scenarios"])
        * len(config["conditions"])
        * sample_per_cell
    )
    if manifest.get("sampled_outputs") != expected_outputs:
        raise ValueError("annotation output count does not cover every configured cell")
    if summary.get("sampled_outputs") != expected_outputs:
        raise ValueError("human summary output count mismatch")
    expected_targets = int(manifest.get("sampled_target_decisions", 0))
    if expected_targets <= 0 or summary.get("human_target_count") != expected_targets:
        raise ValueError("human target-decision count mismatch")
    for field, expected in (
        ("completed_outputs_per_reviewer", expected_outputs),
        ("completed_target_decisions_per_reviewer", expected_targets),
    ):
        counts = summary.get(field)
        if not isinstance(counts, dict) or set(counts) != set(reviewer_ids):
            raise ValueError(f"human summary {field} reviewer coverage mismatch")
        if any(value != expected for value in counts.values()):
            raise ValueError(f"human summary {field} count mismatch")

    if summary.get("analysis_complete") is not True:
        raise ValueError("human analysis is not complete")
    if summary.get("unresolved_adjudication_count") != 0:
        raise ValueError("human adjudication queue is unresolved")
    if int(summary.get("agreement_row_count", 0)) < 8:
        raise ValueError("human agreement analysis is incomplete")
    if int(summary.get("comparison_count", 0)) != len(CONFIRMATORY_CONTRASTS):
        raise ValueError("human confirmatory comparison family must contain four rows")
    if int(summary.get("matcher_validation_count", 0)) <= 0:
        raise ValueError("matcher validation is missing")

    queue_rows = _read_csv(human_dir / "adjudication_queue.csv")
    if len(queue_rows) != int(summary.get("adjudication_queue_count", -1)):
        raise ValueError("adjudication queue count mismatch")
    if any(row.get("status") != "resolved" for row in queue_rows):
        raise ValueError("adjudication queue contains unresolved rows")
    if any(
        not row.get(field)
        for row in queue_rows
        for field in (
            "adjudicated_value",
            "adjudication_reason",
            "adjudicator_id",
        )
    ):
        raise ValueError("adjudication provenance is incomplete")

    comparison_rows = _read_csv(human_dir / "comparisons.csv")
    expected_contrasts = {name for name, _, _, _ in CONFIRMATORY_CONTRASTS}
    if len(comparison_rows) != 4 or {
        row.get("contrast") for row in comparison_rows
    } != expected_contrasts:
        raise ValueError("human confirmatory comparisons do not match the protocol")
    if any(
        row.get("family") != "confirmatory_human"
        or row.get("adjustment") != "holm"
        or row.get("analysis_role") != "confirmatory"
        or row.get("claim_role") != "confirmatory"
        or row.get("noninferiority_margin")
        or row.get("guardrail_status")
        or not row.get("holm_adjusted_p")
        for row in comparison_rows
    ):
        raise ValueError("human confirmatory Holm family is incomplete")

    crosscheck_outcomes = _read_csv(result_dir / "human_outcomes.csv")
    if len(crosscheck_outcomes) != expected_outputs or len({
        row.get("annotation_id") for row in crosscheck_outcomes
    }) != expected_outputs:
        raise ValueError("independent human-outcome cross-check coverage is incomplete")
    crosscheck_rows = _read_csv(result_dir / "confirmatory_comparisons.csv")
    if len(crosscheck_rows) != len(CONFIRMATORY_CONTRASTS) or {
        row.get("contrast") for row in crosscheck_rows
    } != expected_contrasts:
        raise ValueError("independent human confirmatory cross-check is incomplete")
    canonical_by_contrast = {row["contrast"]: row for row in comparison_rows}
    for row in crosscheck_rows:
        if (
            row.get("family") != "confirmatory_human"
            or row.get("adjustment") != "holm"
            or row.get("analysis_role") != "confirmatory"
        ):
            raise ValueError("independent human confirmatory cross-check provenance is invalid")
        canonical = canonical_by_contrast[row["contrast"]]
        if (
            row.get("first_condition") != canonical.get("first_condition")
            or row.get("second_condition") != canonical.get("second_condition")
            or row.get("metric") != canonical.get("metric")
        ):
            raise ValueError("independent human confirmatory cross-check mapping differs")
        _require_locked_float(
            row.get("mean_difference_first_minus_second"),
            canonical.get("mean_difference_first_minus_second"),
            f"{row['contrast']} independent point estimate",
        )

    _verify_hash_map(annotation_dir, summary.get("annotation_inputs"), "annotation input")
    _verify_hash_map(human_dir, summary.get("human_artifacts"), "human artifact")
    _validate_human_role_artifacts(summary, human_dir, load_guardrail_role_lock())
    key_rows = _read_csv(key_path)
    selected_digest = _selected_run_records_digest(key_rows, runs_dir)
    if selected_digest != manifest.get("selected_run_records_sha256"):
        raise ValueError("selected run records differ from annotation manifest")
    if selected_digest != summary.get("selected_run_records_sha256"):
        raise ValueError("selected run records differ from human analysis")


def freeze(config_path: Path, destination_root: Path) -> Path:
    config_path = config_path.resolve()
    config = load_config(config_path)
    enforce_clean_git(config)
    mode_lock_path = enforce_mode_selection_lock(config)
    pilot_approval_path = enforce_pilot_approval_gate(config, mode_lock_path)
    raw_path = ROOT / config.get("results_raw", "results/raw.csv")
    result_dir = raw_path.parent
    runs_dir = ROOT / config.get("runs_dir", "runs")
    target = destination_root.resolve() / config["experiment_id"]
    if target.exists():
        raise FileExistsError(
            f"refusing to replace frozen evidence bundle: {target}"
        )

    for name in REQUIRED_RESULT_FILES:
        if not (result_dir / name).exists():
            raise FileNotFoundError(f"missing required result: {result_dir / name}")
    metadata = json.loads((result_dir / "run_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("error_count") != 0:
        raise ValueError("cannot freeze a run with generation errors")
    if metadata.get("experiment_id") != config["experiment_id"]:
        raise ValueError("run metadata and config use different experiment ids")

    raw_rows = read_raw(raw_path)
    validate_grid(raw_rows, config)
    full_run = requires_human_evidence(config)
    strict_generation = requires_strict_generation_provenance(config)
    frontier_review_dir = enforce_frontier_review_gate(config)
    run_records = validate_run_records(
        runs_dir,
        config,
        require_complete_provenance=strict_generation,
    )
    if strict_generation:
        validate_run_metadata(metadata, config, config_path)
        validate_run_bundle_provenance(run_records, metadata)
        validate_current_generation_environment(metadata)
        if mode_lock_path is not None:
            mode_lock = json.loads(mode_lock_path.read_text(encoding="utf-8"))
            if metadata.get("generator_model") != mode_lock.get("generator_model"):
                raise ValueError("run metadata model differs from the mode-selection lock")
            if metadata.get("openai_base_url") != mode_lock.get("endpoint"):
                raise ValueError("run metadata endpoint differs from the mode-selection lock")
    validate_analysis_protocol(result_dir)
    if full_run:
        validate_full_human_evidence(
            config_path,
            result_dir,
            runs_dir,
            config,
        )

    target.mkdir(parents=True)
    _copy(config_path, target / "config.yaml")
    result_files = REQUIRED_RESULT_FILES + OPTIONAL_RESULT_FILES
    if full_run:
        result_files += FULL_HUMAN_CROSSCHECK_FILES
    for name in result_files:
        source = result_dir / name
        if source.exists():
            _copy(source, target / "results" / name)
    annotation_dir = result_dir / "annotations"
    excluded_private_files = _copy_annotation_artifacts_without_private_key(
        annotation_dir,
        target / "results" / "annotations",
    ) if annotation_dir.exists() else {}
    human_result_dir = result_dir / "human_results"
    if human_result_dir.exists():
        shutil.copytree(human_result_dir, target / "results" / "human_results")
    if frontier_review_dir is not None:
        shutil.copytree(frontier_review_dir, target / "frontier_review")
    if mode_lock_path is not None:
        _copy(mode_lock_path, target / "decisions" / mode_lock_path.name)
        for configured in (
            config.get("mode_selection_record_path"),
            config.get("mode_selection_config_path"),
        ):
            if isinstance(configured, str) and configured:
                source = Path(configured)
                source = source if source.is_absolute() else ROOT / source
                _copy(source, target / "decisions" / source.name)
    if pilot_approval_path is not None:
        _copy(pilot_approval_path, target / "decisions" / pilot_approval_path.name)
    for configured in (
        config.get("pilot_validation_path"),
        config.get("pilot_config_path"),
    ):
        if isinstance(configured, str) and configured:
            source = Path(configured)
            source = source if source.is_absolute() else ROOT / source
            if source.is_file():
                _copy(source, target / "decisions" / source.name)
    for source in run_records:
        _copy(source, target / "runs" / source.name)

    for relative in HASHED_INPUTS:
        source = ROOT / relative
        if source.exists():
            _copy(source, target / "source_snapshot" / relative)
    for relative in SOURCE_SNAPSHOT_FILES:
        source = ROOT / relative
        if source.exists():
            _copy(source, target / "source_snapshot" / relative)

    for name in ["retrieval_audit.csv", "retrieval_audit.json"]:
        source = ROOT / "results" / name
        if source.exists():
            _copy(source, target / "retrieval_audit" / name)

    hashed_files = sorted(path for path in target.rglob("*") if path.is_file())
    manifest = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "files": {
            path.relative_to(target).as_posix(): file_sha256(path)
            for path in hashed_files
        },
        "excluded_private_files": excluded_private_files,
    }
    (target / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config.yaml"))
    parser.add_argument("--destination", default=str(ROOT / "results" / "frozen"))
    args = parser.parse_args()
    target = freeze(Path(args.config), Path(args.destination))
    print(f"Frozen evidence bundle: {target}")


if __name__ == "__main__":
    main()
