"""Authoritative v3 full runner after written-rubric selector review round 2.

The approved development and pilot bundles fingerprint ``run_v3.py`` and the
original selector analyzer.  This additive entry point leaves those sources
unchanged, revalidates every round-2 input immediately before a full run, and
binds the resulting gate receipt into full-run metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import experiments.run_v3 as legacy_runner
from experiments.analyze_v3_frontier_comparison import (
    _adjudication_html,
    _load_adjudication,
    analyze_v3_frontier_comparison,
    verify_v3_frontier_final_manifest,
)
from experiments.analyze_v3_selector_round2 import (
    ADJUDICATION_COMPLETED_FILENAME,
    DEFAULT_COMPLETED_DIR,
    DEFAULT_MANIFEST,
    DEFAULT_PRIVATE_KEY,
    SAFETY_APP_FILENAME,
    SAFETY_QUEUE_FILENAME,
    apply_round2_agreement_policy,
    _safety_alerts,
    _safety_html,
    _safety_queue,
    _load_safety_confirmation,
    validate_round2_completed_bundle,
)
from experiments.export_v3_frontier_comparison import _sha256_json, file_sha256
from experiments.prepare_v3_selector_round2 import (
    DEFAULT_DIAGNOSTIC,
    DEFAULT_ROUND1_MANIFEST,
    DEFAULT_RUBRIC_GUIDE,
    EVIDENCE_ROLE,
    PREPARER_SOURCE,
    REVIEW_ROUND,
)
from generation.generate import git_revision


ROOT = Path(__file__).resolve().parents[1]
LAUNCH_RECEIPT_FILENAME = "round2_selector_launch_gate.json"


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return value


def _local_artifact(base: Path, name: Any, label: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError(f"unsafe {label} path")
    path = (base / name).resolve()
    if path.parent != base.resolve() or not path.is_file():
        raise ValueError(f"missing or unsafe {label}: {name!r}")
    return path


def _completed_paths() -> dict[str, Path]:
    return {
        reviewer_id: DEFAULT_COMPLETED_DIR
        / f"v3_frontier_comparison_round2_{reviewer_id}_complete.json"
        for reviewer_id in ("R1", "R2")
    }


def _enforce_selector_effect_gate(config: Mapping[str, Any]) -> Path | None:
    """Apply the frozen selector effect and automatic-audit gates without κ gating."""

    if config["stage"] != "full":
        return None
    configured = config.get("selector_review_summary_path")
    if not isinstance(configured, str) or not configured:
        raise ValueError("full v3 config requires selector_review_summary_path")
    summary_path = (ROOT / configured).resolve()
    final_manifest_path = summary_path.parent / "final_manifest.json"
    if not summary_path.is_file() or not final_manifest_path.is_file():
        raise FileNotFoundError("v3 selector review summary/manifest is incomplete")
    summary = _read_object(summary_path, "v3 selector summary")
    required_true = (
        "analysis_complete",
        "appropriateness_noninferiority_pass",
        "scenario_fit_noninferiority_pass",
        "freeze_ready",
    )
    blockers = [field for field in required_true if summary.get(field) is not True]
    if summary.get("seed") != 20260710:
        blockers.append("seed")
    if summary.get("unresolved_adjudication_count") != 0:
        blockers.append("unresolved_adjudication_count")
    if summary.get("graph_missing_prerequisite_count") != 0:
        blockers.append("graph_missing_prerequisite_count")
    safety = summary.get("round2_safety_confirmation", {})
    if safety.get("unresolved_count") != 0:
        blockers.append("unresolved_round2_safety_confirmation")
    if safety.get("confirmed_implementation_defect") is not False:
        blockers.append("confirmed_implementation_defect")
    if blockers:
        raise RuntimeError(
            "v3 selector review has not passed the generation gate: "
            + ", ".join(blockers)
        )
    final_manifest = _read_object(final_manifest_path, "selector final manifest")
    if final_manifest.get("summary_sha256") != file_sha256(summary_path):
        raise ValueError("v3 selector final manifest is not bound to summary.json")
    verified_manifest = verify_v3_frontier_final_manifest(final_manifest_path)
    if verified_manifest.get("freeze_ready") is not True:
        raise RuntimeError("v3 selector final manifest is not freeze-ready")

    audit_configured = config.get("selector_audit_path")
    if not isinstance(audit_configured, str) or not audit_configured:
        raise ValueError("full v3 config requires selector_audit_path")
    audit_path = (ROOT / audit_configured).resolve()
    audit = _read_object(audit_path, "v3 selector audit")
    if summary.get("selector_audit_sha256") != legacy_runner.sha256_json(audit):
        raise ValueError("selector review is not bound to the current 80-cell audit")
    aggregate = audit.get("aggregate")
    if not isinstance(aggregate, Mapping):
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
        raise RuntimeError("v3 selector audit did not pass the automatic gate")
    return summary_path


def enforce_v3_round2_selector_review_gate(
    config: dict[str, Any],
    *,
    manifest_path: Path | None = None,
    private_key_path: Path | None = None,
    completed_paths: Mapping[str, Path] | None = None,
    rubric_guide_path: Path | None = None,
    calibration_guide_path: Path | None = None,
    diagnostic_path: Path | None = None,
    round1_manifest_path: Path | None = None,
    expected_bootstrap_iterations: int = 5000,
) -> dict[str, Any] | None:
    """Revalidate independent written-rubric inputs and reject legacy summaries."""

    if calibration_guide_path is not None:
        rubric_guide_path = calibration_guide_path
    summary_path = (
        _enforce_selector_effect_gate(config)
        if config.get("selector_review_summary_path")
        else legacy_runner.enforce_v3_selector_review_gate(config)
    )
    if summary_path is None:
        return None
    summary_path = summary_path.resolve()
    summary = _read_object(summary_path, "v3 selector summary")
    if summary.get("review_round") != REVIEW_ROUND:
        raise ValueError("v3 full generation requires selector review_round=2")
    if summary.get("evidence_role") != EVIDENCE_ROLE:
        raise ValueError(
            "v3 full generation requires confirmatory round-2 evidence_role"
        )

    validation_record = summary.get("round2_completion_validation")
    if not isinstance(validation_record, Mapping):
        raise ValueError("round-2 summary has no completion validation record")
    validation_path = _local_artifact(
        summary_path.parent,
        validation_record.get("path"),
        "round-2 completion validation",
    )
    if (
        validation_record.get("status") != "valid"
        or file_sha256(validation_path) != validation_record.get("sha256")
    ):
        raise ValueError("round-2 completion validation hash/status mismatch")

    manifest_path = (manifest_path or DEFAULT_MANIFEST).resolve()
    private_key_path = (private_key_path or DEFAULT_PRIVATE_KEY).resolve()
    completed = {
        reviewer_id: Path(path).resolve()
        for reviewer_id, path in (completed_paths or _completed_paths()).items()
    }
    rubric_guide_path = (
        rubric_guide_path or DEFAULT_RUBRIC_GUIDE
    ).resolve()
    diagnostic_path = (diagnostic_path or DEFAULT_DIAGNOSTIC).resolve()
    round1_manifest_path = (
        round1_manifest_path or DEFAULT_ROUND1_MANIFEST
    ).resolve()
    recomputed_validation, bundle = validate_round2_completed_bundle(
        manifest_path,
        private_key_path,
        completed,
        rubric_guide_path=rubric_guide_path,
        diagnostic_path=diagnostic_path,
        round1_manifest_path=round1_manifest_path,
    )
    stored_validation = _read_object(
        validation_path, "stored round-2 completion validation"
    )
    if stored_validation != recomputed_validation:
        raise ValueError("stored round-2 validation differs from current inputs/source")
    if stored_validation.get("eligible_for_frozen_analyzer") is not True:
        raise ValueError("round-2 completion validation is not evidence-eligible")

    inputs = summary.get("input_artifacts")
    if not isinstance(inputs, Mapping):
        raise ValueError("round-2 summary has no input artifact hashes")
    expected_inputs = {
        "export_manifest_sha256": stored_validation["manifest_sha256"],
        "private_key_sha256": stored_validation["private_key_sha256"],
        "completed_review_sha256": stored_validation["completed_review_sha256"],
        "round2_completion_validation_sha256": file_sha256(validation_path),
    }
    if any(inputs.get(field) != value for field, value in expected_inputs.items()):
        raise ValueError("round-2 summary is not bound to its validated review inputs")
    if summary.get("rubric") != stored_validation.get("rubric"):
        raise ValueError("round-2 summary rubric differs from validation")

    analysis_protocol = summary.get("round2_analysis_protocol")
    if (
        not isinstance(analysis_protocol, Mapping)
        or analysis_protocol.get("bootstrap_iterations")
        != expected_bootstrap_iterations
        or analysis_protocol.get("validator_source_sha256")
        != stored_validation["validator_source_sha256"]
        or analysis_protocol.get("frozen_analysis_source_sha256")
        != summary.get("analysis_source_sha256")
    ):
        raise ValueError("round-2 analysis protocol/source binding is invalid")

    adjudication_state = summary.get("adjudication")
    if not isinstance(adjudication_state, Mapping):
        raise ValueError("round-2 summary has no adjudication state")
    adjudication_count = adjudication_state.get("queue_count")
    adjudication_record = summary.get("round2_adjudication_input")
    adjudication_path: Path | None = None
    if isinstance(adjudication_count, int) and adjudication_count > 0:
        if not isinstance(adjudication_record, Mapping):
            raise ValueError("round-2 adjudication input is not preserved")
        adjudication_path = _local_artifact(
            summary_path.parent,
            adjudication_record.get("path"),
            "round-2 adjudication",
        )
        if (
            adjudication_path.name != ADJUDICATION_COMPLETED_FILENAME
            or file_sha256(adjudication_path) != adjudication_record.get("sha256")
            or inputs.get("adjudication_sha256") != file_sha256(adjudication_path)
        ):
            raise ValueError("round-2 adjudication hash/path mismatch")
    elif (
        adjudication_count != 0
        or adjudication_record is not None
        or inputs.get("adjudication_sha256") is not None
    ):
        raise ValueError("round-2 empty adjudication state is inconsistent")

    base_summary, base_queue, base_detail = analyze_v3_frontier_comparison(
        manifest_path,
        private_key_path,
        completed,
        adjudication_path=adjudication_path,
        bootstrap_iterations=expected_bootstrap_iterations,
    )
    apply_round2_agreement_policy(base_summary, base_detail)
    for field, expected in base_summary.items():
        if field == "input_artifacts":
            if any(inputs.get(name) != value for name, value in expected.items()):
                raise ValueError("round-2 base analysis input hashes differ")
        elif summary.get(field) != expected:
            raise ValueError(f"round-2 summary differs from recomputed {field}")
    analysis_queue_path = summary_path.parent / "adjudication_queue.json"
    detail_path = summary_path.parent / "detail.json"
    if (
        _read_object(analysis_queue_path, "stored adjudication queue") != base_queue
        or json.loads(detail_path.read_text(encoding="utf-8")) != base_detail
        or (summary_path.parent / "adjudication.html").read_text(encoding="utf-8")
        != _adjudication_html(base_queue)
    ):
        raise ValueError("stored selector analysis differs from recomputed evidence")
    if adjudication_path is not None:
        resolutions = _load_adjudication(adjudication_path, base_queue)
        if len(resolutions) != adjudication_count:
            raise ValueError("round-2 adjudication is not 40-cell analysis complete")

    safety = summary.get("round2_safety_confirmation")
    if not isinstance(safety, Mapping):
        raise ValueError("round-2 summary has no safety-confirmation state")
    queue_path = summary_path.parent / SAFETY_QUEUE_FILENAME
    app_path = summary_path.parent / SAFETY_APP_FILENAME
    if not queue_path.is_file() or not app_path.is_file():
        raise FileNotFoundError("round-2 safety queue/app is missing")
    if (
        file_sha256(queue_path) != safety.get("queue_sha256")
        or file_sha256(app_path) != safety.get("app_sha256")
        or inputs.get("round2_safety_queue_sha256") != file_sha256(queue_path)
    ):
        raise ValueError("round-2 safety queue/app hash mismatch")
    queue = _read_object(queue_path, "round-2 safety queue")
    if queue != _safety_queue(_safety_alerts(base_detail, bundle)):
        raise ValueError("round-2 safety queue differs from recomputed evidence")
    if app_path.read_text(encoding="utf-8") != _safety_html(queue):
        raise ValueError("round-2 safety app differs from current validator")
    immutable = queue.get("immutable_sha256")
    queue_content = dict(queue)
    queue_content.pop("immutable_sha256", None)
    if immutable != _sha256_json(queue_content):
        raise ValueError("round-2 safety queue immutable hash mismatch")
    queue_count = queue.get("queue_count")
    if (
        not isinstance(queue_count, int)
        or queue_count < 0
        or not isinstance(queue.get("items"), list)
        or len(queue["items"]) != queue_count
        or safety.get("queue_count") != queue_count
        or safety.get("unresolved_count") != 0
        or safety.get("confirmed_implementation_defect") is not False
    ):
        raise RuntimeError("round-2 safety confirmation is not fully resolved")

    confirmation_path: Path | None = None
    confirmed_count = 0
    implementation_defect = False
    if queue_count:
        confirmation_path = _local_artifact(
            summary_path.parent,
            safety.get("confirmation_path"),
            "round-2 safety confirmation",
        )
        confirmation_hash = file_sha256(confirmation_path)
        if (
            confirmation_hash != safety.get("confirmation_sha256")
            or inputs.get("round2_safety_confirmation_sha256")
            != confirmation_hash
        ):
            raise ValueError("round-2 safety confirmation hash mismatch")
        confirmed_count, implementation_defect = _load_safety_confirmation(
            confirmation_path, queue
        )
    elif (
        safety.get("confirmation_path") is not None
        or safety.get("confirmation_sha256") is not None
        or inputs.get("round2_safety_confirmation_sha256") is not None
    ):
        raise ValueError("empty round-2 safety queue has a confirmation artifact")
    if (
        confirmed_count != queue_count
        or safety.get("completed_count") != queue_count
        or implementation_defect
    ):
        raise RuntimeError(
            "round-2 safety confirmation is incomplete or confirms an implementation defect"
        )

    final_manifest_path = summary_path.parent / "final_manifest.json"
    final_manifest = _read_object(final_manifest_path, "selector final manifest")
    verified_manifest = verify_v3_frontier_final_manifest(final_manifest_path)
    if (
        verified_manifest.get("freeze_ready") is not True
        or final_manifest.get("input_artifacts") != dict(inputs)
    ):
        raise ValueError("selector final manifest is not bound to round-2 inputs")

    return {
        "schema_version": 1,
        "status": "passed",
        "review_round": REVIEW_ROUND,
        "evidence_role": EVIDENCE_ROLE,
        "selector_summary_sha256": file_sha256(summary_path),
        "selector_final_manifest_sha256": file_sha256(final_manifest_path),
        "round2_completion_validation_sha256": file_sha256(validation_path),
        "round2_safety_queue_sha256": file_sha256(queue_path),
        "round2_safety_confirmation_sha256": (
            file_sha256(confirmation_path) if confirmation_path is not None else None
        ),
        "selector_inventory_sha256": stored_validation[
            "selector_inventory_sha256"
        ],
        "rubric": stored_validation["rubric"],
        "round2_source_sha256": {
            "experiments/prepare_v3_selector_round2.py": file_sha256(
                PREPARER_SOURCE
            ),
            "experiments/analyze_v3_selector_round2.py": stored_validation[
                "validator_source_sha256"
            ],
            "experiments/run_v3_round2.py": file_sha256(Path(__file__).resolve()),
        },
    }


def _write_launch_receipt(
    config: Mapping[str, Any], config_path: Path, gate: Mapping[str, Any]
) -> Path:
    revision = git_revision()
    if not revision:
        raise RuntimeError("cannot bind round-2 launch gate outside a Git revision")
    result_dir = (ROOT / str(config["results_raw"])).parent
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / LAUNCH_RECEIPT_FILENAME
    payload = {
        "schema_version": 1,
        "status": "passed",
        "experiment_id": config["experiment_id"],
        "git_revision": revision,
        "config_sha256": file_sha256(config_path),
        "gate": dict(gate),
    }
    if path.exists():
        if _read_object(path, "existing round-2 launch receipt") != payload:
            raise RuntimeError(
                "refusing to replace a launch receipt with different round-2 inputs"
            )
        return path
    runs_dir = (ROOT / str(config["runs_dir"])).resolve()
    metadata_path = result_dir / "run_metadata.json"
    raw_path = (ROOT / str(config["results_raw"])).resolve()
    if (
        (runs_dir.is_dir() and any(runs_dir.glob("*.json")))
        or metadata_path.exists()
        or raw_path.exists()
    ):
        raise RuntimeError(
            "existing full-run outputs have no matching round-2 launch receipt"
        )
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2) + "\n")
    return path


def _bind_receipt_to_run_metadata(
    config: Mapping[str, Any], receipt_path: Path, expected_receipt_sha256: str
) -> None:
    metadata_path = (ROOT / str(config["results_raw"])).parent / "run_metadata.json"
    metadata = _read_object(metadata_path, "v3 full-run metadata")
    receipt = _read_object(receipt_path, "round-2 launch receipt")
    if (
        file_sha256(receipt_path) != expected_receipt_sha256
        or metadata.get("git_revision") != receipt.get("git_revision")
    ):
        raise ValueError("launch receipt changed during the full run")
    metadata["round2_selector_gate"] = {
        "status": "passed",
        "receipt_path": receipt_path.name,
        "receipt_sha256": expected_receipt_sha256,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def validate_round2_launch_receipt(
    config: dict[str, Any], config_path: Path
) -> Path:
    """Recompute the gate and verify the receipt attached to full-run metadata."""

    gate = enforce_v3_round2_selector_review_gate(config)
    if gate is None:
        raise RuntimeError("round-2 launch receipt is only valid for a full run")
    result_dir = (ROOT / str(config["results_raw"])).parent
    receipt_path = result_dir / LAUNCH_RECEIPT_FILENAME
    metadata_path = result_dir / "run_metadata.json"
    receipt = _read_object(receipt_path, "round-2 launch receipt")
    metadata = _read_object(metadata_path, "v3 full-run metadata")
    binding = metadata.get("round2_selector_gate")
    if (
        receipt.get("schema_version") != 1
        or receipt.get("status") != "passed"
        or receipt.get("experiment_id") != config["experiment_id"]
        or receipt.get("config_sha256") != file_sha256(config_path.resolve())
        or receipt.get("gate") != gate
        or not isinstance(binding, Mapping)
        or binding.get("status") != "passed"
        or binding.get("receipt_path") != receipt_path.name
        or binding.get("receipt_sha256") != file_sha256(receipt_path)
        or metadata.get("git_revision") != receipt.get("git_revision")
    ):
        raise ValueError("full-run metadata is not bound to the current round-2 gate")
    return receipt_path


def _run_legacy_after_round2_gate(config: Mapping[str, Any]) -> None:
    """Run the provenance-frozen generator without reapplying its obsolete κ gate."""

    summary_path = (ROOT / str(config["selector_review_summary_path"])).resolve()
    original_gate = legacy_runner.enforce_v3_selector_review_gate

    def already_enforced(inner_config: Mapping[str, Any]) -> Path:
        if (
            inner_config.get("experiment_id") != config.get("experiment_id")
            or inner_config.get("stage") != "full"
            or inner_config.get("selector_review_summary_path")
            != config.get("selector_review_summary_path")
        ):
            raise RuntimeError("legacy runner parsed a different full-run configuration")
        return summary_path

    legacy_runner.enforce_v3_selector_review_gate = already_enforced
    try:
        legacy_runner.main()
    finally:
        legacy_runner.enforce_v3_selector_review_gate = original_gate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config-v3.yaml"))
    parser.add_argument("--max-workers", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = legacy_runner.load_v3_config(config_path)
    if args.dry_run or config["stage"] != "full":
        legacy_runner.main()
        return
    gate = enforce_v3_round2_selector_review_gate(config)
    if gate is None:
        raise RuntimeError("round-2 selector gate did not run for full generation")
    # Run every non-mutating legacy preflight before creating the immutable
    # receipt, so a dirty checkout or stale protocol lock cannot leave an
    # orphan receipt that later blocks the valid committed revision.
    legacy_runner.enforce_clean_git(config)
    legacy_runner.enforce_mode_selection_lock(config)
    legacy_runner.enforce_v3_full_run_locks(config, config_path)
    receipt_path = _write_launch_receipt(config, config_path, gate)
    receipt_sha256 = file_sha256(receipt_path)
    _run_legacy_after_round2_gate(config)
    _bind_receipt_to_run_metadata(config, receipt_path, receipt_sha256)


if __name__ == "__main__":
    main()
