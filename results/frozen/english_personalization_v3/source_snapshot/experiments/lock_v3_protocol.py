"""Create v3 protocol and pilot locks from validated machine artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.run_v3 import (
    file_sha256,
    load_v3_config,
    validate_v3_run_bundle,
)


ROOT = Path(__file__).resolve().parents[1]


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")
    return value


def _path_label(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _require_approval_identity(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("approved_by must be non-empty")
    normalized = value.strip()
    if not normalized:
        raise ValueError("approved_by must be non-empty")
    return normalized


def _validate_pilot_quality_decision(
    quality_decision_path: Path,
    *,
    pilot_config_path: Path,
    pilot_validation_path: Path,
    pilot: dict[str, Any],
    validation: dict[str, Any],
) -> dict[str, Any]:
    """Validate and summarize the human content-quality approval artifact."""

    decision = _read_object(
        quality_decision_path, "v3 pilot quality decision"
    )
    schema_version = decision.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != 1:
        raise ValueError("v3 pilot quality decision must use schema_version=1")
    if decision.get("status") != "approved":
        raise ValueError("v3 pilot quality decision status must be 'approved'")
    if decision.get("content_quality_passed") is not True:
        raise ValueError(
            "v3 pilot quality decision requires content_quality_passed=true"
        )
    if decision.get("experiment_id") != pilot["experiment_id"]:
        raise ValueError(
            "v3 pilot quality decision does not match the pilot experiment"
        )
    if decision.get("config_sha256") != file_sha256(pilot_config_path):
        raise ValueError(
            "v3 pilot quality decision is not bound to the pilot config"
        )
    if decision.get("pilot_validation_sha256") != file_sha256(
        pilot_validation_path
    ):
        raise ValueError(
            "v3 pilot quality decision is not bound to the pilot validation"
        )
    manifest_sha256 = validation.get("run_record_manifest_sha256")
    if not isinstance(manifest_sha256, str) or not manifest_sha256:
        raise ValueError(
            "v3 pilot validation is missing run_record_manifest_sha256"
        )
    if decision.get("run_record_manifest_sha256") != manifest_sha256:
        raise ValueError(
            "v3 pilot quality decision is not bound to the validated run manifest"
        )
    dialogues_reviewed = decision.get("dialogues_reviewed")
    if (
        isinstance(dialogues_reviewed, bool)
        or not isinstance(dialogues_reviewed, int)
        or dialogues_reviewed != 160
    ):
        raise ValueError(
            "v3 pilot quality decision must cover exactly 160 dialogues"
        )
    approved_by = _require_approval_identity(decision.get("approved_by"))
    return {
        "schema_version": decision["schema_version"],
        "status": decision["status"],
        "content_quality_passed": decision["content_quality_passed"],
        "experiment_id": decision["experiment_id"],
        "approved_by": approved_by,
        "dialogues_reviewed": decision["dialogues_reviewed"],
        "config_sha256": decision["config_sha256"],
        "pilot_validation_sha256": decision[
            "pilot_validation_sha256"
        ],
        "run_record_manifest_sha256": decision[
            "run_record_manifest_sha256"
        ],
    }


def _assert_shared_protocol(left: dict[str, Any], right: dict[str, Any]) -> None:
    for field in (
        "seed",
        "profiles",
        "scenarios",
        "conditions",
        "generation",
        "output_contract",
    ):
        if left.get(field) != right.get(field):
            raise ValueError(f"v3 configs differ on frozen protocol field: {field}")


def _validate_run_metadata_binding(
    validation_path: Path,
    validation: dict[str, Any],
    config_path: Path,
    config: dict[str, Any],
    expected_calls: int,
    label: str,
) -> None:
    metadata_path = validation_path.parent / "run_metadata.json"
    if (
        not metadata_path.is_file()
        or validation.get("run_metadata_sha256") != file_sha256(metadata_path)
    ):
        raise ValueError(f"{label} run metadata is missing or differs from validation")
    metadata = _read_object(metadata_path, f"{label} run metadata")
    if metadata.get("completed_files") != expected_calls:
        raise ValueError(f"{label} run metadata does not match the current protocol")
    bundle = validate_v3_run_bundle(config, config_path)
    expected_validation = {
        "run_record_manifest_sha256": bundle["run_record_manifest_sha256"],
        "raw_csv_sha256": bundle["raw_csv_sha256"],
        "response_models": bundle["response_models"],
        "system_fingerprints": bundle["system_fingerprints"],
        "retry_audit_by_condition": bundle["retry_audit"]["by_condition"],
        "retry_audit_all": bundle["retry_audit"]["all"],
        "truncation_gate_pass": bundle["truncation_gate_pass"],
        "format_gate_pass": bundle["format_gate_pass"],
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
    changed = [
        field
        for field, expected in expected_validation.items()
        if validation.get(field) != expected
    ]
    if changed:
        raise ValueError(
            f"{label} validation differs from the actual run bundle: "
            + ", ".join(changed)
        )


def _write_new(path: Path, payload: dict[str, Any]) -> Path:
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"refusing to replace an existing v3 decision lock: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def write_v3_protocol_lock(
    *,
    full_config_path: Path,
    dev_config_path: Path,
    dev_validation_path: Path,
    output_path: Path,
    approved_by: str,
    decision_note: str = "",
) -> Path:
    full_config_path = full_config_path.resolve()
    dev_config_path = dev_config_path.resolve()
    dev_validation_path = dev_validation_path.resolve()
    full = load_v3_config(full_config_path)
    dev = load_v3_config(dev_config_path)
    if full["stage"] != "full" or dev["stage"] != "development":
        raise ValueError("protocol locking requires full and development v3 configs")
    _assert_shared_protocol(full, dev)
    validation = _read_object(dev_validation_path, "v3 development validation")
    if (
        validation.get("schema_version") != 1
        or validation.get("experiment_id") != dev["experiment_id"]
        or validation.get("status") != "ready_for_author_approval"
        or validation.get("technical_checks_pass") is not True
        or validation.get("completed") != 20
        or validation.get("expected") != 20
        or validation.get("error_count") != 0
        or validation.get("format_gate_pass") is not True
        or validation.get("truncation_gate_pass") is not True
        or validation.get("config_sha256") != file_sha256(dev_config_path)
    ):
        raise ValueError("v3 development validation is not eligible for protocol lock")
    _validate_run_metadata_binding(
        dev_validation_path,
        validation,
        dev_config_path,
        dev,
        20,
        "v3 development",
    )
    payload = {
        "schema_version": 1,
        "status": "locked",
        "experiment_id": full["experiment_id"],
        "locked_at": datetime.now(timezone.utc).isoformat(),
        "approved_by": _require_approval_identity(approved_by),
        "decision_note": decision_note.strip(),
        "full_config_path": _path_label(full_config_path),
        "full_config_sha256": file_sha256(full_config_path),
        "dev_config_path": _path_label(dev_config_path),
        "dev_config_sha256": file_sha256(dev_config_path),
        "dev_validation_path": _path_label(dev_validation_path),
        "dev_validation_sha256": file_sha256(dev_validation_path),
        "development_check": {
            "completed": validation["completed"],
            "error_count": validation["error_count"],
            "exact_12_turn_rate": validation["exact_12_turn_rate"],
            "accepted_exact_12_turn_rate": validation[
                "accepted_exact_12_turn_rate"
            ],
            "attempt_level_output_contract_rate": validation[
                "attempt_level_output_contract_rate"
            ],
            "attempt_level_output_contract_rate_by_condition": validation[
                "attempt_level_output_contract_rate_by_condition"
            ],
            "format_gate_pass": validation["format_gate_pass"],
            "format_gate_scope": validation["format_gate_scope"],
            "attempt_level_output_contract_role": validation[
                "attempt_level_output_contract_role"
            ],
            "graph_targets_mean_visible_target_recall": validation[
                "graph_targets_mean_visible_target_recall"
            ],
            "evidence_role": "development_only_not_paper_evidence",
        },
        "protocol": {
            "seed": full["seed"],
            "profiles": full["profiles"],
            "scenarios": full["scenarios"],
            "conditions": full["conditions"],
            "n_per_cell": full["n_per_cell"],
            "expected_calls": full["expected_calls"],
            "generation": full["generation"],
            "output_contract": full["output_contract"],
            "human_sample": "40 profile-pair/scenario units; 80 dialogues per reviewer",
            "naturalness_noninferiority_margin": -0.5,
            "naturalness_qwk_gate": 0.60,
            "target_ac1_gate": 0.80,
            "bootstrap_design": "crossed_pair_and_scenario_cluster_resampling",
        },
    }
    return _write_new(output_path, payload)


def write_v3_pilot_approval(
    *,
    full_config_path: Path,
    pilot_config_path: Path,
    pilot_validation_path: Path,
    quality_decision_path: Path,
    output_path: Path,
    approved_by: str,
    decision_note: str = "",
) -> Path:
    full_config_path = full_config_path.resolve()
    pilot_config_path = pilot_config_path.resolve()
    pilot_validation_path = pilot_validation_path.resolve()
    quality_decision_path = quality_decision_path.resolve()
    full = load_v3_config(full_config_path)
    pilot = load_v3_config(pilot_config_path)
    if full["stage"] != "full" or pilot["stage"] != "pilot":
        raise ValueError("pilot approval requires full and pilot v3 configs")
    _assert_shared_protocol(full, pilot)
    validation = _read_object(pilot_validation_path, "v3 pilot validation")
    if (
        validation.get("schema_version") != 1
        or validation.get("experiment_id") != pilot["experiment_id"]
        or validation.get("status") != "passed"
        or validation.get("completed") != 160
        or validation.get("expected") != 160
        or validation.get("error_count") != 0
        or validation.get("format_gate_pass") is not True
        or validation.get("truncation_gate_pass") is not True
        or validation.get("config_sha256") != file_sha256(pilot_config_path)
    ):
        raise ValueError("v3 pilot validation has not passed every approval gate")
    _validate_run_metadata_binding(
        pilot_validation_path,
        validation,
        pilot_config_path,
        pilot,
        160,
        "v3 pilot",
    )
    quality_decision_summary = _validate_pilot_quality_decision(
        quality_decision_path,
        pilot_config_path=pilot_config_path,
        pilot_validation_path=pilot_validation_path,
        pilot=pilot,
        validation=validation,
    )
    payload = {
        "schema_version": 1,
        "status": "approved",
        "experiment_id": full["experiment_id"],
        "approved_at": datetime.now(timezone.utc).isoformat(),
        "approved_by": _require_approval_identity(approved_by),
        "decision_note": decision_note.strip(),
        "full_config_path": _path_label(full_config_path),
        "full_config_sha256": file_sha256(full_config_path),
        "pilot_config_path": _path_label(pilot_config_path),
        "pilot_config_sha256": file_sha256(pilot_config_path),
        "pilot_validation_path": _path_label(pilot_validation_path),
        "pilot_validation_sha256": file_sha256(pilot_validation_path),
        "quality_decision_path": _path_label(quality_decision_path),
        "quality_decision_sha256": file_sha256(quality_decision_path),
        "quality_decision_summary": quality_decision_summary,
    }
    return _write_new(output_path, payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    protocol = subparsers.add_parser("protocol")
    protocol.add_argument("--full-config", default=str(ROOT / "experiments" / "config-v3.yaml"))
    protocol.add_argument("--dev-config", default=str(ROOT / "experiments" / "config-v3-dev.yaml"))
    protocol.add_argument("--dev-validation", default=str(ROOT / "results" / "v3-dev-r11" / "dev_validation.json"))
    protocol.add_argument("--output", default=str(ROOT / "paper_output" / "v3_protocol_lock.json"))
    protocol.add_argument("--approved-by", required=True)
    protocol.add_argument("--decision-note", default="")
    pilot = subparsers.add_parser("pilot")
    pilot.add_argument("--full-config", default=str(ROOT / "experiments" / "config-v3.yaml"))
    pilot.add_argument("--pilot-config", default=str(ROOT / "experiments" / "config-v3-pilot.yaml"))
    pilot.add_argument("--pilot-validation", default=str(ROOT / "results" / "v3-pilot-r3" / "pilot_validation.json"))
    pilot.add_argument(
        "--quality-decision",
        default=str(ROOT / "paper_output" / "v3_pilot_quality_decision.json"),
    )
    pilot.add_argument("--output", default=str(ROOT / "paper_output" / "v3_pilot_approval.json"))
    pilot.add_argument("--approved-by", required=True)
    pilot.add_argument("--decision-note", default="")
    args = parser.parse_args()
    if args.command == "protocol":
        path = write_v3_protocol_lock(
            full_config_path=Path(args.full_config),
            dev_config_path=Path(args.dev_config),
            dev_validation_path=Path(args.dev_validation),
            output_path=Path(args.output),
            approved_by=args.approved_by,
            decision_note=args.decision_note,
        )
    else:
        path = write_v3_pilot_approval(
            full_config_path=Path(args.full_config),
            pilot_config_path=Path(args.pilot_config),
            pilot_validation_path=Path(args.pilot_validation),
            quality_decision_path=Path(args.quality_decision),
            output_path=Path(args.output),
            approved_by=args.approved_by,
            decision_note=args.decision_note,
        )
    print(f"Wrote v3 decision lock: {path}")


if __name__ == "__main__":
    main()
