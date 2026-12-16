import json
import sys
from pathlib import Path

import pytest

import experiments.lock_v3_protocol as lock_v3_protocol
import experiments.run_v3 as run_v3
from experiments.run_v3 import file_sha256


def _bundle_fields(manifest_sha256, record_count):
    retry_by_condition = {
        "cefr_only": {"record_count": record_count // 2},
        "graph_targets": {"record_count": record_count // 2},
    }
    retry_all = {"record_count": record_count}
    return {
        "run_record_manifest_sha256": manifest_sha256,
        "raw_csv_sha256": "b" * 64,
        "response_models": ["test-model"],
        "system_fingerprints": ["test-fingerprint"],
        "retry_audit_by_condition": retry_by_condition,
        "retry_audit_all": retry_all,
        "truncation_gate_pass": True,
        "format_gate_pass": True,
        "format_gate_scope": "persisted_outputs_after_retry",
        "attempt_level_output_contract_role": (
            "diagnostic_no_automatic_threshold"
        ),
        "accepted_exact_12_turn_rate": 1.0,
        "exact_12_turn_rate": 1.0,
        "attempt_level_output_contract_rate": 1.0,
        "attempt_level_output_contract_rate_by_condition": {
            "cefr_only": 1.0,
            "graph_targets": 1.0,
        },
    }


def _validated_bundle(validation):
    return {
        "run_record_manifest_sha256": validation[
            "run_record_manifest_sha256"
        ],
        "raw_csv_sha256": validation["raw_csv_sha256"],
        "response_models": validation["response_models"],
        "system_fingerprints": validation["system_fingerprints"],
        "retry_audit": {
            "by_condition": validation["retry_audit_by_condition"],
            "all": validation["retry_audit_all"],
        },
        "truncation_gate_pass": validation["truncation_gate_pass"],
        "format_gate_pass": validation["format_gate_pass"],
        "format_gate_scope": validation["format_gate_scope"],
        "attempt_level_output_contract_role": validation[
            "attempt_level_output_contract_role"
        ],
        "accepted_exact_12_turn_rate": validation[
            "accepted_exact_12_turn_rate"
        ],
        "attempt_level_output_contract_rate": validation[
            "attempt_level_output_contract_rate"
        ],
        "attempt_level_output_contract_rate_by_condition": validation[
            "attempt_level_output_contract_rate_by_condition"
        ],
    }


@pytest.fixture
def quality_gate_fixture(tmp_path, monkeypatch):
    full_config_path = tmp_path / "config-v3.yaml"
    pilot_config_path = tmp_path / "config-v3-pilot.yaml"
    pilot_validation_path = tmp_path / "pilot_validation.json"
    quality_decision_path = tmp_path / "pilot_quality_decision.json"
    output_path = tmp_path / "pilot_approval.json"
    full_config_path.write_text("full config\n", encoding="utf-8")
    pilot_config_path.write_text("pilot config\n", encoding="utf-8")

    shared_protocol = {
        "seed": 20260710,
        "profiles": ["P1"],
        "scenarios": ["S1"],
        "conditions": ["cefr_only", "graph_targets"],
        "generation": {"max_tokens": 8192},
        "output_contract": {"turns": 12},
    }
    full_config = {
        **shared_protocol,
        "stage": "full",
        "experiment_id": "v3-full",
        "expected_calls": 800,
    }
    pilot_config = {
        **shared_protocol,
        "stage": "pilot",
        "experiment_id": "v3-pilot-r3",
        "expected_calls": 160,
    }

    def fake_load_v3_config(path):
        resolved = Path(path).resolve()
        if resolved == full_config_path.resolve():
            return full_config
        if resolved == pilot_config_path.resolve():
            return pilot_config
        raise AssertionError(f"unexpected config path: {resolved}")

    monkeypatch.setattr(
        lock_v3_protocol, "load_v3_config", fake_load_v3_config
    )
    monkeypatch.setattr(
        lock_v3_protocol,
        "_validate_run_metadata_binding",
        lambda *args, **kwargs: None,
    )

    pilot_metadata_path = tmp_path / "run_metadata.json"
    pilot_metadata_path.write_text("{}\n", encoding="utf-8")
    manifest_sha256 = "a" * 64
    validation = {
        "schema_version": 1,
        "experiment_id": pilot_config["experiment_id"],
        "status": "passed",
        "completed": 160,
        "expected": 160,
        "error_count": 0,
        "format_gate_pass": True,
        "truncation_gate_pass": True,
        "config_sha256": file_sha256(pilot_config_path),
        "run_metadata_sha256": file_sha256(pilot_metadata_path),
        "run_record_manifest_sha256": manifest_sha256,
        **_bundle_fields(manifest_sha256, 160),
    }
    pilot_validation_path.write_text(
        json.dumps(validation), encoding="utf-8"
    )
    decision = {
        "schema_version": 1,
        "status": "approved",
        "content_quality_passed": True,
        "experiment_id": pilot_config["experiment_id"],
        "config_sha256": file_sha256(pilot_config_path),
        "pilot_validation_sha256": file_sha256(pilot_validation_path),
        "run_record_manifest_sha256": manifest_sha256,
        "dialogues_reviewed": 160,
        "approved_by": "content-reviewer",
    }
    quality_decision_path.write_text(
        json.dumps(decision), encoding="utf-8"
    )

    return {
        "full_config_path": full_config_path,
        "pilot_config_path": pilot_config_path,
        "pilot_validation_path": pilot_validation_path,
        "quality_decision_path": quality_decision_path,
        "output_path": output_path,
        "validation": validation,
        "decision": decision,
        "full_config": full_config,
        "pilot_config": pilot_config,
    }


def _write_approval(paths):
    return lock_v3_protocol.write_v3_pilot_approval(
        full_config_path=paths["full_config_path"],
        pilot_config_path=paths["pilot_config_path"],
        pilot_validation_path=paths["pilot_validation_path"],
        quality_decision_path=paths["quality_decision_path"],
        output_path=paths["output_path"],
        approved_by="protocol-author",
    )


def _replace_decision(paths, **changes):
    decision = {**paths["decision"], **changes}
    paths["quality_decision_path"].write_text(
        json.dumps(decision), encoding="utf-8"
    )


def test_pilot_approval_binds_approved_quality_decision(quality_gate_fixture):
    paths = quality_gate_fixture
    approval_path = _write_approval(paths)
    approval = json.loads(approval_path.read_text(encoding="utf-8"))

    assert approval["quality_decision_path"] == str(
        paths["quality_decision_path"].resolve()
    )
    assert approval["quality_decision_sha256"] == file_sha256(
        paths["quality_decision_path"]
    )
    assert approval["quality_decision_summary"] == paths["decision"]


def test_pilot_approval_requires_explicit_quality_decision_path(
    quality_gate_fixture,
):
    paths = quality_gate_fixture
    with pytest.raises(TypeError, match="quality_decision_path"):
        lock_v3_protocol.write_v3_pilot_approval(
            full_config_path=paths["full_config_path"],
            pilot_config_path=paths["pilot_config_path"],
            pilot_validation_path=paths["pilot_validation_path"],
            output_path=paths["output_path"],
            approved_by="protocol-author",
        )


def test_pilot_approval_rejects_missing_quality_decision(quality_gate_fixture):
    paths = quality_gate_fixture
    paths["quality_decision_path"].unlink()

    with pytest.raises(ValueError, match="invalid v3 pilot quality decision"):
        _write_approval(paths)
    assert not paths["output_path"].exists()


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("schema_version", 2, "schema_version=1"),
        ("schema_version", True, "schema_version=1"),
        ("status", "rejected", "status must be 'approved'"),
        ("content_quality_passed", False, "content_quality_passed=true"),
        ("content_quality_passed", 1, "content_quality_passed=true"),
        ("experiment_id", "another-pilot", "pilot experiment"),
        ("config_sha256", "b" * 64, "pilot config"),
        ("pilot_validation_sha256", "b" * 64, "pilot validation"),
        ("run_record_manifest_sha256", "b" * 64, "run manifest"),
        ("dialogues_reviewed", 159, "exactly 160 dialogues"),
        ("dialogues_reviewed", 160.0, "exactly 160 dialogues"),
        ("approved_by", "   ", "approved_by must be non-empty"),
    ],
)
def test_pilot_approval_rejects_invalid_quality_decision_fields(
    quality_gate_fixture, field, replacement, message
):
    paths = quality_gate_fixture
    _replace_decision(paths, **{field: replacement})

    with pytest.raises(ValueError, match=message):
        _write_approval(paths)
    assert not paths["output_path"].exists()


@pytest.mark.parametrize(
    "missing_field",
    [
        "schema_version",
        "status",
        "content_quality_passed",
        "experiment_id",
        "config_sha256",
        "pilot_validation_sha256",
        "run_record_manifest_sha256",
        "dialogues_reviewed",
        "approved_by",
    ],
)
def test_pilot_approval_rejects_missing_quality_decision_fields(
    quality_gate_fixture, missing_field
):
    paths = quality_gate_fixture
    decision = dict(paths["decision"])
    decision.pop(missing_field)
    paths["quality_decision_path"].write_text(
        json.dumps(decision), encoding="utf-8"
    )

    with pytest.raises(ValueError):
        _write_approval(paths)
    assert not paths["output_path"].exists()


def test_pilot_approval_rejects_validation_tamper_after_quality_review(
    quality_gate_fixture,
):
    paths = quality_gate_fixture
    validation = {**paths["validation"], "post_review_edit": True}
    paths["pilot_validation_path"].write_text(
        json.dumps(validation), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="pilot validation"):
        _write_approval(paths)
    assert not paths["output_path"].exists()


def test_pilot_approval_rejects_validation_without_manifest_binding(
    quality_gate_fixture,
):
    paths = quality_gate_fixture
    validation = dict(paths["validation"])
    validation.pop("run_record_manifest_sha256")
    paths["pilot_validation_path"].write_text(
        json.dumps(validation), encoding="utf-8"
    )
    _replace_decision(
        paths,
        pilot_validation_sha256=file_sha256(paths["pilot_validation_path"]),
    )

    with pytest.raises(ValueError, match="missing run_record_manifest_sha256"):
        _write_approval(paths)
    assert not paths["output_path"].exists()


@pytest.mark.parametrize("mutation", ["modify", "delete"])
def test_full_preflight_rejects_changed_locked_quality_decision(
    quality_gate_fixture, tmp_path, monkeypatch, mutation
):
    paths = quality_gate_fixture
    approval_path = _write_approval(paths)

    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()
    dev_config_path = dev_dir / "config-v3-dev.yaml"
    dev_config_path.write_text("dev config\n", encoding="utf-8")
    dev_metadata_path = dev_dir / "run_metadata.json"
    dev_metadata_path.write_text("{}\n", encoding="utf-8")
    dev_manifest_sha256 = "c" * 64
    dev_validation = {
        "schema_version": 1,
        "status": "ready_for_author_approval",
        "technical_checks_pass": True,
        "run_metadata_sha256": file_sha256(dev_metadata_path),
        **_bundle_fields(dev_manifest_sha256, 20),
    }
    dev_validation_path = dev_dir / "dev_validation.json"
    dev_validation_path.write_text(
        json.dumps(dev_validation), encoding="utf-8"
    )
    dev_config = {
        **{
            field: paths["pilot_config"][field]
            for field in (
                "seed",
                "profiles",
                "scenarios",
                "conditions",
                "generation",
                "output_contract",
            )
        },
        "stage": "development",
        "experiment_id": "v3-dev-r9",
        "expected_calls": 20,
    }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "locked",
                "full_config_sha256": file_sha256(
                    paths["full_config_path"]
                ),
                "dev_config_path": str(dev_config_path.resolve()),
                "dev_config_sha256": file_sha256(dev_config_path),
                "dev_validation_path": str(dev_validation_path.resolve()),
                "dev_validation_sha256": file_sha256(dev_validation_path),
            }
        ),
        encoding="utf-8",
    )

    full_config = {
        **paths["full_config"],
        "protocol_lock_path": str(protocol_path.resolve()),
        "pilot_approval_path": str(approval_path.resolve()),
        "pilot_validation_path": str(
            paths["pilot_validation_path"].resolve()
        ),
    }

    def fake_load_config(path):
        resolved = Path(path).resolve()
        if resolved == dev_config_path.resolve():
            return dev_config
        if resolved == paths["pilot_config_path"].resolve():
            return paths["pilot_config"]
        raise AssertionError(f"unexpected config path: {resolved}")

    def fake_validate_bundle(config, config_path):
        if config["stage"] == "development":
            return _validated_bundle(dev_validation)
        if config["stage"] == "pilot":
            return _validated_bundle(paths["validation"])
        raise AssertionError(f"unexpected stage: {config['stage']}")

    monkeypatch.setattr(run_v3, "load_v3_config", fake_load_config)
    monkeypatch.setattr(
        run_v3, "validate_v3_run_bundle", fake_validate_bundle
    )

    run_v3.enforce_v3_full_run_locks(
        full_config, paths["full_config_path"]
    )
    if mutation == "modify":
        paths["quality_decision_path"].write_bytes(
            paths["quality_decision_path"].read_bytes() + b" "
        )
    else:
        paths["quality_decision_path"].unlink()

    with pytest.raises(ValueError, match="quality decision changed"):
        run_v3.enforce_v3_full_run_locks(
            full_config, paths["full_config_path"]
        )


def test_pilot_cli_has_fail_closed_quality_decision_default(
    tmp_path, monkeypatch
):
    captured = {}

    def fake_write(**kwargs):
        captured.update(kwargs)
        return tmp_path / "pilot_approval.json"

    monkeypatch.setattr(
        lock_v3_protocol, "write_v3_pilot_approval", fake_write
    )
    monkeypatch.setattr(
        sys, "argv", ["lock_v3_protocol.py", "pilot", "--approved-by", "author"]
    )

    lock_v3_protocol.main()

    assert captured["quality_decision_path"] == (
        lock_v3_protocol.ROOT
        / "paper_output"
        / "v3_pilot_quality_decision.json"
    )
    assert captured["pilot_validation_path"] == (
        lock_v3_protocol.ROOT
        / "results"
        / "v3-pilot-r3"
        / "pilot_validation.json"
    )
