import csv
import json
from pathlib import Path

import pytest
import yaml

import experiments.run as run_module
from experiments.run import (
    build_run_provenance,
    enforce_locked_generator_environment,
    enforce_mode_selection_lock,
    enforce_pilot_approval_gate,
    file_sha256,
    load_config,
    normalize_generator_endpoint,
    run_fingerprint,
)
from experiments.validate_pilot import validate_pilot
from generation.generate import output_path, sha256_json


ROOT = Path(__file__).resolve().parents[1]
GENERATION = {
    "thinking": "enabled",
    "reasoning_effort": "high",
    "temperature": None,
    "top_p": None,
    "max_tokens": 8192,
    "timeout_seconds": 300,
    "max_attempts": 5,
}
PROFILES = ["P1", "P2", "P4", "P3"]
SCENARIOS = [
    "ordering at a cafe",
    "checking into a hotel",
    "asking for directions",
    "a job interview small-talk",
    "renting an apartment",
]
CONDITIONS = [
    "cefr_only",
    "profile_prompt",
    "target_list",
    "full_kg",
    "wrong_profile",
]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _mode_lock_fixture(tmp_path: Path) -> tuple[dict, Path]:
    selection_config_path = tmp_path / "config-model-selection.yaml"
    selection_config_path.write_text(
        yaml.safe_dump(
            {
                "experiment_id": "selection-v1",
                "modes": {
                    "thinking": GENERATION,
                    "nonthinking": {
                        **GENERATION,
                        "thinking": "disabled",
                        "reasoning_effort": None,
                        "temperature": 0.7,
                        "top_p": 1.0,
                    },
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    record_path = tmp_path / "MODEL_SELECTION.md"
    record_path.write_text(
        "# Frozen selection\n\nStatus: **LOCKED**\n\n- selected mode: **thinking**\n",
        encoding="utf-8",
    )
    lock_path = tmp_path / "mode_selection_lock.json"
    _write_json(
        lock_path,
        {
            "schema_version": 1,
            "status": "locked",
            "model_selection_record_status": "LOCKED",
            "experiment_id": "selection-v1",
            "generator_model": "test-model",
            "endpoint": "https://provider.example/v1",
            "mode_selection_config_sha256": file_sha256(selection_config_path),
            "model_selection_record_sha256": file_sha256(record_path),
            "selected_mode": "thinking",
            "selected_generation": GENERATION,
        },
    )
    config = {
        "generation": dict(GENERATION),
        "mode_selection_lock_required": True,
        "mode_selection_lock_path": str(lock_path),
        "mode_selection_config_path": str(selection_config_path),
        "mode_selection_record_path": str(record_path),
    }
    return config, lock_path


def test_frozen_pilot_and_full_configs_explicitly_enable_decision_gates():
    pilot = load_config(ROOT / "experiments" / "config-pilot.yaml")
    full = load_config(ROOT / "experiments" / "config.yaml")

    assert pilot["strict_generation_provenance"] is True
    assert full["strict_generation_provenance"] is True
    assert pilot["mode_selection_lock_required"] is True
    assert full["mode_selection_lock_required"] is True
    assert pilot["experiment_id"] == "english_personalization_v2_pilot_r2"
    assert pilot["runs_dir"] == "runs/pilot-v2-r2"
    assert pilot["results_raw"] == "results/pilot-v2-r2/raw.csv"
    assert pilot["pilot_validation_path"] == "results/pilot-v2-r2/pilot_validation.json"
    assert full["runs_dir"] == "runs/full-v2"
    assert full["results_raw"] == "results/full-v2/raw.csv"
    assert pilot["mode_selection_lock_path"] == "paper_output/model_selection_lock.json"
    assert full["mode_selection_lock_path"] == "paper_output/model_selection_lock.json"
    assert pilot["pilot_approval_required"] is False
    assert full["pilot_approval_required"] is True
    assert full["pilot_approval_path"] == "paper_output/pilot_approval.json"
    assert full["pilot_config_path"] == "experiments/config-pilot.yaml"
    assert full["pilot_validation_path"] == "results/pilot-v2-r2/pilot_validation.json"

    lock_path = ROOT / pilot["mode_selection_lock_path"]
    approval_path = ROOT / full["pilot_approval_path"]
    assert lock_path.exists()
    assert approval_path.exists()
    assert enforce_mode_selection_lock(pilot) == lock_path
    assert enforce_mode_selection_lock(full) == lock_path

    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    assert approval["schema_version"] == 1
    assert approval["status"] == "approved"
    assert approval["pilot_experiment_id"] == pilot["experiment_id"]
    assert approval["pilot_config_sha256"] == file_sha256(
        ROOT / full["pilot_config_path"]
    )
    assert approval["mode_selection_lock_sha256"] == file_sha256(lock_path)
    for field in (
        "pilot_config_sha256",
        "pilot_validation_sha256",
        "mode_selection_lock_sha256",
    ):
        digest = approval[field]
        assert len(digest) == 64
        assert digest == digest.lower()
        assert all(character in "0123456789abcdef" for character in digest)
    assert approval["approved_by"].strip()
    assert approval["approved_at_utc"].endswith("Z")


def test_mode_selection_lock_binds_inputs_and_selected_generation(tmp_path):
    config, lock_path = _mode_lock_fixture(tmp_path)
    assert enforce_mode_selection_lock(config) == lock_path

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    record_path = Path(config["mode_selection_record_path"])
    record_path.write_text(
        "# Frozen selection\n\nStatus: **LOCKED**\n\n- selected mode: **PENDING**\n",
        encoding="utf-8",
    )
    lock["model_selection_record_sha256"] = file_sha256(record_path)
    _write_json(lock_path, lock)
    with pytest.raises(ValueError, match="still contains PENDING"):
        enforce_mode_selection_lock(config)

    record_path.write_text(
        "# Frozen selection\n\nStatus: **LOCKED**\n\n- selected mode: **thinking**\n",
        encoding="utf-8",
    )
    lock["model_selection_record_sha256"] = file_sha256(record_path)
    lock["selected_generation"]["max_tokens"] = 4096
    _write_json(lock_path, lock)
    with pytest.raises(ValueError, match="evaluated selected mode"):
        enforce_mode_selection_lock(config)


def test_live_generator_identity_must_match_the_mode_lock(tmp_path):
    config, lock_path = _mode_lock_fixture(tmp_path)
    assert enforce_mode_selection_lock(config) == lock_path
    assert enforce_locked_generator_environment(
        lock_path,
        generator_model="test-model",
        endpoint="https://PROVIDER.example:443/v1/",
    ) == "https://provider.example/v1"

    with pytest.raises(RuntimeError, match="GENERATOR_MODEL"):
        enforce_locked_generator_environment(
            lock_path,
            generator_model="replacement-model",
            endpoint="https://provider.example/v1",
        )
    with pytest.raises(ValueError, match="must not contain userinfo"):
        normalize_generator_endpoint("https://user:secret@provider.example/v1")
    with pytest.raises(ValueError, match="must not contain a query"):
        normalize_generator_endpoint("https://provider.example/v1?route=other")


def _pilot_config(tmp_path: Path, mode_config: dict, *, full: bool = False) -> Path:
    config = {
        "experiment_id": "pilot-v2" if not full else "full-v2",
        "profiles": PROFILES,
        "scenarios": SCENARIOS,
        "conditions": CONDITIONS,
        "n_per_cell": 2 if not full else 10,
        "strict_generation_provenance": True,
        "generation": GENERATION,
        "runs_dir": str(tmp_path / "runs"),
        "results_raw": str(tmp_path / "results" / "raw.csv"),
        "pilot_validation_path": str(tmp_path / "results" / "pilot_validation.json"),
        **mode_config,
    }
    path = tmp_path / ("config-full.yaml" if full else "config-pilot.yaml")
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def test_full_approval_binds_pilot_validation_and_requires_matching_generation(
    tmp_path,
    monkeypatch,
):
    mode_config, mode_lock_path = _mode_lock_fixture(tmp_path)
    pilot_config_path = _pilot_config(tmp_path, mode_config)
    validation_path = tmp_path / "pilot_validation.json"
    shared_context = {
        "model_name": "test-model",
        "endpoint": "https://provider.example/v1",
        "generation": GENERATION,
        "config_sha256": file_sha256(pilot_config_path),
        "git_revision": "a" * 40,
        "source_sha256": {"generation/generate.py": "s" * 64},
    }
    monkeypatch.setattr(
        run_module,
        "source_sha256s",
        lambda: shared_context["source_sha256"],
    )
    _write_json(
        validation_path,
        {
            "schema_version": 1,
            "status": "passed",
            "experiment_id": "pilot-v2",
            "config_sha256": file_sha256(pilot_config_path),
            "mode_selection_lock_sha256": file_sha256(mode_lock_path),
            "expected_calls": 200,
            "completed_calls": 200,
            "error_count": 0,
            "shared_provenance_context_count": 1,
            "shared_provenance_context": shared_context,
            "shared_provenance_context_sha256": sha256_json(shared_context),
            "unique_run_fingerprint_count": 200,
            "run_metadata_sha256": "d" * 64,
            "raw_csv_sha256": "f" * 64,
            "raw_row_count": 200,
            "record_manifest_sha256": "e" * 64,
            "format_adherence": {
                "required_rate": 0.95,
                "adherent_count": 190,
                "rate": 0.95,
                "passed": True,
                "turn_count_min": 10,
                "turn_count_max": 14,
            },
        },
    )
    approval_path = tmp_path / "pilot_approval.json"
    _write_json(
        approval_path,
        {
            "schema_version": 1,
            "status": "approved",
            "pilot_experiment_id": "pilot-v2",
            "pilot_config_sha256": file_sha256(pilot_config_path),
            "pilot_validation_sha256": file_sha256(validation_path),
            "mode_selection_lock_sha256": file_sha256(mode_lock_path),
            "approved_by": "reviewer-01",
            "approved_at_utc": "2026-07-10T00:00:00Z",
        },
    )
    full = {
        "generation": dict(GENERATION),
        "pilot_approval_required": True,
        "pilot_approval_path": str(approval_path),
        "pilot_config_path": str(pilot_config_path),
        "pilot_validation_path": str(validation_path),
    }
    assert enforce_pilot_approval_gate(full, mode_lock_path) == approval_path

    monkeypatch.setattr(
        run_module,
        "source_sha256s",
        lambda: {"generation/generate.py": "t" * 64},
    )
    with pytest.raises(ValueError, match="shared provenance source_sha256 mismatch"):
        enforce_pilot_approval_gate(full, mode_lock_path)
    monkeypatch.setattr(
        run_module,
        "source_sha256s",
        lambda: shared_context["source_sha256"],
    )

    full["generation"] = {**GENERATION, "max_tokens": 4096}
    with pytest.raises(ValueError, match="pilot and full generation configs"):
        enforce_pilot_approval_gate(full, mode_lock_path)

    full["generation"] = dict(GENERATION)
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    approval["approved_at_utc"] = "2026-07-10T09:00:00+09:00"
    _write_json(approval_path, approval)
    with pytest.raises(ValueError, match="must be a UTC timestamp"):
        enforce_pilot_approval_gate(full, mode_lock_path)


def _dialogue(adherent: bool) -> str:
    turns = 10 if adherent else 9
    return "\n".join(
        f"{'A' if index % 2 == 0 else 'B'}: Synthetic turn {index}."
        for index in range(turns)
    )


def _write_pilot_record(
    path: Path,
    *,
    config: dict,
    config_hash: str,
    profile: str,
    scenario: str,
    condition: str,
    index: int,
    adherent: bool,
) -> None:
    messages = [{"role": "user", "content": f"{profile}|{scenario}|{condition}|{index}"}]
    provenance = build_run_provenance(
        experiment_id=config["experiment_id"],
        profile=profile,
        scenario=scenario,
        condition=condition,
        index=index,
        model_name="test-model",
        endpoint="https://provider.example/v1",
        generation_config=config["generation"],
        config_sha256=config_hash,
        prompt_sha256=sha256_json(messages),
        git_revision_value="a" * 40,
        source_sha256={"generation/generate.py": "s" * 64},
    )
    payload = {
        "schema_version": 2,
        "experiment_id": config["experiment_id"],
        "profile": profile,
        "source_profile": profile,
        "counterfactual_profile": "P4" if profile == "P1" else "P1",
        "scenario": scenario,
        "condition": condition,
        "index": index,
        "target_cefr": "A2" if profile in {"P1", "P4"} else "B1",
        "generated_at": "2026-07-10T00:00:00+00:00",
        "git_revision": provenance["git_revision"],
        "generation": {
            "model_name": "test-model",
            "response_model": "test-model-2026",
            "response_id": f"response-{profile}-{condition}-{index}",
            "base_url": "https://provider.example/v1",
            **config["generation"],
            "attempt_count": 1,
            "system_fingerprint": "system-fingerprint",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            "reasoning_present": True,
            "reasoning_length": 12,
            "reasoning_sha256": "r" * 64,
        },
        "messages": messages,
        "prompt_sha256": provenance["prompt_sha256"],
        "intended_lesson": {"targets": []},
        "counterfactual_lesson": {"targets": []},
        "visible_lesson": None,
        "dialogue": _dialogue(adherent),
        "metrics": {
            "in_level_rate_lower_bound": 0.8,
            "same_cefr_counterfactual_selectivity": 0.5,
            "intended_target_recall": 1.0,
        },
        "run_provenance": provenance,
        "run_fingerprint": run_fingerprint(provenance),
    }
    _write_json(path, payload)


def _pilot_fixture(tmp_path: Path, adherent_count: int) -> tuple[Path, Path, list[Path]]:
    mode_config, _ = _mode_lock_fixture(tmp_path)
    config_path = _pilot_config(tmp_path, mode_config)
    config = load_config(config_path)
    config_hash = file_sha256(config_path)
    paths = []
    raw_rows = []
    ordinal = 0
    for profile in config["profiles"]:
        for scenario in config["scenarios"]:
            for condition in config["conditions"]:
                for index in range(config["n_per_cell"]):
                    path = output_path(
                        Path(config["runs_dir"]), profile, scenario, condition, index
                    )
                    _write_pilot_record(
                        path,
                        config=config,
                        config_hash=config_hash,
                        profile=profile,
                        scenario=scenario,
                        condition=condition,
                        index=index,
                        adherent=ordinal < adherent_count,
                    )
                    paths.append(path)
                    raw_rows.append(
                        {
                            "experiment_id": config["experiment_id"],
                            "profile": profile,
                            "scenario": scenario,
                            "condition": condition,
                            "i": index,
                        }
                    )
                    ordinal += 1
    _write_csv(Path(config["results_raw"]), raw_rows)
    metadata_path = Path(config["results_raw"]).parent / "run_metadata.json"
    _write_json(
        metadata_path,
        {
            "experiment_id": config["experiment_id"],
            "generator_model": "test-model",
            "openai_base_url": "https://provider.example/v1",
            "git_revision": "a" * 40,
            "config_sha256": config_hash,
            "source_sha256": {"generation/generate.py": "s" * 64},
            "generation": config["generation"],
            "run_fingerprint_schema_version": 1,
            "total_grid_calls": 200,
            "completed_files": 200,
            "error_count": 0,
        },
    )
    return config_path, Path(config["pilot_validation_path"]), paths


def test_pilot_validator_accepts_exactly_95_percent_format_adherence(tmp_path):
    config_path, validation_path, _ = _pilot_fixture(tmp_path, 190)
    summary = validate_pilot(config_path)

    assert summary["status"] == "passed"
    assert summary["completed_calls"] == 200
    assert summary["shared_provenance_context_count"] == 1
    assert summary["shared_provenance_context"]["model_name"] == "test-model"
    assert summary["shared_provenance_context"]["endpoint"] == (
        "https://provider.example/v1"
    )
    assert summary["unique_run_fingerprint_count"] == 200
    assert summary["raw_row_count"] == 200
    assert summary["format_adherence"]["rate"] == 0.95
    assert json.loads(validation_path.read_text(encoding="utf-8")) == summary


def test_pilot_validator_writes_failed_result_below_format_threshold(tmp_path):
    config_path, validation_path, _ = _pilot_fixture(tmp_path, 189)
    with pytest.raises(RuntimeError, match="below 0.95"):
        validate_pilot(config_path)

    summary = json.loads(validation_path.read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert summary["format_adherence"]["adherent_count"] == 189


def test_pilot_validator_rejects_multiple_provenance_contexts(tmp_path):
    config_path, _, paths = _pilot_fixture(tmp_path, 200)
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    payload["run_provenance"]["source_sha256"] = {
        "generation/generate.py": "t" * 64
    }
    payload["run_fingerprint"] = run_fingerprint(payload["run_provenance"])
    _write_json(paths[0], payload)

    with pytest.raises(ValueError, match="exactly one provenance context"):
        validate_pilot(config_path)


def test_pilot_validator_rejects_invalid_and_duplicate_raw_rows(tmp_path):
    config_path, _, _ = _pilot_fixture(tmp_path, 200)
    config = load_config(config_path)
    raw_path = Path(config["results_raw"])
    with raw_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    invalid_rows = [dict(row) for row in rows]
    invalid_rows[-1]["profile"] = "PX"
    _write_csv(raw_path, invalid_rows)
    with pytest.raises(ValueError, match="unexpected coordinate"):
        validate_pilot(config_path)

    duplicate_rows = [dict(row) for row in rows]
    duplicate_rows[-1] = dict(duplicate_rows[0])
    _write_csv(raw_path, duplicate_rows)
    with pytest.raises(ValueError, match="duplicate coordinate"):
        validate_pilot(config_path)
