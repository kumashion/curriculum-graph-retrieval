import json
from pathlib import Path

import pytest

import experiments.run as run_module
from experiments.freeze import (
    requires_human_evidence,
    requires_strict_generation_provenance,
    validate_run_records,
)
from experiments.run import (
    build_run_provenance,
    enforce_clean_git,
    expected_prompt_hash,
    grid_items,
    load_config,
    reusable_run,
    run_fingerprint,
)
from generation.generate import sha256_json


def test_v2_config_expands_to_the_complete_1000_call_grid():
    config_path = Path(__file__).resolve().parents[1] / "experiments" / "config.yaml"
    config = load_config(config_path)
    items = grid_items(config)

    assert config["experiment_id"] == "english_personalization_v2"
    assert config["runs_dir"] == "runs/full-v2"
    assert config["results_raw"] == "results/full-v2/raw.csv"
    assert config["require_clean_git"] is True
    assert config["human_evaluation_required"] is True
    assert config["frontier_review_required"] is True
    assert config["frontier_review_dir"] == "results/frontier_review"
    assert config["generation"] == {
        "thinking": "enabled",
        "reasoning_effort": "high",
        "temperature": None,
        "top_p": None,
        "max_tokens": 8192,
        "timeout_seconds": 300,
        "max_attempts": 5,
    }
    assert len(items) == 4 * 5 * 5 * 10 == 1000
    assert len(set(items)) == len(items)
    assert items[0] == ("P1", "ordering at a cafe", "cefr_only", 0)
    assert items[-1] == ("P3", "renting an apartment", "wrong_profile", 9)


def test_full_and_pilot_configs_set_explicit_human_evaluation_gates():
    root = Path(__file__).resolve().parents[1]
    full = load_config(root / "experiments" / "config.yaml")
    pilot = load_config(root / "experiments" / "config-pilot.yaml")
    assert requires_human_evidence(full) is True
    assert requires_human_evidence(pilot) is False
    assert requires_strict_generation_provenance(full) is True
    assert requires_strict_generation_provenance(pilot) is True
    assert pilot["frontier_review_required"] is True


def test_expected_prompt_hash_is_condition_specific_and_stable_for_same_profile():
    profile = "P2"
    scenario = "checking into a hotel"
    conditions = (
        "cefr_only",
        "profile_prompt",
        "target_list",
        "full_kg",
        "wrong_profile",
    )
    hashes = {
        condition: expected_prompt_hash(profile, scenario, condition)
        for condition in conditions
    }

    assert all(len(value) == 64 for value in hashes.values())
    assert len(set(hashes.values())) == len(conditions)
    assert expected_prompt_hash(profile, scenario, "full_kg") == hashes["full_kg"]

    # The CEFR-only arm is intentionally identical for matched same-level
    # profiles, while a learner-conditioned arm must reflect their frontiers.
    assert expected_prompt_hash("P3", scenario, "cefr_only") == hashes["cefr_only"]
    assert expected_prompt_hash("P3", scenario, "full_kg") != hashes["full_kg"]


def _valid_reusable_payload() -> tuple[dict, str]:
    messages = [{"role": "user", "content": "prompt"}]
    prompt_hash = sha256_json(messages)
    provenance = build_run_provenance(
        experiment_id="experiment-v2",
        profile="P2",
        scenario="checking into a hotel",
        condition="full_kg",
        index=3,
        model_name="model-v1",
        endpoint="https://provider.example/v1",
        generation_config={"thinking": "enabled"},
        config_sha256="c" * 64,
        prompt_sha256=prompt_hash,
        git_revision_value="a" * 40,
        source_sha256={"generation/generate.py": "s" * 64},
    )
    fingerprint = run_fingerprint(provenance)
    payload = {
        "schema_version": 2,
        "experiment_id": "experiment-v2",
        "profile": "P2",
        "scenario": "checking into a hotel",
        "condition": "full_kg",
        "index": 3,
        "source_profile": "P2",
        "counterfactual_profile": "P3",
        "target_cefr": "B1",
        "generated_at": "2026-07-10T00:00:00+00:00",
        "git_revision": "a" * 40,
        "messages": messages,
        "prompt_sha256": prompt_hash,
        "run_provenance": provenance,
        "run_fingerprint": fingerprint,
        "dialogue": "A: Hello.\nB: Hi.",
        "metrics": {
            "in_level_rate_lower_bound": 0.8,
            "same_cefr_counterfactual_selectivity": 0.5,
            "intended_target_recall": 1.0,
        },
        "intended_lesson": {"targets": [{"id": "lex:intended.n"}]},
        "counterfactual_lesson": {"targets": [{"id": "lex:other.n"}]},
        "visible_lesson": {"targets": [{"id": "lex:intended.n"}]},
        "generation": {
            "model_name": "model-v1",
            "response_model": "model-v1-2026",
            "response_id": "response-1",
            "base_url": "https://provider.example/v1",
            "thinking": "enabled",
            "reasoning_effort": "high",
            "temperature": None,
            "top_p": None,
            "max_tokens": 8192,
            "timeout_seconds": 300,
            "max_attempts": 5,
            "attempt_count": 1,
            "system_fingerprint": "fp-1",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            "reasoning_present": True,
            "reasoning_length": 12,
            "reasoning_sha256": "r" * 64,
        },
    }
    return payload, fingerprint


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("experiment_id", "other-experiment"),
        ("model_name", "other-model"),
        ("finish_reason", "length"),
        ("dialogue", ""),
        ("schema_version", 1),
    ],
)
def test_reusable_run_rejects_incomplete_or_mismatched_records(
    tmp_path, field, bad_value
):
    payload, fingerprint = _valid_reusable_payload()
    if field == "model_name":
        payload["generation"][field] = bad_value
    elif field == "finish_reason":
        payload["generation"][field] = bad_value
    else:
        payload[field] = bad_value
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert not reusable_run(
        path,
        experiment_id="experiment-v2",
        profile="P2",
        scenario="checking into a hotel",
        condition="full_kg",
        index=3,
        run_fingerprint_value=fingerprint,
    )


def test_reusable_run_accepts_an_exact_v2_match(tmp_path):
    payload, fingerprint = _valid_reusable_payload()
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert reusable_run(
        path,
        experiment_id="experiment-v2",
        profile="P2",
        scenario="checking into a hotel",
        condition="full_kg",
        index=3,
        run_fingerprint_value=fingerprint,
    )


@pytest.mark.parametrize(
    ("changed", "value"),
    [
        ("model_name", "model-v2"),
        ("endpoint", "https://other.example/v1"),
        ("config_sha256", "d" * 64),
        ("prompt_sha256", "e" * 64),
        ("git_revision", "b" * 40),
        ("source_sha256", {"generation/generate.py": "t" * 64}),
    ],
)
def test_run_fingerprint_changes_with_every_provenance_class(changed, value):
    payload, fingerprint = _valid_reusable_payload()
    provenance = {**payload["run_provenance"], changed: value}

    assert run_fingerprint(provenance) != fingerprint


def test_run_fingerprint_changes_with_generation_policy():
    payload, fingerprint = _valid_reusable_payload()
    provenance = {
        **payload["run_provenance"],
        "generation": {
            **payload["run_provenance"]["generation"],
            "max_tokens": 4096,
        },
    }

    assert run_fingerprint(provenance) != fingerprint


def test_clean_git_gate_rejects_a_dirty_frozen_run(monkeypatch):
    monkeypatch.setattr(
        run_module,
        "git_worktree_changes",
        lambda: [" M generation/generate.py"],
    )

    with pytest.raises(RuntimeError, match="requires a clean Git worktree"):
        enforce_clean_git({"require_clean_git": True})

    enforce_clean_git({"require_clean_git": False})


def _tiny_config() -> dict:
    return {
        "experiment_id": "freeze-test-v2",
        "profiles": ["P1"],
        "scenarios": ["ordering at a cafe"],
        "conditions": ["full_kg"],
        "n_per_cell": 2,
    }


def _run_record(index: int) -> dict:
    return {
        "schema_version": 2,
        "experiment_id": "freeze-test-v2",
        "profile": "P1",
        "scenario": "ordering at a cafe",
        "condition": "full_kg",
        "index": index,
        "messages": [{"role": "user", "content": "prompt"}],
        "prompt_sha256": f"prompt-{index}",
        "dialogue": "A: Hello.\nB: Hi.",
        "metrics": {"intended_frontier_recall": 1.0},
    }


def _write_record(path, record: dict) -> None:
    path.write_text(json.dumps(record), encoding="utf-8")


def test_validate_run_records_accepts_a_complete_grid(tmp_path):
    _write_record(tmp_path / "run-0.json", _run_record(0))
    _write_record(tmp_path / "run-1.json", _run_record(1))

    records = validate_run_records(tmp_path, _tiny_config())

    assert [path.name for path in records] == ["run-0.json", "run-1.json"]


def test_validate_run_records_rejects_a_missing_grid_cell(tmp_path):
    _write_record(tmp_path / "run-0.json", _run_record(0))

    with pytest.raises(ValueError, match=r"count mismatch: expected 2, found 1"):
        validate_run_records(tmp_path, _tiny_config())


def test_validate_run_records_rejects_a_duplicate_grid_cell(tmp_path):
    duplicate = _run_record(0)
    _write_record(tmp_path / "run-a.json", duplicate)
    _write_record(tmp_path / "run-b.json", duplicate)

    with pytest.raises(ValueError, match="duplicate run record"):
        validate_run_records(tmp_path, _tiny_config())


def _fully_provenanced_record(index: int, finish_reason: str = "stop") -> dict:
    messages = [{"role": "user", "content": f"prompt {index}"}]
    prompt_hash = sha256_json(messages)
    provenance = build_run_provenance(
        experiment_id="freeze-test-v2",
        profile="P1",
        scenario="ordering at a cafe",
        condition="full_kg",
        index=index,
        model_name="model-v1",
        endpoint="https://provider.example/v1",
        generation_config={"thinking": "enabled"},
        config_sha256="c" * 64,
        prompt_sha256=prompt_hash,
        git_revision_value="a" * 40,
        source_sha256={"generation/generate.py": "s" * 64},
    )
    return {
        **_run_record(index),
        "messages": messages,
        "prompt_sha256": prompt_hash,
        "generated_at": "2026-07-10T00:00:00+00:00",
        "git_revision": "a" * 40,
        "run_provenance": provenance,
        "run_fingerprint": run_fingerprint(provenance),
        "generation": {
            "model_name": "model-v1",
            "response_model": "model-v1-2026",
            "response_id": f"response-{index}",
            "base_url": "https://provider.example/v1",
            "thinking": "enabled",
            "reasoning_effort": "high",
            "temperature": None,
            "top_p": None,
            "max_tokens": 8192,
            "timeout_seconds": 300,
            "max_attempts": 5,
            "attempt_count": 1,
            "system_fingerprint": "fp-1",
            "finish_reason": finish_reason,
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            "reasoning_present": True,
            "reasoning_length": 12,
            "reasoning_sha256": "r" * 64,
        },
    }


def test_pilot_strict_provenance_gate_requires_stop_finish_reason(tmp_path):
    _write_record(tmp_path / "run-0.json", _fully_provenanced_record(0))
    _write_record(tmp_path / "run-1.json", _fully_provenanced_record(1))
    assert len(
        validate_run_records(
            tmp_path,
            _tiny_config(),
            require_complete_provenance=True,
        )
    ) == 2

    _write_record(
        tmp_path / "run-1.json",
        _fully_provenanced_record(1, finish_reason="length"),
    )
    with pytest.raises(ValueError, match="finish_reason='length'"):
        validate_run_records(
            tmp_path,
            _tiny_config(),
            require_complete_provenance=True,
        )


def test_freeze_human_gate_uses_explicit_config_flag():
    assert requires_human_evidence({"human_evaluation_required": True}) is True
    assert requires_human_evidence({"human_evaluation_required": False}) is False
    with pytest.raises(ValueError, match="explicitly set human_evaluation_required"):
        requires_human_evidence({"n_per_cell": 10})
    assert requires_strict_generation_provenance(
        {"strict_generation_provenance": True}
    ) is True
    assert requires_strict_generation_provenance(
        {"strict_generation_provenance": False}
    ) is False
    with pytest.raises(ValueError, match="explicitly set strict_generation_provenance"):
        requires_strict_generation_provenance({"n_per_cell": 2})
