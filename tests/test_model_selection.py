import csv
import json
from pathlib import Path

import pytest
import yaml

import experiments.model_selection as selection_module
import experiments.run as run_module
from experiments.model_selection import (
    analyze_review,
    export_blinded_review,
    load_selection_config,
    run_mode_selection,
    select_mode,
    validate_selection_config,
)
from experiments.run import build_run_provenance, run_fingerprint
from generation.generate import (
    NonRetryableGeneratorError,
    output_path,
    sha256_json,
)


ROOT = Path(__file__).resolve().parents[1]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


COUNTERFACTUAL = {"P1": "P4", "P4": "P1", "P2": "P3", "P3": "P2"}


def _synthetic_messages(item: dict) -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": (
                f"{item['profile']}|{item['scenario']}|{item['condition']}|"
                f"{item['index']}"
            ),
        }
    ]


def _temp_config(tmp_path: Path) -> tuple[dict, Path, Path, Path]:
    config = load_selection_config(ROOT / "experiments" / "config-model-selection.yaml")
    runs_dir = tmp_path / "runs"
    results_dir = tmp_path / "results"
    config["runs_dir"] = str(runs_dir)
    config["results_dir"] = str(results_dir)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config, config_path, runs_dir, results_dir


def _write_strict_record(
    *,
    path: Path,
    config: dict,
    mode: str,
    item: dict,
    provenance: dict,
) -> None:
    profile = item["profile"]
    scenario = item["scenario"]
    condition = item["condition"]
    code = profile
    counter_code = COUNTERFACTUAL[profile]
    target_cefr = "A2" if profile in {"P1", "P4"} else "B1"
    intended = {
        "targets": [
            {
                "id": f"lex:{profile.lower()}_target.n",
                "kind": "lexical",
                "label": f"{profile} target",
                "gloss": "synthetic intended target",
            }
        ]
    }
    counterfactual = {
        "targets": [
            {
                "id": f"lex:{counter_code.lower()}_target.n",
                "kind": "lexical",
                "label": f"{counter_code} target",
                "gloss": "synthetic counterfactual target",
            }
        ]
    }
    if condition in {"target_list", "full_kg"}:
        visible = intended
    elif condition == "wrong_profile":
        visible = counterfactual
    else:
        visible = None
    messages = _synthetic_messages(item)
    assert sha256_json(messages) == provenance["prompt_sha256"]
    settings = config["modes"][mode]
    payload = {
        "schema_version": 2,
        "experiment_id": config["experiment_id"],
        "profile": code,
        "source_profile": counter_code if condition == "wrong_profile" else code,
        "counterfactual_profile": counter_code,
        "scenario": scenario,
        "condition": condition,
        "index": int(item["index"]),
        "target_cefr": target_cefr,
        "generated_at": "2026-07-10T00:00:00+00:00",
        "git_revision": provenance["git_revision"],
        "generation": {
            "model_name": provenance["model_name"],
            "response_model": provenance["model_name"],
            "response_id": f"response-{mode}-{profile}-{condition}",
            "base_url": provenance["endpoint"],
            "thinking": settings["thinking"],
            "reasoning_effort": settings["reasoning_effort"],
            "temperature": settings["temperature"],
            "top_p": settings["top_p"],
            "max_tokens": settings["max_tokens"],
            "timeout_seconds": settings["timeout_seconds"],
            "max_attempts": settings["max_attempts"],
            "attempt_count": 1,
            "system_fingerprint": "system-fingerprint",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            "reasoning_present": mode == "thinking",
            "reasoning_length": 12 if mode == "thinking" else 0,
            "reasoning_sha256": "r" * 64 if mode == "thinking" else None,
        },
        "messages": messages,
        "prompt_sha256": provenance["prompt_sha256"],
        "intended_lesson": intended,
        "counterfactual_lesson": counterfactual,
        "visible_lesson": visible,
        "dialogue": f"A: Synthetic dialogue for {profile}.\nB: Thanks.",
        "metrics": {
            "in_level_rate_lower_bound": 0.8,
            "same_cefr_counterfactual_selectivity": 0.5,
            "intended_target_recall": 1.0,
        },
        "run_provenance": provenance,
        "run_fingerprint": run_fingerprint(provenance),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    config, config_path, runs_dir, results_dir = _temp_config(tmp_path)
    config_hash = run_module.file_sha256(config_path)

    for mode, settings in config["modes"].items():
        mode_dir = runs_dir / mode
        mode_dir.mkdir(parents=True)
        for item in config["prompts"]:
            provenance = build_run_provenance(
                experiment_id=config["experiment_id"],
                profile=item["profile"],
                scenario=item["scenario"],
                condition=item["condition"],
                index=int(item["index"]),
                model_name="test-model",
                endpoint="https://provider.example/v1",
                generation_config=settings,
                config_sha256=config_hash,
                prompt_sha256=sha256_json(_synthetic_messages(item)),
                git_revision_value="a" * 40,
                source_sha256={"experiments/model_selection.py": "s" * 64},
            )
            path = output_path(
                mode_dir,
                item["profile"],
                item["scenario"],
                item["condition"],
                int(item["index"]),
            )
            _write_strict_record(
                path=path,
                config=config,
                mode=mode,
                item=item,
                provenance=provenance,
            )
    return config_path, results_dir


def test_frozen_selection_config_has_balanced_prompts_and_modes():
    config = load_selection_config(ROOT / "experiments" / "config-model-selection.yaml")

    assert len(config["prompts"]) == 10
    assert config["modes"]["thinking"]["max_tokens"] == 8192
    assert config["modes"]["thinking"]["temperature"] is None
    assert config["modes"]["nonthinking"]["temperature"] == 0.7
    assert config["require_clean_git"] is True
    assert {item["index"] for item in config["prompts"]} == {0}

    bad = {**config, "prompts": config["prompts"][:-1]}
    with pytest.raises(ValueError, match="exactly 10"):
        validate_selection_config(bad)

    bad_rule = {
        **config,
        "selection_rule": {**config["selection_rule"], "tie_breaker": "random"},
    }
    with pytest.raises(ValueError, match="tie_breaker"):
        validate_selection_config(bad_rule)


def test_run_mode_selection_generates_20_strict_records_and_resumes(
    tmp_path, monkeypatch
):
    config, config_path, runs_dir, results_dir = _temp_config(tmp_path)
    clean_checks = []
    generated = []
    monkeypatch.setattr(
        selection_module,
        "_require_clean_git",
        lambda checked: clean_checks.append(checked["require_clean_git"]),
    )
    monkeypatch.setattr(selection_module, "load_generator_env", lambda: None)
    monkeypatch.setattr(selection_module, "git_revision", lambda: "a" * 40)
    monkeypatch.setattr(
        run_module,
        "source_sha256s",
        lambda: {"generation/generate.py": "s" * 64},
    )
    monkeypatch.setattr(
        run_module,
        "expected_prompt_hash",
        lambda profile, scenario, condition: sha256_json(
            _synthetic_messages(
                {
                    "profile": profile,
                    "scenario": scenario,
                    "condition": condition,
                    "index": 0,
                }
            )
        ),
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "https://provider.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("GENERATOR_MODEL", "test-model")

    def fake_generate_one(**kwargs):
        mode = Path(kwargs["out_dir"]).name
        item = {
            "profile": kwargs["profile"],
            "scenario": kwargs["scenario"],
            "condition": kwargs["condition"],
            "index": kwargs["index"],
        }
        path = output_path(
            Path(kwargs["out_dir"]),
            item["profile"],
            item["scenario"],
            item["condition"],
            int(item["index"]),
        )
        _write_strict_record(
            path=path,
            config=config,
            mode=mode,
            item=item,
            provenance=kwargs["run_provenance"],
        )
        generated.append((mode, item, kwargs["generation_config"]))
        return path

    monkeypatch.setattr(selection_module, "generate_one", fake_generate_one)

    first = run_mode_selection(config_path)

    assert first["total_calls"] == first["completed_calls"] == 20
    assert first["reused_calls"] == first["error_count"] == 0
    assert len(generated) == 20
    assert {mode for mode, _, _ in generated} == {"thinking", "nonthinking"}
    assert all(item["index"] == 0 for _, item, _ in generated)
    assert all(
        settings == config["modes"][mode] for mode, _, settings in generated
    )

    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in runs_dir.glob("*/*.json")
    ]
    assert len(records) == 20
    assert len({record["run_fingerprint"] for record in records}) == 20
    assert {
        (record["generation"]["thinking"], record["generation"]["reasoning_effort"])
        for record in records
    } == {("enabled", "high"), ("disabled", None)}
    assert all(record["index"] == 0 for record in records)

    second = run_mode_selection(config_path)
    assert second["reused_calls"] == 20
    assert len(generated) == 20

    tampered_path = next(runs_dir.glob("thinking/*.json"))
    tampered = json.loads(tampered_path.read_text(encoding="utf-8"))
    tampered["generation"]["finish_reason"] = "length"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")

    repaired = run_mode_selection(config_path)
    assert repaired["reused_calls"] == 19
    assert len(generated) == 21
    assert clean_checks == [True, True, True]
    assert (results_dir / "run_summary.json").exists()


def test_mode_selection_cancels_batch_after_sanitized_auth_failure(
    tmp_path,
    monkeypatch,
):
    config, config_path, _, results_dir = _temp_config(tmp_path)
    monkeypatch.setattr(selection_module, "_require_clean_git", lambda _: None)
    monkeypatch.setattr(selection_module, "load_generator_env", lambda: None)
    monkeypatch.setattr(selection_module, "git_revision", lambda: "a" * 40)
    monkeypatch.setattr(
        run_module,
        "source_sha256s",
        lambda: {"generation/generate.py": "s" * 64},
    )
    monkeypatch.setattr(
        run_module,
        "expected_prompt_hash",
        lambda profile, scenario, condition: sha256_json(
            _synthetic_messages(
                {
                    "profile": profile,
                    "scenario": scenario,
                    "condition": condition,
                    "index": 0,
                }
            )
        ),
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "https://provider.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-fragment")
    monkeypatch.setenv("GENERATOR_MODEL", "test-model")

    started = []
    provider_message = "invalid API key sk-secret-fragment"

    class LeakyAuthError(NonRetryableGeneratorError):
        def __str__(self):
            return provider_message

    def fail_generate_one(**kwargs):
        coordinate = (
            Path(kwargs["out_dir"]).name,
            kwargs["profile"],
            kwargs["scenario"],
            kwargs["condition"],
            kwargs["index"],
        )
        started.append(coordinate)
        raise LeakyAuthError(root_error_type="AuthenticationError", status=401)

    monkeypatch.setattr(selection_module, "generate_one", fail_generate_one)

    with pytest.raises(RuntimeError, match="mode selection incomplete"):
        run_mode_selection(config_path)

    assert 1 <= len(started) <= config["max_workers"] < 20
    assert len(started) == len(set(started))
    summary_path = results_dir / "run_summary.json"
    summary_text = summary_path.read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    assert summary["completed_calls"] == 0
    assert summary["root_error_type"] == "AuthenticationError"
    assert summary["root_error_status"] == 401
    assert summary["error_count"] >= 1
    assert all("error" not in error for error in summary["errors"])
    assert provider_message not in summary_text
    assert "sk-secret-fragment" not in summary_text


def test_selection_rule_uses_margins_and_configured_tie_breaker():
    rule = {
        "ordinal_noninferiority_margin": -0.5,
        "correct_natural_rate_margin": -0.05,
        "tie_breaker": "nonthinking",
    }

    assert select_mode(-0.49, -0.04, rule) == "thinking"
    assert select_mode(-0.51, 0.20, rule) == "nonthinking"
    assert select_mode(-0.50, 0.20, rule) == "nonthinking"


def test_export_and_analyze_blinded_development_review(tmp_path):
    config_path, results_dir = _fixture(tmp_path)
    exported = export_blinded_review(config_path)

    assert exported["output_count"] == 20
    review_dir = Path(exported["review_dir"])
    output_rows = _read_csv(review_dir / "dev_outputs.csv")
    target_rows = _read_csv(review_dir / "dev_targets.csv")
    assert len(output_rows) == 20
    assert len(target_rows) > 0
    assert "mode" not in output_rows[0]
    assert "mode" not in target_rows[0]
    assert all(
        "thinking" not in row["dialogue"].lower() for row in output_rows + target_rows
    )

    output_key = {
        row["selection_id"]: row["mode"]
        for row in _read_csv(review_dir / "private_output_key.csv")
    }
    target_key = {
        row["target_selection_id"]: row["mode"]
        for row in _read_csv(review_dir / "private_target_key.csv")
    }
    for row in output_rows:
        row["reviewer_id"] = "dev-rater"
        score = "4" if output_key[row["selection_id"]] == "thinking" else "3"
        for field in (
            "naturalness_rating_1to5",
            "coherence_rating_1to5",
            "scenario_fit_rating_1to5",
            "level_appropriateness_rating_1to5",
        ):
            row[field] = score
        row["format_adherent"] = "1"
    for row in target_rows:
        row["reviewer_id"] = "dev-rater"
        value = "1" if target_key[row["target_selection_id"]] == "thinking" else "0"
        row["realized"] = value
        row["correct"] = value
        row["natural"] = value
    _write_csv(review_dir / "dev_outputs.csv", output_rows)
    _write_csv(review_dir / "dev_targets.csv", target_rows)

    summary = analyze_review(config_path)

    assert summary["selected_mode"] == "thinking"
    assert summary["paper_evidence"] is False
    assert summary["mode_metrics"]["thinking"]["mean_guardrail_score"] == 4
    assert (results_dir / "selection_summary.json").exists()


def test_analysis_rejects_modified_blinded_content(tmp_path):
    config_path, _ = _fixture(tmp_path)
    exported = export_blinded_review(config_path)
    review_dir = Path(exported["review_dir"])
    rows = _read_csv(review_dir / "dev_outputs.csv")
    rows[0]["dialogue"] = "modified"
    _write_csv(review_dir / "dev_outputs.csv", rows)

    with pytest.raises(ValueError, match="blinded content was modified"):
        analyze_review(config_path)


def test_export_rejects_a_record_with_tampered_provenance(tmp_path):
    config_path, _ = _fixture(tmp_path)
    config = load_selection_config(config_path)
    run_path = next(Path(config["runs_dir"]).glob("thinking/*.json"))
    payload = json.loads(run_path.read_text(encoding="utf-8"))
    payload["run_fingerprint"] = "0" * 64
    run_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="incomplete or invalid"):
        export_blinded_review(config_path)
