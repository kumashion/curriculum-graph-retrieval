import json
import hashlib
import csv
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest
import yaml

from eval.personalization import lesson_selection_audit
from experiments.analyze_annotations_v3 import (
    analyze_v3_annotations,
    validate_v3_annotation_inputs,
)
from experiments.analyze_v3 import analyze_v3, paired_cluster_bootstrap
from experiments.analyze_v3_frontier_comparison import (
    frontier_analysis_source_sha256s,
)
from experiments.export_annotations_v3 import (
    export_v3_annotations,
    select_v3_human_sample,
)
from experiments.freeze_v3 import (
    validate_v3_automatic_bundle_gate,
    validate_v3_run_protocol_content,
)
from experiments.lock_v3_protocol import (
    write_v3_pilot_approval,
    write_v3_protocol_lock,
)
from experiments.run import run_fingerprint
from experiments.run_v3 import (
    build_v3_run_provenance,
    enforce_v3_full_run_locks,
    enforce_v3_selector_review_gate,
    file_sha256,
    load_v3_config,
    raw_v3_row,
    reusable_v3_run,
    source_sha256s_v3,
    validate_v3_run_bundle,
    v3_format_gate,
    v3_grid_items,
    write_v3_metadata,
    RAW_FIELDS_V3,
)
from experiments.review_app_v3 import render_v3_review_app
from experiments.review_markdown_v3 import render_v3_review_markdown
from generation.generate import evaluate_dialogue, git_revision, sha256_json
from generation.generate_v3 import (
    build_v3_lessons,
    expected_v3_messages,
    generate_one_v3,
    output_path_v3,
)
from generation.prompts_v3 import (
    V3_OUTPUT_CONTRACT,
    graph_targets_messages,
    validate_v3_dialogue_content,
)
from learner.profiles_v3 import V3_PROFILE_PAIRS, V3_PROFILES, V3_SCENARIOS
from retrieval.frontier_v3 import retrieve_v3_frontier


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("name", "stage", "calls", "replicates"),
    [
        ("config-v3-dev.yaml", "development", 20, 1),
        ("config-v3-pilot.yaml", "pilot", 160, 1),
        ("config-v3.yaml", "full", 800, 5),
    ],
)
def test_v3_configs_are_isolated_and_expand_to_frozen_counts(
    name, stage, calls, replicates
):
    config = load_v3_config(ROOT / "experiments" / name)
    items = v3_grid_items(config)

    assert config["stage"] == stage
    assert config["n_per_cell"] == replicates
    assert len(items) == len(set(items)) == calls
    assert config["conditions"] == ["cefr_only", "graph_targets"]
    assert config["generation"] == {
        "thinking": "enabled",
        "reasoning_effort": "high",
        "temperature": None,
        "top_p": None,
        "max_tokens": 8192,
        "timeout_seconds": 300,
        "max_attempts": 5,
    }
    assert config["output_contract"] == V3_OUTPUT_CONTRACT
    assert config["seed"] == 20260710
    assert config["require_clean_git"] is True
    assert config["strict_generation_provenance"] is True
    assert config["mode_selection_lock_required"] is True
    assert config["human_evaluation_required"] is (stage == "full")
    assert "retrieval/frontier.py" in source_sha256s_v3()


def test_v3_revision_paths_and_output_contracts_are_explicit_and_identical():
    dev = load_v3_config(ROOT / "experiments" / "config-v3-dev.yaml")
    pilot = load_v3_config(ROOT / "experiments" / "config-v3-pilot.yaml")
    full = load_v3_config(ROOT / "experiments" / "config-v3.yaml")

    assert dev["experiment_id"] == "english_personalization_v3_dev_r11"
    assert dev["runs_dir"] == "runs/v3-dev-r11"
    assert dev["results_raw"] == "results/v3-dev-r11/raw.csv"
    assert pilot["experiment_id"] == "english_personalization_v3_pilot_r3"
    assert pilot["runs_dir"] == "runs/v3-pilot-r3"
    assert pilot["results_raw"] == "results/v3-pilot-r3/raw.csv"
    assert full["experiment_id"] == "english_personalization_v3"
    assert full["pilot_validation_path"] == (
        "results/v3-pilot-r3/pilot_validation.json"
    )
    assert dev["output_contract"] == pilot["output_contract"] == full[
        "output_contract"
    ] == V3_OUTPUT_CONTRACT


def test_v3_config_strictly_rejects_output_contract_drift(tmp_path):
    source = (ROOT / "experiments" / "config-v3-dev.yaml").read_text(
        encoding="utf-8"
    )
    changed = source.replace(
        "preserve_raw_model_text: true", "preserve_raw_model_text: false"
    )
    path = tmp_path / "changed.yaml"
    path.write_text(changed, encoding="utf-8")

    with pytest.raises(ValueError, match="output_contract"):
        load_v3_config(path)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("seed: 20260710", "seed: 7", "seed"),
        ("seed: 20260710", "seed: 20260710.0", "seed"),
        ("require_clean_git: true", "require_clean_git: false", "require_clean_git"),
        (
            "strict_generation_provenance: true",
            "strict_generation_provenance: false",
            "strict_generation_provenance",
        ),
        (
            "mode_selection_lock_required: true",
            "mode_selection_lock_required: false",
            "mode_selection_lock_required",
        ),
        (
            "human_evaluation_required: false",
            "human_evaluation_required: true",
            "human_evaluation_required",
        ),
    ],
)
def test_v3_config_rejects_seed_and_safety_switch_drift(
    tmp_path, old, new, message
):
    source = (ROOT / "experiments" / "config-v3-dev.yaml").read_text(
        encoding="utf-8"
    )
    path = tmp_path / "changed.yaml"
    path.write_text(source.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_v3_config(path)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("schema_version: 2", "schema_version: true"),
        ("nonempty_turn_count: 12", "nonempty_turn_count: 12.0"),
    ],
)
def test_v3_output_contract_rejects_bool_and_float_aliases(tmp_path, old, new):
    source = (ROOT / "experiments" / "config-v3-dev.yaml").read_text(
        encoding="utf-8"
    )
    path = tmp_path / "changed.yaml"
    path.write_text(source.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match="output_contract"):
        load_v3_config(path)


def test_v3_dialogue_review_app_escapes_script_boundaries():
    packet = {
        "experiment_id": "v3-xss-regression",
        "reviewer_id": "R1",
        "packet_sha256": "a" * 64,
        "rubric": {
            "version": "v3-dialogue-review-2",
            "guide_file": "DIALOGUE_REVIEW_RUBRIC.md",
            "guide_sha256": "b" * 64,
        },
        "items": [
            {
                "annotation_id": "V3A0001",
                "scenario": "test",
                "evaluation_cefr": "A2",
                "dialogue": "A: </script><script>window.bad=true</script>",
                "targets": [],
            }
        ],
    }
    rendered = render_v3_review_app(packet)

    assert "</script><script>window.bad=true</script>" not in rendered
    assert "\\u003c/script>\\u003cscript>window.bad=true\\u003c/script>" in rendered
    assert 'rel="icon" href="data:,"' in rendered
    assert "rubric_attestation" in rendered
    assert "No practice test or calibration meeting is required" in rendered


def test_v3_graph_target_prompt_contains_three_human_labels_but_no_graph_ids_or_context():
    lesson = retrieve_v3_frontier(
        "V3_A2_OA", "ordering at a cafe", selector="graph"
    )
    messages = graph_targets_messages("ordering at a cafe", "A2", lesson)
    prompt = messages[1]["content"]
    normalized_prompt = " ".join(prompt.split())

    assert sum(node["label"] in prompt for node in lesson["targets"]) == 3
    assert all(node["id"] not in prompt for node in lesson["targets"])
    assert "CURRICULUM GRAPH CONTEXT" not in prompt
    assert "Support:" not in prompt
    assert "Relations:" not in prompt
    assert "TARGETS FOR ONE NATURAL USE: Vocabulary:" in prompt
    assert "Grammar:" in prompt
    assert "CEFR A1 noun item" not in prompt
    assert "keep each speaker's role stable" in normalized_prompt.lower()
    assert "do not add a sentence only to demonstrate a target" in normalized_prompt.lower()
    assert "target coverage is binary, not a drill" in normalized_prompt
    assert "Use each vocabulary target in one natural place" in normalized_prompt
    assert "one clear instance of the grammar target" in normalized_prompt
    assert "exactly one speaker turn" in normalized_prompt
    assert "do not deliberately demonstrate it again" in normalized_prompt
    assert "unsupported assumption" in normalized_prompt
    assert "solely to make a target possible" in normalized_prompt
    assert "complete, idiomatic reply" in normalized_prompt
    assert "must not echo or extend the grammar example" in normalized_prompt
    assert "prefer an equally natural alternative form" in normalized_prompt
    assert "silently check these one-use rules" in normalized_prompt
    assert "straight ASCII apostrophe" in messages[0]["content"]


def test_v3_prompt_arms_share_every_instruction_except_target_block():
    profile = "V3_A2_OA"
    scenario = "ordering at a cafe"
    control, *_ = expected_v3_messages(profile, scenario, "cefr_only")
    targets, *_ = expected_v3_messages(profile, scenario, "graph_targets")

    assert control[0] == targets[0]
    assert "TARGETS FOR ONE NATURAL USE: none" in control[1]["content"]
    control_suffix = control[1]["content"].split("\nWhen targets", 1)[1]
    target_suffix = targets[1]["content"].split("\nWhen targets", 1)[1]
    control_prefix = control[1]["content"].split("TARGETS FOR ONE NATURAL USE:", 1)[0]
    target_prefix = targets[1]["content"].split("TARGETS FOR ONE NATURAL USE:", 1)[0]
    assert control_prefix == target_prefix
    assert control_suffix == target_suffix
    for messages in (control, targets):
        combined = "\n".join(message["content"] for message in messages)
        assert "exactly 12 non-empty lines" in combined
        assert "keep each speaker's role consistent" in combined
        assert "straight ASCII apostrophe" in combined
        assert "staying at or below A2" in combined


def test_v3_passive_target_has_a_specific_one_use_hint_without_graph_id():
    messages, *_ = expected_v3_messages(
        "V3_B1_OA", "renting an apartment", "graph_targets"
    )
    prompt = " ".join(messages[1]["content"].split())

    assert "write only one passive clause" in prompt
    assert "later information with active clauses" in prompt
    assert "gram:passive" not in prompt

    relative_messages, *_ = expected_v3_messages(
        "V3_B1_OB", "renting an apartment", "graph_targets"
    )
    assert "write only one passive clause" not in relative_messages[1]["content"]


def test_v3_role_guidance_prevents_observed_medical_and_third_party_drift():
    medical, *_ = expected_v3_messages(
        "V3_B1_SA", "attending a medical appointment", "cefr_only"
    )
    delay, *_ = expected_v3_messages(
        "V3_B1_SB", "handling a public-transport delay", "graph_targets"
    )
    cafe, *_ = expected_v3_messages(
        "V3_A2_OA", "ordering at a cafe", "cefr_only"
    )

    assert "A receptionist must not diagnose" in medical[1]["content"]
    assert "turn into the clinician" in medical[1]["content"]
    assert "may voice or impersonate an off-stage staff member" in delay[1]["content"]
    assert "Choose exactly two participants" in cafe[1]["content"]


def test_v3_raw_content_contract_preserves_apostrophes_but_rejects_bad_structure():
    valid = "\n".join(
        f"{'A' if index % 2 == 0 else 'B'}: I'm turn {index + 1}."
        for index in range(12)
    )
    assert validate_v3_dialogue_content(valid)
    assert validate_v3_dialogue_content(valid.replace("I'm", "I\u2019m"))
    assert not validate_v3_dialogue_content("\n".join(valid.splitlines()[:11]))
    assert not validate_v3_dialogue_content(valid.replace("B: I'm turn 2.", "A: I'm turn 2."))
    assert not validate_v3_dialogue_content(valid.replace("B: I'm turn 2.", "B:"))
    assert not validate_v3_dialogue_content(valid.replace("A: I'm turn 1.", " A: I'm turn 1."))


def test_v3_pair_has_same_cefr_but_distinct_graph_target_prompt():
    left, right = V3_PROFILE_PAIRS[0]
    scenario = V3_SCENARIOS[0]
    left_base, *_ = expected_v3_messages(left, scenario, "cefr_only")
    right_base, *_ = expected_v3_messages(right, scenario, "cefr_only")
    left_graph, left_lesson, _, _, _, level = expected_v3_messages(
        left, scenario, "graph_targets"
    )
    right_graph, right_lesson, _, _, _, right_level = expected_v3_messages(
        right, scenario, "graph_targets"
    )

    assert level == right_level
    assert left_base == right_base
    assert left_graph != right_graph
    assert {node["id"] for node in left_lesson["targets"]}.isdisjoint(
        node["id"] for node in right_lesson["targets"]
    )


def test_v3_freeze_recomputes_prompt_and_retrieval_contract():
    profile = "V3_A2_OA"
    scenario = "ordering at a cafe"
    condition = "graph_targets"
    (
        messages,
        intended,
        counterfactual,
        visible,
        counterpart,
        target_cefr,
    ) = expected_v3_messages(profile, scenario, condition)
    payload = {
        "source_profile": profile,
        "counterfactual_profile": counterpart,
        "target_cefr": target_cefr,
        "messages": messages,
        "intended_lesson": intended,
        "counterfactual_lesson": counterfactual,
        "visible_lesson": visible,
        "output_contract": V3_OUTPUT_CONTRACT,
    }
    coordinate = (profile, scenario, condition, 0)

    assert validate_v3_run_protocol_content(payload, coordinate) == sha256_json(
        messages
    )
    payload["messages"] = [*messages, {"role": "user", "content": "tampered"}]
    with pytest.raises(ValueError, match="prompt/retrieval contract"):
        validate_v3_run_protocol_content(payload, coordinate)


def _reusable_payload() -> tuple[dict, str]:
    messages = [{"role": "user", "content": "prompt"}]
    prompt_hash = sha256_json(messages)
    provenance = build_v3_run_provenance(
        experiment_id="v3-test",
        profile="V3_A2_OA",
        scenario="ordering at a cafe",
        condition="graph_targets",
        index=1,
        model_name="deepseek-v4-pro",
        endpoint="https://example.invalid/v1",
        generation_config={"thinking": "enabled"},
        output_contract=V3_OUTPUT_CONTRACT,
        config_sha256="c" * 64,
        prompt_sha256=prompt_hash,
        git_revision_value="a" * 40,
        source_sha256={"generation/generate_v3.py": "s" * 64},
    )
    fingerprint = run_fingerprint(provenance)
    payload = {
        "schema_version": 4,
        "experiment_id": "v3-test",
        "profile": "V3_A2_OA",
        "scenario": "ordering at a cafe",
        "condition": "graph_targets",
        "index": 1,
        "messages": messages,
        "prompt_sha256": prompt_hash,
        "run_provenance": provenance,
        "run_fingerprint": fingerprint,
        "dialogue": "\n".join(
            f"{'A' if index % 2 == 0 else 'B'}: Turn {index + 1}."
            for index in range(12)
        ),
        "output_contract": V3_OUTPUT_CONTRACT,
        "metrics": {
            "in_level_rate_lower_bound": 1.0,
            "same_cefr_counterfactual_selectivity": 1.0,
            "intended_target_recall": 1.0,
        },
        "generation": {
            "model_name": "deepseek-v4-pro",
            "response_model": "deepseek-v4-pro",
            "response_id": "response-1",
            "base_url": "https://example.invalid/v1",
            "thinking": "enabled",
            "reasoning_effort": "high",
            "temperature": None,
            "top_p": None,
            "max_tokens": 8192,
            "timeout_seconds": 300,
            "max_attempts": 5,
            "attempt_count": 1,
            "content_validation_failures": 0,
            "retry_counts": {
                "content_contract": 0,
                "finish_reason_length": 0,
                "finish_reason_other": 0,
                "empty_content": 0,
                "provider_or_timeout": 0,
            },
            "final_request_elapsed_seconds": 1.0,
            "total_call_elapsed_seconds": 1.5,
            "system_fingerprint": "fp",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "reasoning_present": True,
            "reasoning_length": 8,
            "reasoning_sha256": "r" * 64,
        },
    }
    return payload, fingerprint


def test_v3_resume_requires_exact_fingerprint_and_stop(tmp_path):
    payload, fingerprint = _reusable_payload()
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    coordinate = (
        "V3_A2_OA",
        "ordering at a cafe",
        "graph_targets",
        1,
    )

    assert reusable_v3_run(
        path,
        coordinate=coordinate,
        experiment_id="v3-test",
        fingerprint=fingerprint,
    )
    assert payload["run_provenance"]["schema_version"] == 4
    payload["generation"]["finish_reason"] = "length"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not reusable_v3_run(
        path,
        coordinate=coordinate,
        experiment_id="v3-test",
        fingerprint=fingerprint,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("content_validation_failures", 1),
        ("final_request_elapsed_seconds", -1.0),
        ("total_call_elapsed_seconds", 0.5),
    ],
)
def test_v3_resume_rejects_invalid_content_validation_metadata(
    tmp_path, field, value
):
    payload, fingerprint = _reusable_payload()
    payload["generation"][field] = value
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert not reusable_v3_run(
        path,
        coordinate=(
            "V3_A2_OA",
            "ordering at a cafe",
            "graph_targets",
            1,
        ),
        experiment_id="v3-test",
        fingerprint=fingerprint,
    )


def test_v3_resume_preserves_smart_apostrophe_in_raw_dialogue(tmp_path):
    payload, fingerprint = _reusable_payload()
    payload["generation"]["finish_reason"] = "stop"
    payload["dialogue"] = payload["dialogue"].replace("Turn 1", "Learner\u2019s turn 1")
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert reusable_v3_run(
        path,
        coordinate=(
            "V3_A2_OA",
            "ordering at a cafe",
            "graph_targets",
            1,
        ),
        experiment_id="v3-test",
        fingerprint=fingerprint,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [("schema_version", True), ("nonempty_turn_count", 12.0)],
)
def test_v3_resume_rejects_type_alias_drift_in_stored_output_contract(
    tmp_path, field, value
):
    original, _ = _reusable_payload()
    payload = json.loads(json.dumps(original))
    payload["output_contract"][field] = value
    payload["run_provenance"]["output_contract"][field] = value
    fingerprint = run_fingerprint(payload["run_provenance"])
    payload["run_fingerprint"] = fingerprint
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert not reusable_v3_run(
        path,
        coordinate=(
            "V3_A2_OA",
            "ordering at a cafe",
            "graph_targets",
            1,
        ),
        experiment_id="v3-test",
        fingerprint=fingerprint,
    )


def test_generate_one_v3_writes_strict_graph_target_record_without_api(
    tmp_path, monkeypatch
):
    profile = "V3_A2_OA"
    scenario = "ordering at a cafe"
    condition = "graph_targets"
    messages, *_ = expected_v3_messages(profile, scenario, condition)
    generation_config = {
        "thinking": "enabled",
        "reasoning_effort": "high",
        "temperature": None,
        "top_p": None,
        "max_tokens": 8192,
        "timeout_seconds": 300,
        "max_attempts": 5,
    }
    revision = "a" * 40
    provenance = build_v3_run_provenance(
        experiment_id="v3-synthetic-generation",
        profile=profile,
        scenario=scenario,
        condition=condition,
        index=0,
        model_name="deepseek-v4-pro",
        endpoint="https://example.invalid/v1",
        generation_config=generation_config,
        output_contract=V3_OUTPUT_CONTRACT,
        config_sha256="c" * 64,
        prompt_sha256=sha256_json(messages),
        git_revision_value=revision,
        source_sha256={"generation/generate_v3.py": "s" * 64},
    )
    dialogue = "\n".join(
        f"{'A' if index % 2 == 0 else 'B'}: Turn {index + 1}."
        for index in range(12)
    )
    metadata = {
        "model_name": "deepseek-v4-pro",
        "response_model": "deepseek-v4-pro",
        "response_id": "synthetic-response",
        "base_url": "https://example.invalid/v1",
        "thinking": "enabled",
        "reasoning_effort": "high",
        "temperature": None,
        "top_p": None,
        "max_tokens": 8192,
        "timeout_seconds": 300,
        "max_attempts": 5,
        "attempt_count": 1,
        "content_validation_failures": 0,
        "retry_counts": {
            "content_contract": 0,
            "finish_reason_length": 0,
            "finish_reason_other": 0,
            "empty_content": 0,
            "provider_or_timeout": 0,
        },
        "final_request_elapsed_seconds": 1.0,
        "total_call_elapsed_seconds": 1.5,
        "system_fingerprint": "fp",
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "reasoning_present": True,
        "reasoning_length": 4,
        "reasoning_sha256": "r" * 64,
    }
    monkeypatch.setattr("generation.generate_v3.git_revision", lambda: revision)
    def fake_call_generator(*args, **kwargs):
        assert kwargs["content_validator"](dialogue)
        assert kwargs["content_validator"](
            dialogue.replace("Turn 1", "Learner\u2019s turn 1")
        )
        return dialogue, metadata

    monkeypatch.setattr("generation.generate_v3.call_generator", fake_call_generator)

    path = generate_one_v3(
        profile=profile,
        scenario=scenario,
        condition=condition,
        index=0,
        out_dir=tmp_path,
        experiment_id="v3-synthetic-generation",
        generation_config=generation_config,
        output_contract=V3_OUTPUT_CONTRACT,
        run_provenance=provenance,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 4
    assert payload["run_fingerprint"] == run_fingerprint(provenance)
    assert payload["generation"]["finish_reason"] == "stop"
    assert payload["output_contract"] == V3_OUTPUT_CONTRACT
    assert payload["visible_lesson"] == payload["intended_lesson"]
    assert payload["visible_lesson"]["support"] == []
    assert payload["visible_lesson"]["relations"] == []
    prompt = payload["messages"][1]["content"]
    assert all(
        node["id"] not in prompt for node in payload["intended_lesson"]["targets"]
    )


def test_v3_selector_gate_checks_public_review_and_automatic_audit(
    tmp_path, monkeypatch
):
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    summary_path = review_dir / "summary.json"
    summary = {
        "seed": 20260710,
        "analysis_complete": True,
        "unresolved_adjudication_count": 0,
        "appropriateness_noninferiority_pass": True,
        "scenario_fit_noninferiority_pass": True,
        "graph_missing_prerequisite_count": 0,
        "agreement_gate_passed": True,
        "freeze_ready": True,
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    summary_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    (review_dir / "final_manifest.json").write_text(
        json.dumps({"summary_sha256": summary_hash, "seed": 20260710}), encoding="utf-8"
    )
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "experiment_id": "english_personalization_v3",
                "aggregate": {
                    "row_count": 80,
                    "graph_prerequisite_violation_count": 0,
                    "ordinary": {"flat": {"prerequisite_violation_count": 0}},
                    "prerequisite_gap": {
                        "flat": {"prerequisite_violation_count": 40}
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    summary["selector_audit_sha256"] = sha256_json(audit)
    summary["analysis_source_sha256"] = frontier_analysis_source_sha256s()
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    summary_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    (review_dir / "final_manifest.json").write_text(
        json.dumps({"summary_sha256": summary_hash, "seed": 20260710}), encoding="utf-8"
    )
    config = {
        "stage": "full",
        "experiment_id": "english_personalization_v3",
        "selector_review_summary_path": str(summary_path),
        "selector_audit_path": str(audit_path),
    }
    monkeypatch.setattr(
        "experiments.analyze_v3_frontier_comparison.verify_v3_frontier_final_manifest",
        lambda path: {"freeze_ready": True},
    )

    assert enforce_v3_selector_review_gate(config) == summary_path

    audit["aggregate"]["prerequisite_gap"]["flat"][
        "prerequisite_violation_count"
    ] = 39
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="not bound"):
        enforce_v3_selector_review_gate(config)


def _temporary_v3_config(
    root: Path,
    source_name: str,
    label: str,
    **overrides,
) -> tuple[Path, dict]:
    payload = yaml.safe_load(
        (ROOT / "experiments" / source_name).read_text(encoding="utf-8")
    )
    payload["runs_dir"] = str((root / f"runs-{label}").resolve())
    payload["results_raw"] = str(
        (root / f"results-{label}" / "raw.csv").resolve()
    )
    payload.update(overrides)
    path = root / f"config-{label}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path, load_v3_config(path)


def _zero_retry_counts() -> dict[str, int]:
    return {
        "content_contract": 0,
        "finish_reason_length": 0,
        "finish_reason_other": 0,
        "empty_content": 0,
        "provider_or_timeout": 0,
    }


def _write_verified_stage_bundle(
    config_path: Path,
    config: dict,
    monkeypatch,
    *,
    retry_overrides: dict[tuple[str, str, str, int], dict[str, int]] | None = None,
) -> dict:
    retry_overrides = retry_overrides or {}
    runs_dir = Path(config["runs_dir"])
    raw_path = Path(config["results_raw"])
    runs_dir.mkdir(parents=True)
    raw_path.parent.mkdir(parents=True)
    revision = git_revision()
    assert revision
    model = "deepseek-v4-pro"
    endpoint = "https://provider.example/v1"
    source_hashes = source_sha256s_v3()
    paths = []
    for serial, coordinate in enumerate(v3_grid_items(config), start=1):
        profile, scenario, condition, index = coordinate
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
        provenance = build_v3_run_provenance(
            experiment_id=config["experiment_id"],
            profile=profile,
            scenario=scenario,
            condition=condition,
            index=index,
            model_name=model,
            endpoint=endpoint,
            generation_config=config["generation"],
            output_contract=config["output_contract"],
            config_sha256=file_sha256(config_path),
            prompt_sha256=prompt_hash,
            git_revision_value=revision,
            source_sha256=source_hashes,
        )
        dialogue = "\n".join(
            f"{'A' if turn % 2 == 0 else 'B'}: Sample {serial} turn {turn + 1}."
            for turn in range(12)
        )
        retry_counts = _zero_retry_counts()
        retry_counts.update(retry_overrides.get(coordinate, {}))
        attempt_count = 1 + sum(retry_counts.values())
        assert attempt_count <= config["generation"]["max_attempts"]
        generation = {
            "model_name": model,
            "response_model": model,
            "response_id": f"response-{serial:04d}",
            "base_url": endpoint,
            **config["generation"],
            "attempt_count": attempt_count,
            "content_validation_failures": retry_counts["content_contract"],
            "retry_counts": retry_counts,
            "final_request_elapsed_seconds": 1.0,
            "total_call_elapsed_seconds": float(attempt_count + 1),
            "system_fingerprint": "system-fingerprint-v3",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            "reasoning_present": False,
            "reasoning_length": 0,
            "reasoning_sha256": None,
        }
        payload = {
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
            "generated_at": "2026-07-12T00:00:00+00:00",
            "git_revision": revision,
            "generation": generation,
            "output_contract": config["output_contract"],
            "messages": messages,
            "prompt_sha256": prompt_hash,
            "intended_lesson": intended,
            "counterfactual_lesson": counterfactual,
            "visible_lesson": visible,
            "intended_selection_audit": lesson_selection_audit(
                intended, V3_PROFILES[profile]["beliefs"], target_cefr
            ),
            "counterfactual_selection_audit": lesson_selection_audit(
                counterfactual,
                V3_PROFILES[counterpart]["beliefs"],
                target_cefr,
            ),
            "eval_lesson_target_ids": [node["id"] for node in intended["targets"]],
            "dialogue": dialogue,
            "metrics": evaluate_dialogue(
                dialogue,
                target_cefr,
                intended,
                counterfactual_lesson=counterfactual,
                visible_lesson=visible,
            ),
            "run_provenance": provenance,
            "run_fingerprint": run_fingerprint(provenance),
        }
        path = output_path_v3(runs_dir, *coordinate)
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths.append(path)
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS_V3)
        writer.writeheader()
        writer.writerows(raw_v3_row(path) for path in paths)
    monkeypatch.setenv("GENERATOR_MODEL", model)
    monkeypatch.setenv("OPENAI_BASE_URL", endpoint)
    metadata_path = write_v3_metadata(
        config=config,
        config_path=config_path,
        paths=paths,
        skipped=0,
        errors=0,
        context={
            "git_revision": revision,
            "config_sha256": file_sha256(config_path),
            "source_sha256": source_hashes,
            "generation": config["generation"],
            "output_contract": config["output_contract"],
        },
    )
    return {
        "runs_dir": runs_dir,
        "raw_path": raw_path,
        "metadata_path": metadata_path,
        "paths": paths,
    }


def test_v3_bundle_validation_and_decision_locks_bind_actual_records(
    tmp_path, monkeypatch
):
    dev_path, dev = _temporary_v3_config(
        tmp_path, "config-v3-dev.yaml", "dev"
    )
    dev_bundle = _write_verified_stage_bundle(dev_path, dev, monkeypatch)
    bundle = validate_v3_run_bundle(dev, dev_path)
    assert bundle["record_count"] == 20
    assert bundle["accepted_exact_12_turn_rate"] == 1.0
    assert bundle["format_gate_pass"] is True

    original_metadata_bytes = dev_bundle["metadata_path"].read_bytes()
    legacy_metadata = json.loads(original_metadata_bytes)
    legacy_metadata["schema_version"] = 3
    dev_bundle["metadata_path"].write_text(
        json.dumps(legacy_metadata), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="schema_version 4"):
        validate_v3_run_bundle(dev, dev_path)
    dev_bundle["metadata_path"].write_bytes(original_metadata_bytes)
    alias_metadata = json.loads(original_metadata_bytes)
    alias_metadata["output_contract"]["schema_version"] = True
    dev_bundle["metadata_path"].write_text(
        json.dumps(alias_metadata), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="output_contract"):
        validate_v3_run_bundle(dev, dev_path)
    dev_bundle["metadata_path"].write_bytes(original_metadata_bytes)

    analyze_v3(dev_path)
    dev_validation = Path(dev["results_raw"]).parent / "dev_validation.json"

    full_path, full = _temporary_v3_config(
        tmp_path,
        "config-v3.yaml",
        "full",
        protocol_lock_path=str((tmp_path / "protocol.json").resolve()),
        pilot_approval_path=str((tmp_path / "pilot-approval.json").resolve()),
    )
    protocol_path = write_v3_protocol_lock(
        full_config_path=full_path,
        dev_config_path=dev_path,
        dev_validation_path=dev_validation,
        output_path=Path(full["protocol_lock_path"]),
        approved_by="author",
    )
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    assert protocol["status"] == "locked"
    assert protocol["protocol"]["output_contract"] == V3_OUTPUT_CONTRACT
    assert protocol["development_check"]["accepted_exact_12_turn_rate"] == 1.0

    # A lock cannot be minted from metadata/validation alone.
    first_path = dev_bundle["paths"][0]
    first_bytes = first_path.read_bytes()
    first_path.unlink()
    with pytest.raises((FileNotFoundError, ValueError), match="run|bundle|grid"):
        write_v3_protocol_lock(
            full_config_path=full_path,
            dev_config_path=dev_path,
            dev_validation_path=dev_validation,
            output_path=tmp_path / "missing-record-lock.json",
            approved_by="author",
        )
    first_path.write_bytes(first_bytes)

    # raw.csv and manifest-bound record tampering are independently rejected.
    raw_bytes = dev_bundle["raw_path"].read_bytes()
    dev_bundle["raw_path"].write_bytes(raw_bytes.replace(b"1.0", b"0.0", 1))
    with pytest.raises(ValueError, match="raw.csv"):
        validate_v3_run_bundle(dev, dev_path)
    dev_bundle["raw_path"].write_bytes(raw_bytes)
    first_path.write_bytes(first_bytes + b" ")
    with pytest.raises(ValueError, match="manifest"):
        validate_v3_run_bundle(dev, dev_path)
    first_path.write_bytes(first_bytes)

    # Even a self-rehashed metric edit is rejected by dialogue re-evaluation.
    payload = json.loads(first_bytes)
    payload["metrics"]["in_level_rate_lower_bound"] = -1.0
    first_path.write_text(json.dumps(payload), encoding="utf-8")
    with dev_bundle["raw_path"].open(newline="", encoding="utf-8") as handle:
        tampered_raw_rows = list(csv.DictReader(handle))
    tampered_raw_rows[0]["in_level_rate_lower_bound"] = "-1.0"
    with dev_bundle["raw_path"].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS_V3)
        writer.writeheader()
        writer.writerows(tampered_raw_rows)
    metadata = json.loads(dev_bundle["metadata_path"].read_text(encoding="utf-8"))
    metadata["run_record_manifest"][first_path.name] = file_sha256(first_path)
    metadata["run_record_manifest_sha256"] = sha256_json(
        metadata["run_record_manifest"]
    )
    metadata_bytes = dev_bundle["metadata_path"].read_bytes()
    dev_bundle["metadata_path"].write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="metrics"):
        validate_v3_run_bundle(dev, dev_path)
    first_path.write_bytes(first_bytes)
    dev_bundle["raw_path"].write_bytes(raw_bytes)
    dev_bundle["metadata_path"].write_bytes(metadata_bytes)

    # Provider response identity and system fingerprint must each be singleton.
    for field, metadata_field, changed_value in (
        ("response_model", "response_models", "mixed-model"),
        ("system_fingerprint", "system_fingerprints", "mixed-fingerprint"),
    ):
        payload = json.loads(first_bytes)
        payload["generation"][field] = changed_value
        first_path.write_text(json.dumps(payload), encoding="utf-8")
        metadata = json.loads(metadata_bytes)
        metadata["run_record_manifest"][first_path.name] = file_sha256(first_path)
        metadata["run_record_manifest_sha256"] = sha256_json(
            metadata["run_record_manifest"]
        )
        metadata[metadata_field] = sorted(
            set(metadata[metadata_field]) | {changed_value}
        )
        dev_bundle["metadata_path"].write_text(json.dumps(metadata), encoding="utf-8")
        with pytest.raises(ValueError, match="singleton"):
            validate_v3_run_bundle(dev, dev_path)
        first_path.write_bytes(first_bytes)
        dev_bundle["metadata_path"].write_bytes(metadata_bytes)

    # Pilot approval and full preflight bind the actual prior run bundles too.
    pilot_path, pilot = _temporary_v3_config(
        tmp_path, "config-v3-pilot.yaml", "pilot"
    )
    _write_verified_stage_bundle(pilot_path, pilot, monkeypatch)
    analyze_v3(pilot_path)
    pilot_validation = Path(pilot["results_raw"]).parent / "pilot_validation.json"
    full2_path, full2 = _temporary_v3_config(
        tmp_path,
        "config-v3.yaml",
        "full2",
        protocol_lock_path=str((tmp_path / "protocol2.json").resolve()),
        pilot_approval_path=str((tmp_path / "pilot-approval2.json").resolve()),
        pilot_validation_path=str(pilot_validation.resolve()),
    )
    write_v3_protocol_lock(
        full_config_path=full2_path,
        dev_config_path=dev_path,
        dev_validation_path=dev_validation,
        output_path=Path(full2["protocol_lock_path"]),
        approved_by="author",
    )
    pilot_validation_payload = json.loads(
        pilot_validation.read_text(encoding="utf-8")
    )
    quality_decision = tmp_path / "pilot-quality-decision.json"
    quality_decision.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "approved",
                "experiment_id": pilot["experiment_id"],
                "config_sha256": file_sha256(pilot_path),
                "pilot_validation_sha256": file_sha256(pilot_validation),
                "run_record_manifest_sha256": pilot_validation_payload[
                    "run_record_manifest_sha256"
                ],
                "dialogues_reviewed": 160,
                "content_quality_passed": True,
                "approved_by": "quality-reviewer",
            }
        ),
        encoding="utf-8",
    )
    write_v3_pilot_approval(
        full_config_path=full2_path,
        pilot_config_path=pilot_path,
        pilot_validation_path=pilot_validation,
        quality_decision_path=quality_decision,
        output_path=Path(full2["pilot_approval_path"]),
        approved_by="author",
    )
    enforce_v3_full_run_locks(full2, full2_path)
    quality_decision_bytes = quality_decision.read_bytes()
    changed_quality_decision = json.loads(quality_decision_bytes)
    changed_quality_decision["content_quality_passed"] = False
    quality_decision.write_text(
        json.dumps(changed_quality_decision), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="quality decision"):
        enforce_v3_full_run_locks(full2, full2_path)
    quality_decision.write_bytes(quality_decision_bytes)
    enforce_v3_full_run_locks(full2, full2_path)
    first_path.unlink()
    with pytest.raises((FileNotFoundError, ValueError), match="run|bundle|grid"):
        enforce_v3_full_run_locks(full2, full2_path)


def test_v3_retry_diagnostics_do_not_replace_final_output_format_gate(
    tmp_path, monkeypatch
):
    config_path, config = _temporary_v3_config(
        tmp_path, "config-v3-dev.yaml", "retry-gates"
    )
    cefr_coordinate = next(
        coordinate
        for coordinate in v3_grid_items(config)
        if coordinate[2] == "cefr_only"
    )
    graph_coordinate = next(
        coordinate
        for coordinate in v3_grid_items(config)
        if coordinate[2] == "graph_targets"
    )
    _write_verified_stage_bundle(
        config_path,
        config,
        monkeypatch,
        retry_overrides={
            cefr_coordinate: {"content_contract": 1},
            graph_coordinate: {"finish_reason_length": 1},
        },
    )
    bundle = validate_v3_run_bundle(config, config_path)
    assert bundle["accepted_exact_12_turn_rate"] == 1.0
    assert bundle["attempt_level_output_contract_rate"] == pytest.approx(20 / 21)
    assert bundle["attempt_level_output_contract_rate_by_condition"] == {
        "cefr_only": pytest.approx(10 / 11),
        "graph_targets": 1.0,
    }
    assert bundle["format_gate_pass"] is True
    assert bundle["format_gate_scope"] == "persisted_outputs_after_retry"
    assert bundle["attempt_level_output_contract_role"] == (
        "diagnostic_no_automatic_threshold"
    )
    assert bundle["truncation_gate_pass"] is False
    assert bundle["retry_audit"]["by_condition"]["cefr_only"][
        "retry_counts"
    ]["content_contract"] == 1
    assert bundle["retry_audit"]["by_condition"]["graph_targets"][
        "retry_counts"
    ]["finish_reason_length"] == 1
    analyze_v3(config_path)
    result_dir = Path(config["results_raw"]).parent
    assert json.loads((result_dir / "v3_summary.json").read_text(encoding="utf-8"))[
        "schema_version"
    ] == 4
    assert json.loads(
        (result_dir / "analysis_protocol.json").read_text(encoding="utf-8")
    )["schema_version"] == 4
    validation = json.loads(
        (result_dir / "dev_validation.json").read_text(
            encoding="utf-8"
        )
    )
    assert validation["technical_checks_pass"] is False
    assert validation["format_gate_pass"] is True
    assert validation["format_gate_scope"] == "persisted_outputs_after_retry"
    assert validation["attempt_level_output_contract_role"] == (
        "diagnostic_no_automatic_threshold"
    )
    assert validation["truncation_gate_pass"] is False

    pilot_gate, pilot_scope = v3_format_gate(
        "pilot",
        accepted_exact_12_turn_rate=1.0,
        attempt_level_output_contract_rate=20 / 21,
        attempt_level_output_contract_rate_by_condition={
            "cefr_only": 10 / 11,
            "graph_targets": 1.0,
        },
    )
    assert pilot_gate is True
    assert pilot_scope == "persisted_outputs_after_retry"

    # A stored full summary still cannot self-report a pass when the independently
    # verified bundle says the final-output gate failed.
    freeze_bundle = {
        **bundle,
        "format_gate_pass": False,
        "format_gate_scope": "persisted_outputs_after_retry",
        "truncation_gate_pass": True,
    }
    self_reported_summary = {
        "row_count": 800,
        "format_gate_pass": True,
        "format_gate_scope": freeze_bundle["format_gate_scope"],
        "attempt_level_output_contract_role": freeze_bundle[
            "attempt_level_output_contract_role"
        ],
        "truncation_gate_pass": True,
        "accepted_exact_12_turn_rate": freeze_bundle[
            "accepted_exact_12_turn_rate"
        ],
        "attempt_level_output_contract_rate": freeze_bundle[
            "attempt_level_output_contract_rate"
        ],
        "attempt_level_output_contract_rate_by_condition": freeze_bundle[
            "attempt_level_output_contract_rate_by_condition"
        ],
        "run_record_manifest_sha256": freeze_bundle[
            "run_record_manifest_sha256"
        ],
        "retry_audit": freeze_bundle["retry_audit"],
    }
    with pytest.raises(ValueError, match="format gate"):
        validate_v3_automatic_bundle_gate(
            self_reported_summary, freeze_bundle
        )


def test_v3_automatic_bootstrap_resamples_four_pairs_and_ten_scenarios():
    rows = []
    for profile in V3_PROFILES:
        for scenario in V3_SCENARIOS:
            for condition, value in (("cefr_only", 0.0), ("graph_targets", 1.0)):
                rows.append(
                    {
                        "profile": profile,
                        "scenario": scenario,
                        "condition": condition,
                        "same_cefr_counterfactual_selectivity": value,
                    }
                )
    first = paired_cluster_bootstrap(
        rows,
        "same_cefr_counterfactual_selectivity",
        seed=20260710,
        iterations=200,
    )
    second = paired_cluster_bootstrap(
        rows,
        "same_cefr_counterfactual_selectivity",
        seed=20260710,
        iterations=200,
    )

    assert first == second
    assert first["cluster_count"] == 40
    assert first["pair_cluster_count"] == 4
    assert first["scenario_cluster_count"] == 10
    assert first["bootstrap_design"] == "crossed_pair_and_scenario_cluster_resampling"
    assert first["mean_difference_first_minus_second"] == pytest.approx(1.0)


def test_v3_human_sample_is_40_units_80_outputs_and_balances_pair_members():
    config = load_v3_config(ROOT / "experiments" / "config-v3.yaml")
    indexed = {}
    for profile, scenario, condition, index in v3_grid_items(config):
        indexed[(profile, scenario, condition, index)] = {
            "payload": {"profile": profile, "condition": condition},
            "path": Path("unused.json"),
            "intended": {},
            "counterfactual": {},
        }
    selected = select_v3_human_sample(indexed, config, seed=20260710)

    assert len(selected) == 80
    by_unit = defaultdict(list)
    for row in selected:
        by_unit[row["unit_id"]].append(row)
    assert len(by_unit) == 40
    assert all({row["payload"]["condition"] for row in rows} == {"cefr_only", "graph_targets"} for rows in by_unit.values())
    assert all(len({row["payload"]["profile"] for row in rows}) == 1 for rows in by_unit.values())
    counts = Counter(
        next(iter({row["payload"]["profile"] for row in rows}))
        for rows in by_unit.values()
    )
    assert all(counts[profile] == 5 for profile in V3_PROFILES)


def _write_synthetic_full_runs(runs_dir: Path, config: dict) -> None:
    runs_dir.mkdir()
    for serial, (profile, scenario, condition, index) in enumerate(
        v3_grid_items(config), start=1
    ):
        intended, counterfactual, counterpart, target_cefr = build_v3_lessons(
            profile, scenario
        )
        visible = intended if condition == "graph_targets" else None
        dialogue = f"A: It\u2019s synthetic dialogue {serial}.\nB: Review fixture."
        payload = {
            "schema_version": 4,
            "experiment_id": config["experiment_id"],
            "profile": profile,
            "source_profile": profile,
            "counterfactual_profile": counterpart,
            "scenario": scenario,
            "condition": condition,
            "index": index,
            "target_cefr": target_cefr,
            "dialogue": dialogue,
            "intended_lesson": intended,
            "counterfactual_lesson": counterfactual,
            "visible_lesson": visible,
            "metrics": evaluate_dialogue(
                dialogue,
                target_cefr,
                intended,
                counterfactual_lesson=counterfactual,
                visible_lesson=visible,
            ),
        }
        output_path_v3(runs_dir, profile, scenario, condition, index).write_text(
            json.dumps(payload), encoding="utf-8"
        )


def _complete_plain_review(packet: dict, key_by_target: dict) -> str:
    ordinal_values = []
    target_values = []
    for item in packet["items"]:
        first_key = key_by_target[item["targets"][0]["target_annotation_id"]]
        unit_number = int(first_key["unit_id"].rsplit("_", 1)[1])
        rating = 3 + unit_number % 3
        ordinal_values.extend([rating] * 4)
        for target in item["targets"]:
            key = key_by_target[target["target_annotation_id"]]
            positive = int(
                key["condition"] == "graph_targets" and key["intended_role"] == 1
            )
            target_values.append(positive)
    ordinal_iterator = iter(ordinal_values)
    target_iterator = iter(target_values)
    text = re.sub(
        r"(\(1-5\): )TODO",
        lambda match: f"{match.group(1)}{next(ordinal_iterator)}",
        render_v3_review_markdown(packet),
    )
    return re.sub(
        r"(\(0/1\): )TODO",
        lambda match: f"{match.group(1)}{next(target_iterator)}",
        text,
    )


def test_v3_synthetic_export_and_plain_markdown_human_analysis_end_to_end(tmp_path):
    config_path = ROOT / "experiments" / "config-v3.yaml"
    config = load_v3_config(config_path)
    with pytest.raises(ValueError, match="seed"):
        export_v3_annotations(
            config_path,
            runs_dir=tmp_path / "unused-runs",
            output_dir=tmp_path / "unused-output",
            seed=7,
        )
    runs_dir = tmp_path / "runs"
    annotation_dir = tmp_path / "annotations"
    result_dir = tmp_path / "human_results"
    _write_synthetic_full_runs(runs_dir, config)

    exported = export_v3_annotations(
        config_path,
        runs_dir=runs_dir,
        output_dir=annotation_dir,
        seed=20260710,
    )
    assert exported["sampled_outputs"] == 80
    assert exported["sampled_target_decisions"] == 480
    manifest_path = Path(exported["manifest"])
    manifest_bytes = manifest_path.read_bytes()
    wrong_seed_manifest = json.loads(manifest_bytes)
    wrong_seed_manifest["seed"] = 7
    manifest_path.write_text(json.dumps(wrong_seed_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="full config"):
        validate_v3_annotation_inputs(config_path, annotation_dir)
    manifest_path.write_bytes(manifest_bytes)
    validated = validate_v3_annotation_inputs(config_path, annotation_dir)
    rubric_path = annotation_dir / "DIALOGUE_REVIEW_RUBRIC.md"
    assert rubric_path.is_file()
    assert validated["manifest"]["rubric"]["guide_sha256"] == file_sha256(
        rubric_path
    )
    for reviewer_id in ("R1", "R2"):
        assert file_sha256(
            annotation_dir
            / f"reviewer_{reviewer_id}"
            / "DIALOGUE_REVIEW_RUBRIC.md"
        ) == file_sha256(rubric_path)
    app = (annotation_dir / "reviewer_R1" / "review_app.html").read_text(
        encoding="utf-8"
    )
    assert "Download completed JSON" in app
    assert "localStorage" in app
    assert "Validate all" in app
    assert '"condition"' not in app
    assert '"profile"' not in app
    assert "\u2019" not in app
    assert "It's synthetic dialogue" in app
    assert "rubric_attestation" in app
    assert "No practice test or calibration meeting is required" in app

    app_path = annotation_dir / "reviewer_R1" / "review_app.html"
    app_bytes = app_path.read_bytes()
    app_path.write_bytes(app_bytes + b"<!-- changed -->")
    with pytest.raises(ValueError, match="changed after export"):
        validate_v3_annotation_inputs(config_path, annotation_dir)
    app_path.write_bytes(app_bytes)
    rubric_bytes = rubric_path.read_bytes()
    rubric_path.write_bytes(rubric_bytes + b"\nchanged")
    with pytest.raises(ValueError, match="rubric"):
        validate_v3_annotation_inputs(config_path, annotation_dir)
    rubric_path.write_bytes(rubric_bytes)

    key = json.loads(
        (annotation_dir / "private" / "annotation_key.json").read_text(
            encoding="utf-8"
        )
    )
    key_by_target = {row["target_annotation_id"]: row for row in key}
    plain_dir = tmp_path / "plain_dialogue_review"
    completed_dir = plain_dir / "completed"
    completed_dir.mkdir(parents=True)
    for reviewer_id in ("R1", "R2"):
        packet = json.loads(
            (annotation_dir / f"reviewer_{reviewer_id}" / "review_packet.json").read_text(
                encoding="utf-8"
            )
        )
        (plain_dir / f"review_{reviewer_id}.md").write_text(
            render_v3_review_markdown(packet), encoding="utf-8"
        )
        completed_text = _complete_plain_review(packet, key_by_target)
        if reviewer_id == "R2":
            completed_text = re.sub(
                r"(- Naturalness \(1-5\): )[1-5]",
                r"\g<1>1",
                completed_text,
                count=1,
            )
            completed_text = re.sub(
                r"(- Correct and natural realization \(0/1\): )([01])",
                lambda match: f"{match.group(1)}{1 - int(match.group(2))}",
                completed_text,
                count=1,
            )
        (completed_dir / f"review_{reviewer_id}_completed.md").write_text(
            completed_text, encoding="utf-8"
        )

    result_dir.mkdir()
    for obsolete_name in (
        "matcher_validation.csv",
        "adjudication_app.html",
        "v3_adjudication_completed.json",
    ):
        (result_dir / obsolete_name).write_text("obsolete", encoding="utf-8")
    pending = analyze_v3_annotations(
        config_path,
        annotation_dir,
        result_dir=result_dir,
        plain_review_dir=plain_dir,
    )
    assert pending["schema_version"] == 4
    assert pending["analysis_complete"] is False
    assert pending["adjudication_queue_count"] == 2
    assert pending["unresolved_adjudication_count"] == 2
    assert pending["adjudication_markdown"] == (
        "results/v3-full/human_results/adjudication.md"
    )
    assert not any(
        (result_dir / obsolete_name).exists()
        for obsolete_name in (
            "matcher_validation.csv",
            "adjudication_app.html",
            "v3_adjudication_completed.json",
        )
    )
    queue = json.loads(
        (result_dir / "adjudication_queue.json").read_text(encoding="utf-8")
    )
    assert len(queue) == 2
    adjudication = (result_dir / "adjudication.md").read_text(encoding="utf-8")
    adjudication = adjudication.replace(
        "Adjudicator ID: TODO", "Adjudicator ID: TEST_AUTHOR"
    )
    for row in queue:
        adjudication = adjudication.replace(
            f"Final value ({row['lower']}-{row['upper']}): TODO",
            f"Final value ({row['lower']}-{row['upper']}): {row['r1_value']}",
            1,
        )
        adjudication = adjudication.replace(
            "Reason: TODO", "Reason: synthetic adjudication fixture", 1
        )
    (completed_dir / "adjudication_completed.md").write_text(
        adjudication, encoding="utf-8"
    )

    summary = analyze_v3_annotations(
        config_path,
        annotation_dir,
        result_dir=result_dir,
        plain_review_dir=plain_dir,
    )
    assert summary["schema_version"] == 4
    assert summary["analysis_complete"] is True
    assert summary["review_source_format"] == "canonical_plain_markdown"
    assert summary["review_source_version"] == "v3-dialogue-review-plain-1"
    assert summary["plain_review_dir"] == "results/v3-full/plain_dialogue_review"
    assert summary["agreement_row_count"] == 5
    assert summary["seed"] == 20260710
    assert summary["sampled_outputs"] == 80
    assert summary["unresolved_adjudication_count"] == 0
    assert 0 < summary["naturalness_qwk"] < 1
    assert summary["target_indicator_ac1"] > 0.99
    assert summary["counterfactual_selectivity_gate_pass"] is True
    assert summary["naturalness_noninferiority_gate_pass"] is True
    assert summary["evidence_gate_pass"] is True
    review_manifest = json.loads(
        (result_dir / "review_manifest.json").read_text(encoding="utf-8")
    )
    assert review_manifest["source_git_revision"] == summary["analysis_git_revision"]
    assert review_manifest["verification_scope"] == {
        "raw_review_to_condition_mapping_requires_private_key": True,
        "published_adjudicated_outcomes_include_unblinded_mapping": True,
        "aggregate_statistics_recomputable_from_published_outcomes": True,
    }
    assert summary["automatic_proxy_comparison_count"] == 3
    assert (result_dir / "automatic_proxy_comparison.csv").is_file()
    assert not (result_dir / "matcher_validation.csv").exists()
    with (result_dir / "confirmatory_comparisons.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        comparisons = list(csv.DictReader(handle))
    assert {row["pair_cluster_count"] for row in comparisons} == {"4"}
    assert {row["scenario_cluster_count"] for row in comparisons} == {"10"}
    assert {row["bootstrap_design"] for row in comparisons} == {
        "crossed_pair_and_scenario_cluster_resampling"
    }
