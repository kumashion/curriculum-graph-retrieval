from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

import experiments.freeze_v3 as freeze_v3_module
from experiments.analyze_annotations_v3 import (
    build_v3_automatic_proxy_comparison,
    build_v3_human_condition_summary,
    build_v3_human_target_decisions,
    build_v3_secondary_comparisons,
)
from experiments.export_annotations_v3 import (
    annotation_export_git_revision,
    build_v3_annotation_materials,
    v3_annotation_export_source_sha256s,
    validate_v3_run,
)
from experiments.freeze_v3 import (
    V3_COMPLETION_TOKEN_DETAIL_FIELDS,
    V3_GENERATION_FIELDS,
    V3_PLAIN_REVIEW_LOCAL_ONLY_FILES,
    V3_PLAIN_REVIEW_PUBLIC_FILES,
    V3_PROMPT_TOKEN_DETAIL_FIELDS,
    V3_RUN_TOP_LEVEL_FIELDS,
    V3_USAGE_FIELDS,
    _validate_annotation_export_revision,
    _validate_v3_reliability_summary,
    _v3_plain_review_freeze_files,
    _validate_csv_rows,
    validate_v3_run_privacy_schema,
)


def _lesson(prefix: str) -> dict:
    return {
        "targets": [
            {"id": f"lex:{prefix}_one.n", "kind": "lexical", "label": "one"},
            {"id": f"lex:{prefix}_two.v", "kind": "lexical", "label": "two"},
            {
                "id": f"gram:{prefix}_construction",
                "kind": "grammatical",
                "label": "construction",
            },
        ]
    }


def _run_payload() -> dict:
    intended = _lesson("intended")
    counterfactual = _lesson("counterfactual")
    return {
        "schema_version": 4,
        "experiment_id": "v3-test",
        "profile": "P1",
        "source_profile": "P1",
        "counterfactual_profile": "P2",
        "scenario": "scenario",
        "condition": "graph_targets",
        "index": 0,
        "target_cefr": "A2",
        "dialogue": "A: Hello.\nB: Hello.",
        "intended_lesson": intended,
        "counterfactual_lesson": counterfactual,
        "visible_lesson": intended,
        "metrics": {
            "intended_lex_hits": {
                "lex:intended_one.n": True,
                "lex:intended_two.v": False,
            },
            "intended_gram_hits": {"gram:intended_construction": True},
            "counterfactual_lex_hits": {
                "lex:counterfactual_one.n": False,
                "lex:counterfactual_two.v": True,
            },
            "counterfactual_gram_hits": {
                "gram:counterfactual_construction": False
            },
        },
    }


def _config() -> dict:
    return {
        "experiment_id": "v3-test",
        "profiles": ["P1", "P2"],
        "scenarios": ["scenario"],
        "conditions": ["cefr_only", "graph_targets"],
        "n_per_cell": 5,
    }


def test_exporter_binds_binary_automatic_hits_and_source_provenance(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    run_path = runs_dir / "run.json"
    record = validate_v3_run(_run_payload(), run_path, _config())
    assert record["automatic_matcher_hits"] == {
        "lex:intended_one.n": 1,
        "lex:intended_two.v": 0,
        "gram:intended_construction": 1,
        "lex:counterfactual_one.n": 0,
        "lex:counterfactual_two.v": 1,
        "gram:counterfactual_construction": 0,
    }
    record.update({"pair_id": "pair_01", "unit_id": "unit_01"})
    _, key_rows = build_v3_annotation_materials(
        [record], experiment_id="v3-test", runs_dir=runs_dir, seed=20260710
    )
    assert len(key_rows) == 6
    assert {row["automatic_matcher_hit"] for row in key_rows} == {0, 1}
    assert {row["target_kind"] for row in key_rows} == {
        "lexical",
        "grammatical",
    }

    source_hashes = v3_annotation_export_source_sha256s()
    assert set(source_hashes) == {
        "experiments/export_annotations_v3.py",
        "experiments/review_app_v3.py",
        "paper_output/V3_DIALOGUE_REVIEW_RUBRIC.md",
    }
    assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in source_hashes.values())
    assert re.fullmatch(r"[0-9a-f]{40,64}", annotation_export_git_revision())


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda payload: payload["metrics"]["intended_lex_hits"].pop(
                "lex:intended_one.n"
            ),
            "missing automatic matcher hit",
        ),
        (
            lambda payload: payload["metrics"]["intended_lex_hits"].__setitem__(
                "lex:intended_one.n", "yes"
            ),
            "automatic matcher hit must be binary",
        ),
    ],
)
def test_exporter_rejects_absent_or_malformed_automatic_hits(
    tmp_path: Path, mutate, message: str
) -> None:
    payload = _run_payload()
    mutate(payload)
    with pytest.raises(ValueError, match=message):
        validate_v3_run(payload, tmp_path / "run.json", _config())


def _outcomes() -> list[dict]:
    rows = []
    for pair_index in range(4):
        for scenario_index in range(10):
            pair_id = f"pair_{pair_index + 1:02d}"
            scenario = f"scenario_{scenario_index + 1:02d}"
            unit_id = f"{pair_id}_{scenario}"
            for condition in ("cefr_only", "graph_targets"):
                graph = condition == "graph_targets"
                rows.append(
                    {
                        "annotation_id": f"{unit_id}_{condition}",
                        "pair_id": pair_id,
                        "unit_id": unit_id,
                        "scenario": scenario,
                        "condition": condition,
                        "naturalness_rating_1to5": 4.0,
                        "coherence_rating_1to5": 4.0 if graph else 3.0,
                        "scenario_fit_rating_1to5": 4.0,
                        "level_appropriateness_rating_1to5": 3.0 if graph else 4.0,
                        "human_intended_frontier_recall": 0.75 if graph else 0.25,
                        "human_counterfactual_frontier_recall": 0.0 if graph else 0.25,
                        "human_same_cefr_counterfactual_selectivity": (
                            0.75 if graph else 0.0
                        ),
                        "human_correct_natural_target_realization": (
                            0.75 if graph else None
                        ),
                    }
                )
    return rows


def test_secondary_comparisons_and_condition_summary_use_crossed_design() -> None:
    outcomes = _outcomes()
    secondary = build_v3_secondary_comparisons(
        outcomes, seed=20260710, iterations=100
    )
    by_metric = {row["metric"]: row for row in secondary}
    assert set(by_metric) == {
        "coherence_rating_1to5",
        "scenario_fit_rating_1to5",
        "level_appropriateness_rating_1to5",
    }
    assert by_metric["coherence_rating_1to5"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(1.0)
    assert by_metric["scenario_fit_rating_1to5"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(0.0)
    assert by_metric["level_appropriateness_rating_1to5"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(-1.0)
    assert {row["analysis_role"] for row in secondary} == {"secondary"}
    assert {row["claim_role"] for row in secondary} == {"exploratory"}
    assert {row["evidence_gate"] for row in secondary} == {False}
    assert {row["bootstrap_design"] for row in secondary} == {
        "crossed_pair_and_scenario_cluster_resampling"
    }

    summaries = build_v3_human_condition_summary(
        outcomes, seed=20260710, iterations=100
    )
    assert len(summaries) == 15
    assert sum(
        row["metric"] == "human_correct_natural_target_realization"
        for row in summaries
    ) == 1
    realization = next(
        row
        for row in summaries
        if row["metric"] == "human_correct_natural_target_realization"
    )
    assert realization["condition"] == "graph_targets"
    assert realization["mean"] == pytest.approx(0.75)
    assert all(row["n_outputs"] == 40 for row in summaries)


def test_final_target_decisions_and_automatic_proxy_calculations() -> None:
    key_rows = []
    target_by_id = {}
    first_targets = {}
    second_targets = {}
    observations = [
        ("lexical", 1, 1),
        ("lexical", 1, 0),
        ("lexical", 0, 1),
        ("lexical", 0, 0),
        ("grammatical", 1, 1),
        ("grammatical", 0, 0),
    ]
    for index, (kind, automatic, human) in enumerate(observations, start=1):
        target_annotation_id = f"T{index:02d}"
        key_rows.append(
            {
                "target_annotation_id": target_annotation_id,
                "annotation_id": "A001",
                "experiment_id": "v3-test",
                "pair_id": "pair_01",
                "unit_id": "unit_01",
                "profile": "P1",
                "counterfactual_profile": "P2",
                "condition": "graph_targets",
                "index": 0,
                "scenario": "scenario",
                "run_file": "run.json",
                "target_id": f"target:{index}",
                "target_kind": kind,
                "intended_role": int(index <= 3),
                "counterfactual_role": int(index > 3),
                "visible_role": int(index <= 3),
                "automatic_matcher_hit": automatic,
            }
        )
        target_by_id[target_annotation_id] = {
            "target_label": f"target {index}",
            "target_gloss": "gloss",
        }
        rating = {"human_target_indicator": human}
        first_targets[target_annotation_id] = rating
        second_targets[target_annotation_id] = dict(rating)
    validated = {"key_rows": key_rows, "target_by_id": target_by_id}
    first = {"targets": first_targets}
    second = {"targets": second_targets}
    decisions = build_v3_human_target_decisions(validated, first, second, {})
    assert len(decisions) == 6
    assert [row["human_target_indicator"] for row in decisions] == [1, 0, 1, 0, 1, 0]
    assert all(
        {"target_kind", "intended_role", "counterfactual_role", "visible_role",
         "automatic_matcher_hit", "human_target_indicator"}.issubset(row)
        for row in decisions
    )

    matcher = {
        row["target_kind"]: row
        for row in build_v3_automatic_proxy_comparison(decisions)
    }
    assert (
        matcher["lexical"]["true_positive"],
        matcher["lexical"]["false_positive"],
        matcher["lexical"]["false_negative"],
        matcher["lexical"]["true_negative"],
    ) == (1, 1, 1, 1)
    assert matcher["lexical"]["precision"] == pytest.approx(0.5)
    assert matcher["lexical"]["recall"] == pytest.approx(0.5)
    assert matcher["lexical"]["f1"] == pytest.approx(0.5)
    assert matcher["lexical"]["raw_agreement"] == pytest.approx(0.5)
    assert (
        matcher["overall"]["true_positive"],
        matcher["overall"]["false_positive"],
        matcher["overall"]["false_negative"],
        matcher["overall"]["true_negative"],
    ) == (2, 1, 1, 2)
    assert matcher["overall"]["precision"] == pytest.approx(2 / 3)
    assert matcher["overall"]["recall"] == pytest.approx(2 / 3)
    assert matcher["overall"]["f1"] == pytest.approx(2 / 3)
    assert matcher["overall"]["raw_agreement"] == pytest.approx(2 / 3)
    assert {row["analysis_role"] for row in matcher.values()} == {
        "automatic_occurrence_vs_combined_human_proxy"
    }
    assert {row["reference_definition"] for row in matcher.values()} == {
        "combined_correct_and_natural"
    }
    assert {row["interpretation"] for row in matcher.values()} == {
        "proxy_concordance_not_matcher_error"
    }


@pytest.mark.parametrize("field", ["automatic_matcher_hit", "human_target_indicator"])
def test_automatic_proxy_comparison_rejects_nonbinary_hits(field: str) -> None:
    row = {
        "target_kind": "lexical",
        "automatic_matcher_hit": 1,
        "human_target_indicator": 1,
    }
    row[field] = "yes"
    with pytest.raises(ValueError, match="requires binary"):
        build_v3_automatic_proxy_comparison([row])


def test_frozen_csv_validation_fills_union_columns_for_heterogeneous_rows(
    tmp_path: Path,
) -> None:
    path = tmp_path / "heterogeneous.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "margin"])
        writer.writeheader()
        writer.writerow({"metric": "cs"})
        writer.writerow({"metric": "naturalness", "margin": -0.5})
    _validate_csv_rows(
        path,
        [{"metric": "cs"}, {"metric": "naturalness", "margin": -0.5}],
        "heterogeneous fixture",
    )


def test_plain_review_freeze_uses_exact_public_whitelist(tmp_path: Path) -> None:
    review_dir = tmp_path / "plain_dialogue_review"
    for relative in {
        *V3_PLAIN_REVIEW_PUBLIC_FILES,
        *V3_PLAIN_REVIEW_LOCAL_ONLY_FILES,
    }:
        path = review_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n", encoding="utf-8")
    assert set(
        _v3_plain_review_freeze_files(
            review_dir, adjudication_queue_count=0
        )
    ) == set(V3_PLAIN_REVIEW_PUBLIC_FILES)

    backup = review_dir / "completed" / "annotation_key-backup.json"
    backup.write_text("secret\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strict evidence set"):
        _v3_plain_review_freeze_files(
            review_dir, adjudication_queue_count=0
        )


def test_reliability_summary_is_bound_but_does_not_become_a_gate() -> None:
    summary = {
        "naturalness_qwk": 0.55,
        "naturalness_qwk_gate": 0.60,
        "target_indicator_ac1": 0.90,
        "target_indicator_ac1_gate": 0.80,
        "reviewer_agreement_benchmarks_met": False,
        "reviewer_repeat_review_required": False,
    }
    _validate_v3_reliability_summary(summary, 0.55, 0.90)
    summary["naturalness_qwk"] = 0.75
    with pytest.raises(ValueError, match="differs from recomputed"):
        _validate_v3_reliability_summary(summary, 0.55, 0.90)


def test_run_privacy_schema_rejects_raw_reasoning_fields(tmp_path: Path) -> None:
    usage = {field: 0 for field in V3_USAGE_FIELDS}
    usage["completion_tokens_details"] = {
        field: 0 for field in V3_COMPLETION_TOKEN_DETAIL_FIELDS
    }
    usage["prompt_tokens_details"] = {
        field: 0 for field in V3_PROMPT_TOKEN_DETAIL_FIELDS
    }
    generation = {field: None for field in V3_GENERATION_FIELDS}
    generation.update(
        {
            "usage": usage,
            "reasoning_present": True,
            "reasoning_length": 12,
            "reasoning_sha256": "a" * 64,
        }
    )
    payload = {field: None for field in V3_RUN_TOP_LEVEL_FIELDS}
    payload["generation"] = generation
    validate_v3_run_privacy_schema(payload, tmp_path / "safe.json")

    generation["raw_reasoning"] = "must not freeze"
    with pytest.raises(ValueError, match="privacy-safe"):
        validate_v3_run_privacy_schema(payload, tmp_path / "unsafe.json")


def test_annotation_export_revision_must_contain_recorded_sources(
    monkeypatch,
) -> None:
    manifest = {
        "export_git_revision": "abc123",
        "export_source_sha256": {"experiments/export_annotations_v3.py": "a" * 64},
    }

    class Result:
        returncode = 0

    monkeypatch.setattr(freeze_v3_module.subprocess, "run", lambda *args, **kwargs: Result())
    _validate_annotation_export_revision(manifest)
    Result.returncode = 1
    with pytest.raises(ValueError, match="recorded Git revision"):
        _validate_annotation_export_revision(manifest)
