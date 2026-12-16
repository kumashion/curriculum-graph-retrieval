import pytest

from eval.personalization import (
    counterfactual_selectivity,
    coverage_hit_map,
    distinct_frontier_dose_per_100_content_tokens,
    intended_frontier_recall,
    lesson_selection_audit,
    personalization_metrics,
    same_cefr_counterfactual_selectivity,
)


def test_hit_metrics_distinguish_intended_and_same_cefr_counterfactual_lessons():
    intended = coverage_hit_map(
        {
            "lex_hits": {"lex:own_a.n": True, "lex:own_b.v": True},
            "gram_hits": {"gram:own": False},
        }
    )
    counterfactual = coverage_hit_map(
        {
            "lex_hits": {"lex:other_a.n": False, "lex:other_b.v": False},
            "gram_hits": {"gram:other": True},
        }
    )

    metrics = personalization_metrics(
        intended,
        counterfactual,
        total_content_tokens=40,
        intended_cefr="B1",
        counterfactual_cefr="B1",
    )

    assert metrics["intended_frontier_recall"] == pytest.approx(2 / 3)
    assert metrics["counterfactual_frontier_recall"] == pytest.approx(1 / 3)
    assert metrics["same_cefr_counterfactual_selectivity"] == pytest.approx(1 / 3)
    assert metrics["distinct_frontier_dose_per_100_content_tokens"] == 5.0


def test_identical_lesson_has_zero_counterfactual_selectivity():
    hits = {"lex:a.n": True, "gram:a": False}
    assert same_cefr_counterfactual_selectivity(
        hits,
        hits,
        "A2",
        "A2",
    ) == 0.0


def test_hit_metric_empty_targets_and_token_boundaries():
    assert intended_frontier_recall({}) == 0.0
    assert counterfactual_selectivity({}, {}) == 0.0
    assert distinct_frontier_dose_per_100_content_tokens({}, 0) == 0.0
    assert distinct_frontier_dose_per_100_content_tokens({"lex:a.n": True}, 0) == 0.0
    with pytest.raises(ValueError, match="non-negative"):
        distinct_frontier_dose_per_100_content_tokens({}, -1)
    with pytest.raises(ValueError, match="same CEFR"):
        counterfactual_selectivity(
            {"lex:a.n": True},
            {"lex:b.n": False},
            intended_cefr="A2",
            counterfactual_cefr="B1",
        )


def test_lesson_selection_audit_includes_inclusive_boundaries_and_overchallenge():
    lesson = {
        "targets": [
            {"id": "lex:at_low.n", "kind": "lexical", "cefr": "B1"},
            {"id": "gram:at_high", "kind": "grammatical", "cefr": None},
            {"id": "lex:too_hard.n", "kind": "lexical", "cefr": "B2"},
            {"id": "lex:too_easy.n", "kind": "lexical", "cefr": "A2"},
        ]
    }
    beliefs = {
        "lex:at_low.n": 0.15,
        "gram:at_high": 0.65,
        "lex:too_hard.n": 0.1,
        "lex:too_easy.n": 0.9,
        "gram:mastered": 0.7,
        "gram:unmastered": 0.69,
    }
    prerequisites = {
        "lex:at_low.n": ["gram:mastered"],
        "gram:at_high": [],
        "lex:too_hard.n": ["gram:unmastered"],
        "lex:too_easy.n": [],
    }

    audit = lesson_selection_audit(
        lesson,
        beliefs,
        "B1",
        prerequisites,
        theta_low=0.15,
        theta_high=0.65,
        theta_mastered=0.7,
    )
    by_id = {row["id"]: row for row in audit["target_audits"]}

    assert by_id["lex:at_low.n"]["belief_in_learnable_band"] is True
    assert by_id["lex:at_low.n"]["prerequisites_satisfied"] is True
    assert by_id["gram:at_high"]["level_eligible"] is True
    assert by_id["gram:at_high"]["belief_in_learnable_band"] is True
    assert by_id["lex:too_hard.n"]["overchallenge"] is True
    assert by_id["lex:too_hard.n"]["unmet_prerequisites"] == (
        "gram:unmastered",
    )
    assert by_id["lex:too_easy.n"]["above_learnable_band"] is True
    assert by_id["lex:too_easy.n"]["overchallenge"] is False
    assert audit["level_eligibility_rate"] == 0.75
    assert audit["belief_learnable_band_rate"] == 0.5
    assert audit["prerequisite_satisfaction_rate"] == 0.75
    assert audit["overchallenge_rate"] == 0.25


def test_empty_lesson_selection_audit_is_not_vacuously_reported_as_passed():
    audit = lesson_selection_audit({"targets": []}, {}, "A1")
    assert audit["target_count"] == 0
    assert audit["level_eligibility_rate"] == 0.0
    assert audit["belief_learnable_band_rate"] == 0.0
    assert audit["prerequisite_satisfaction_rate"] == 0.0
    assert audit["overchallenge_rate"] == 0.0
    assert audit["all_level_eligible"] is False
    assert audit["all_beliefs_in_learnable_band"] is False
    assert audit["all_prerequisites_satisfied"] is False
