import csv

import pytest

from experiments.analyze import (
    AUTOMATIC_IN_LEVEL_SENSITIVITY_MARGIN,
    HUMAN_GUARDRAIL_NONINFERIORITY_MARGIN,
    MODE_SELECTION_HUMAN_TARGET_RATE_MARGIN,
    PROTOCOL_SEED,
    confirmatory_comparison_rows,
    human_outcome_rows,
    protocol_registry,
)


PROFILES = ("P1", "P4", "P2", "P3")
COUNTERFACTUAL = {"P1": "P4", "P4": "P1", "P2": "P3", "P3": "P2"}
CONDITIONS = (
    "cefr_only",
    "profile_prompt",
    "target_list",
    "full_kg",
    "wrong_profile",
)


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _human_tables():
    # Two intended and two counterfactual targets per dialogue.  These patterns
    # yield human CS of 0, .5, 1, 1, and -1 across the five conditions.
    hits = {
        "cefr_only": ([1, 0], [1, 0]),
        "profile_prompt": ([1, 1], [1, 0]),
        "target_list": ([1, 1], [0, 0]),
        "full_kg": ([1, 1], [0, 0]),
        "wrong_profile": ([0, 0], [1, 1]),
    }
    target_rows = []
    key_rows = []
    target_number = 0
    annotation_number = 0
    for profile in PROFILES:
        for scenario in ("s1", "s2"):
            for condition in CONDITIONS:
                annotation_number += 1
                annotation_id = f"A{annotation_number:04d}"
                intended_hits, counterfactual_hits = hits[condition]
                roles_and_hits = [
                    ("intended", number, hit)
                    for number, hit in enumerate(intended_hits, start=1)
                ] + [
                    ("counterfactual", number, hit)
                    for number, hit in enumerate(counterfactual_hits, start=1)
                ]
                for role, number, hit in roles_and_hits:
                    target_number += 1
                    target_annotation_id = f"T{target_number:06d}"
                    target_id = f"{profile}:{scenario}:{role}:{number}"
                    target_rows.append(
                        {
                            "target_annotation_id": target_annotation_id,
                            "annotation_id": annotation_id,
                            "target_id": target_id,
                            "adjudicated_realized": str(hit),
                            "adjudicated_correct": str(hit),
                            "adjudicated_natural": str(hit),
                        }
                    )
                    visible_role = int(
                        (condition in {"target_list", "full_kg"} and role == "intended")
                        or (condition == "wrong_profile" and role == "counterfactual")
                    )
                    key_rows.append(
                        {
                            "target_annotation_id": target_annotation_id,
                            "annotation_id": annotation_id,
                            "experiment_id": "human-test",
                            "profile": profile,
                            "source_profile": profile,
                            "counterfactual_profile": COUNTERFACTUAL[profile],
                            "condition": condition,
                            "index": "0",
                            "scenario": scenario,
                            "run_file": "unused.json",
                            "target_id": target_id,
                            "intended_role": str(int(role == "intended")),
                            "counterfactual_role": str(int(role == "counterfactual")),
                            "visible_role": str(visible_role),
                            "visible_lesson_role": "",
                        }
                    )
    return target_rows, key_rows


def test_confirmatory_family_uses_exactly_four_adjudicated_human_contrasts(tmp_path):
    targets, key = _human_tables()
    targets_path = tmp_path / "adjudicated_targets.csv"
    key_path = tmp_path / "annotation_key.csv"
    _write(targets_path, targets)
    _write(key_path, key)

    outcomes = human_outcome_rows(targets_path, key_path)
    comparisons = confirmatory_comparison_rows(
        outcomes,
        iterations=200,
        seed=PROTOCOL_SEED,
    )

    assert len(outcomes) == 4 * 2 * 5
    assert len(comparisons) == 4
    by_name = {row["contrast"]: row for row in comparisons}
    assert by_name["profile_prompt_minus_cefr_only"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(0.5)
    assert by_name["target_list_minus_profile_prompt"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(0.5)
    assert by_name["full_kg_minus_wrong_profile"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(2.0)
    assert by_name["full_kg_minus_target_list_human_correct_natural"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(0.0)
    assert all(row["family"] == "confirmatory_human" for row in comparisons)
    assert all(row["analysis_role"] == "confirmatory" for row in comparisons)
    assert all(row["adjustment"] == "holm" for row in comparisons)
    assert all(row["protocol_seed"] == 20260710 for row in comparisons)


def test_adjudicated_columns_cannot_be_present_but_blank(tmp_path):
    targets, key = _human_tables()
    targets[0]["adjudicated_natural"] = ""
    targets_path = tmp_path / "adjudicated_targets.csv"
    key_path = tmp_path / "annotation_key.csv"
    _write(targets_path, targets)
    _write(key_path, key)

    with pytest.raises(ValueError, match="adjudicated_natural"):
        human_outcome_rows(targets_path, key_path)


def test_protocol_registry_freezes_seed_margins_roles_and_gate_order():
    registry = protocol_registry()

    assert registry["seed"] == PROTOCOL_SEED == 20260710
    assert (
        registry["human_guardrail_noninferiority_margin_points"]
        == HUMAN_GUARDRAIL_NONINFERIORITY_MARGIN
        == -0.5
    )
    assert (
        registry["mode_selection_human_correct_natural_rate_margin"]
        == MODE_SELECTION_HUMAN_TARGET_RATE_MARGIN
        == -0.05
    )
    assert (
        registry["automatic_in_level_lower_bound_sensitivity_margin"]
        == AUTOMATIC_IN_LEVEL_SENSITIVITY_MARGIN
        == -0.05
    )
    assert registry["automatic_metrics_role"] == "secondary"
    sensitivity = registry["automatic_in_level_lower_bound_sensitivity_contrast"]
    assert sensitivity == {
        "name": "full_kg_minus_target_list_in_level_lower_bound",
        "first_condition": "full_kg",
        "second_condition": "target_list",
        "metric": "in_level_rate_lower_bound",
        "family": "automatic_in_level_sensitivity",
        "analysis_role": "secondary",
        "adjustment": "none",
    }
    assert len(registry["confirmatory_contrasts"]) == 4
    assert registry["gates"] == [
        "mode_selection_locked",
        "frontier_review_generation_ready",
        "pilot_complete_and_approved",
        "full_run_complete_then_frozen",
    ]
