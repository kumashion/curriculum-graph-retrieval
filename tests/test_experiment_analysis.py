from copy import deepcopy

import matplotlib.image as mpimg
import pytest

from experiments.analyze import (
    METRICS,
    automatic_sensitivity_status,
    cell_rows,
    clustered_condition_bootstrap,
    clustered_difference_bootstrap,
    comparison_rows,
    paired_rows,
    summary_rows,
    validate_grid,
    write_csv,
)
from experiments.plots import (
    comparison_metric_rows,
    load_v2_tables,
    plot_counterfactual_selectivity,
    plot_frontier_recall,
    summary_metric_rows,
)


CONFIG = {
    "experiment_id": "synthetic-v2",
    "profiles": ["P1", "P4", "P2", "P3"],
    "scenarios": ["s1", "s2"],
    "conditions": [
        "cefr_only",
        "profile_prompt",
        "target_list",
        "full_kg",
        "wrong_profile",
    ],
    "n_per_cell": 2,
}
COUNTERFACTUAL = {"P1": "P4", "P4": "P1", "P2": "P3", "P3": "P2"}
TARGET_CEFR = {"P1": "A2", "P4": "A2", "P2": "B1", "P3": "B1"}


def synthetic_rows() -> list[dict]:
    intended_recall = {
        "cefr_only": 0.3,
        "profile_prompt": 0.5,
        "target_list": 0.7,
        "full_kg": 0.8,
        "wrong_profile": 0.1,
    }
    selectivity = {
        "cefr_only": 0.0,
        "profile_prompt": 0.2,
        "target_list": 0.4,
        "full_kg": 0.6,
        "wrong_profile": -0.6,
    }
    visible_recall = {"target_list": 0.7, "full_kg": 0.8, "wrong_profile": 0.8}
    rows = []
    for profile in CONFIG["profiles"]:
        for scenario in CONFIG["scenarios"]:
            for condition in CONFIG["conditions"]:
                for index in range(CONFIG["n_per_cell"]):
                    row = {metric: None for metric in METRICS}
                    row.update(
                        {
                            "experiment_id": CONFIG["experiment_id"],
                            "profile": profile,
                            "counterfactual_profile": COUNTERFACTUAL[profile],
                            "scenario": scenario,
                            "condition": condition,
                            "i": index,
                            "target_cefr": TARGET_CEFR[profile],
                            "same_cefr_counterfactual_selectivity": selectivity[
                                condition
                            ],
                            "intended_frontier_recall": intended_recall[condition],
                            "counterfactual_frontier_recall": (
                                intended_recall[condition] - selectivity[condition]
                            ),
                            "distinct_frontier_dose_per_100_content_tokens": 4.0,
                            "visible_target_recall": visible_recall.get(condition),
                            "visible_lex_cov": visible_recall.get(condition),
                            "visible_gram_cov": visible_recall.get(condition),
                            "in_level_rate_lower_bound": 0.8,
                            "in_level_rate_upper_bound": 0.9,
                            "above_level_violation_rate_lower_bound": 0.1,
                            "above_level_violation_rate_upper_bound": 0.2,
                            "in_level_strict": 0.85,
                            "in_level_freqbackstop": 0.86,
                            "oov_rate": 0.1,
                        }
                    )
                    rows.append(row)
    return rows


def test_validation_rejects_mixed_experiment_ids_and_non_finite_metrics():
    rows = synthetic_rows()
    validate_grid(rows, CONFIG)

    mixed = deepcopy(rows)
    mixed[0]["experiment_id"] = "another-run"
    with pytest.raises(ValueError, match="experiment_id mismatch"):
        validate_grid(mixed, CONFIG)

    non_finite = deepcopy(rows)
    non_finite[0]["same_cefr_counterfactual_selectivity"] = float("nan")
    with pytest.raises(ValueError, match="must be finite"):
        validate_grid(non_finite, CONFIG)

    missing_visible = deepcopy(rows)
    target_list_row = next(
        row for row in missing_visible if row["condition"] == "target_list"
    )
    target_list_row["visible_target_recall"] = None
    with pytest.raises(ValueError, match="missing visible metrics"):
        validate_grid(missing_visible, CONFIG)
    with pytest.raises(ValueError, match="unequal replicate counts"):
        paired_rows(
            missing_visible,
            "full_kg",
            "target_list",
            "visible_target_recall",
        )


def test_condition_bootstrap_keeps_matched_profile_members_together():
    values = {"P1": 1.0, "P4": -1.0, "P2": 0.5, "P3": -0.5}
    rows = [
        {
            "profile": profile,
            "counterfactual_profile": COUNTERFACTUAL[profile],
            "scenario": "s1",
            "condition": "full_kg",
            "same_cefr_counterfactual_selectivity": value,
        }
        for profile, value in values.items()
    ]

    estimates = clustered_condition_bootstrap(
        rows,
        "full_kg",
        "same_cefr_counterfactual_selectivity",
        iterations=100,
        seed=7,
    )

    assert estimates == pytest.approx([0.0] * 100)


def test_condition_contrasts_resample_independent_replicates_within_cells():
    rows = []
    for profile in CONFIG["profiles"]:
        for condition in ("full_kg", "target_list"):
            for index, value in enumerate((0.0, 1.0)):
                rows.append(
                    {
                        "profile": profile,
                        "counterfactual_profile": COUNTERFACTUAL[profile],
                        "scenario": "s1",
                        "condition": condition,
                        "i": index,
                        "visible_target_recall": value,
                    }
                )

    paired_cells = paired_rows(
        rows, "full_kg", "target_list", "visible_target_recall"
    )
    estimates = clustered_difference_bootstrap(
        paired_cells, iterations=200, seed=19
    )

    # Index-aligned subtraction would produce only zero differences here.
    # Independent within-condition resampling must retain replicate variance.
    assert any(abs(estimate) > 0 for estimate in estimates)
    assert sum(estimates) / len(estimates) == pytest.approx(0.0, abs=0.08)


def test_v2_summaries_and_paired_contrasts_use_expected_grain():
    rows = synthetic_rows()
    summaries = summary_rows(rows, CONFIG, iterations=200, seed=11)
    comparisons = comparison_rows(rows, iterations=200, seed=22)

    full_cs = next(
        row
        for row in summaries
        if row["condition"] == "full_kg"
        and row["metric"] == "same_cefr_counterfactual_selectivity"
    )
    assert full_cs["mean"] == pytest.approx(0.6)
    assert full_cs["n_outputs"] == 16
    assert full_cs["n_profile_scenario_cells"] == 8
    assert full_cs["n_matched_profile_pairs"] == 2

    by_contrast = {row["contrast"]: row for row in comparisons}
    assert by_contrast["profile_prompt_minus_cefr_only"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(0.2)
    assert by_contrast["target_list_minus_profile_prompt"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(0.2)
    assert by_contrast["full_kg_minus_target_list"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(0.2)
    assert by_contrast["full_kg_minus_wrong_profile"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(1.2)
    assert by_contrast["full_kg_minus_target_list_visible_target_recall"][
        "mean_difference_first_minus_second"
    ] == pytest.approx(0.1)
    for row in comparisons:
        assert row["n_outputs_per_condition"] == 16
        assert row["n_paired_cells"] == 8
        assert row["n_matched_profile_pairs"] == 2
        assert 0.0 <= row["bootstrap_p"] <= 1.0
    automatic = [
        row for row in comparisons if row["family"] == "automatic_screening"
    ]
    secondary = [
        row for row in comparisons if row["family"] == "secondary_descriptive"
    ]
    sensitivity = [
        row
        for row in comparisons
        if row["family"] == "automatic_in_level_sensitivity"
    ]
    assert len(automatic) == 4
    assert {row["metric"] for row in automatic} == {
        "same_cefr_counterfactual_selectivity"
    }
    assert all(row["adjustment"] == "holm" for row in automatic)
    assert all(
        row["bootstrap_p"] <= row["holm_adjusted_p"] <= 1.0
        for row in automatic
    )
    assert len(secondary) == 1
    assert secondary[0]["metric"] == "visible_target_recall"
    assert secondary[0]["adjustment"] == "none"
    assert secondary[0]["analysis_role"] == "descriptive"
    assert secondary[0]["holm_adjusted_p"] == ""
    assert len(sensitivity) == 1
    in_level = sensitivity[0]
    assert in_level["contrast"] == "full_kg_minus_target_list_in_level_lower_bound"
    assert in_level["first_condition"] == "full_kg"
    assert in_level["second_condition"] == "target_list"
    assert in_level["metric"] == "in_level_rate_lower_bound"
    assert in_level["analysis_role"] == "secondary"
    assert in_level["adjustment"] == "none"
    assert in_level["mean_difference_first_minus_second"] == pytest.approx(0.0)
    assert in_level["cluster_bootstrap_ci95_low"] == pytest.approx(0.0)
    assert in_level["cluster_bootstrap_ci95_high"] == pytest.approx(0.0)
    assert in_level["noninferiority_margin"] == -0.05
    assert in_level["sensitivity_status"] == "noninferior"
    assert in_level["holm_adjusted_p"] == ""
    assert len(automatic) == 4
    assert all(row["noninferiority_margin"] == "" for row in automatic)
    assert all(row["sensitivity_status"] == "" for row in automatic)


def test_automatic_in_level_sensitivity_does_not_pass_when_ci_crosses_margin():
    rows = synthetic_rows()
    for row in rows:
        if row["condition"] == "full_kg":
            row["in_level_rate_lower_bound"] = 0.7
        elif row["condition"] == "target_list":
            row["in_level_rate_lower_bound"] = 0.8

    comparisons = comparison_rows(rows, iterations=100, seed=91)
    sensitivity = next(
        row
        for row in comparisons
        if row["contrast"] == "full_kg_minus_target_list_in_level_lower_bound"
    )

    assert sensitivity["mean_difference_first_minus_second"] == pytest.approx(-0.1)
    assert sensitivity["cluster_bootstrap_ci95_low"] == pytest.approx(-0.1)
    assert sensitivity["cluster_bootstrap_ci95_high"] == pytest.approx(-0.1)
    assert sensitivity["noninferiority_margin"] == -0.05
    assert sensitivity["sensitivity_status"] == "not_established"


def test_automatic_in_level_sensitivity_requires_ci_to_exceed_margin():
    assert automatic_sensitivity_status(-0.05, -0.05) == "not_established"
    assert automatic_sensitivity_status(-0.050001, -0.05) == "not_established"
    assert automatic_sensitivity_status(-0.049999, -0.05) == "noninferior"


def test_v2_plotting_uses_derived_tables_and_keeps_visible_recall_separate(tmp_path):
    rows = synthetic_rows()
    summaries = summary_rows(rows, CONFIG, iterations=100, seed=31)
    comparisons = comparison_rows(rows, iterations=100, seed=32)
    cells = cell_rows(rows)
    summary_path = tmp_path / "summary.csv"
    comparisons_path = tmp_path / "comparisons.csv"
    cells_path = tmp_path / "cell_breakdown.csv"
    write_csv(summaries, summary_path)
    write_csv(comparisons, comparisons_path)
    write_csv(cells, cells_path)

    loaded_summaries, loaded_comparisons, loaded_cells = load_v2_tables(
        summary_path, comparisons_path, cells_path
    )
    visible_conditions = {
        row["condition"]
        for row in summary_metric_rows(loaded_summaries, "visible_target_recall")
    }
    assert visible_conditions == {"target_list", "full_kg", "wrong_profile"}
    primary_cs = comparison_metric_rows(
        loaded_comparisons,
        "same_cefr_counterfactual_selectivity",
        family="automatic_screening",
    )
    secondary_visible = comparison_metric_rows(
        loaded_comparisons,
        "visible_target_recall",
        family="secondary_descriptive",
    )
    assert len(primary_cs) == 4
    assert len(secondary_visible) == 1
    assert not comparison_metric_rows(
        loaded_comparisons,
        "visible_target_recall",
        family="automatic_screening",
    )

    cs_path = tmp_path / "cs.png"
    recall_path = tmp_path / "recall.png"
    plot_counterfactual_selectivity(
        loaded_summaries, loaded_comparisons, loaded_cells, cs_path
    )
    plot_frontier_recall(
        loaded_summaries, loaded_comparisons, loaded_cells, recall_path
    )

    assert cs_path.stat().st_size > 10_000
    assert recall_path.stat().st_size > 10_000
    assert mpimg.imread(cs_path).shape[1] > mpimg.imread(cs_path).shape[0]
    assert mpimg.imread(recall_path).shape[1] > mpimg.imread(recall_path).shape[0]
