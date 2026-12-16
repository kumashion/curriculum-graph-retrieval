"""Analyze the v2 personalization grid with clustered bootstrap intervals."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import yaml


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_SOURCE_FILES = ["experiments/analyze.py"]
PROTOCOL_SEED = 20260710
HUMAN_GUARDRAIL_NONINFERIORITY_MARGIN = -0.5
MODE_SELECTION_HUMAN_TARGET_RATE_MARGIN = -0.05
AUTOMATIC_IN_LEVEL_SENSITIVITY_MARGIN = -0.05

HUMAN_CS_METRIC = "human_same_cefr_counterfactual_selectivity"
HUMAN_TARGET_REALIZATION_METRIC = "human_correct_natural_target_realization"


def analysis_git_revision() -> str:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("cannot determine analysis Git revision") from error
    if not revision:
        raise RuntimeError("analysis Git revision is empty")
    return revision


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analysis_source_sha256s() -> dict[str, str]:
    return {
        relative: _file_sha256(ROOT / relative)
        for relative in ANALYSIS_SOURCE_FILES
    }

# This is the only confirmatory family.  Its inputs are adjudicated human
# decisions joined to the private annotation key; automatic matcher outputs
# remain secondary screening evidence.
CONFIRMATORY_CONTRASTS = [
    (
        "profile_prompt_minus_cefr_only",
        "profile_prompt",
        "cefr_only",
        HUMAN_CS_METRIC,
    ),
    (
        "target_list_minus_profile_prompt",
        "target_list",
        "profile_prompt",
        HUMAN_CS_METRIC,
    ),
    (
        "full_kg_minus_wrong_profile",
        "full_kg",
        "wrong_profile",
        HUMAN_CS_METRIC,
    ),
    (
        "full_kg_minus_target_list_human_correct_natural",
        "full_kg",
        "target_list",
        HUMAN_TARGET_REALIZATION_METRIC,
    ),
]

METRICS = [
    "same_cefr_counterfactual_selectivity",
    "intended_frontier_recall",
    "counterfactual_frontier_recall",
    "distinct_frontier_dose_per_100_content_tokens",
    "visible_target_recall",
    "visible_lex_cov",
    "visible_gram_cov",
    "in_level_rate_lower_bound",
    "in_level_rate_upper_bound",
    "above_level_violation_rate_lower_bound",
    "above_level_violation_rate_upper_bound",
    "in_level_strict",
    "in_level_freqbackstop",
    "oov_rate",
]

# Retained as an automatic-screening table for plotting/backward compatibility.
# These rows are explicitly secondary and are not the confirmatory family.
AUTOMATIC_SCREENING_CONTRASTS = [
    (
        "profile_prompt_minus_cefr_only",
        "profile_prompt",
        "cefr_only",
        "same_cefr_counterfactual_selectivity",
    ),
    (
        "target_list_minus_profile_prompt",
        "target_list",
        "profile_prompt",
        "same_cefr_counterfactual_selectivity",
    ),
    (
        "full_kg_minus_target_list",
        "full_kg",
        "target_list",
        "same_cefr_counterfactual_selectivity",
    ),
    (
        "full_kg_minus_wrong_profile",
        "full_kg",
        "wrong_profile",
        "same_cefr_counterfactual_selectivity",
    ),
]

# Backward-compatible symbol for downstream imports.  New code should use
# ``AUTOMATIC_SCREENING_CONTRASTS`` or ``CONFIRMATORY_CONTRASTS`` explicitly.
PRIMARY_CONTRASTS = AUTOMATIC_SCREENING_CONTRASTS

SECONDARY_CONTRASTS = [
    (
        "full_kg_minus_target_list_visible_target_recall",
        "full_kg",
        "target_list",
        "visible_target_recall",
    ),
]

AUTOMATIC_IN_LEVEL_SENSITIVITY_CONTRASTS = [
    (
        "full_kg_minus_target_list_in_level_lower_bound",
        "full_kg",
        "target_list",
        "in_level_rate_lower_bound",
    ),
]

BOUNDED_METRICS = {
    "same_cefr_counterfactual_selectivity": (-1.0, 1.0),
    "intended_frontier_recall": (0.0, 1.0),
    "counterfactual_frontier_recall": (0.0, 1.0),
    "visible_target_recall": (0.0, 1.0),
    "visible_lex_cov": (0.0, 1.0),
    "visible_gram_cov": (0.0, 1.0),
    "in_level_rate_lower_bound": (0.0, 1.0),
    "in_level_rate_upper_bound": (0.0, 1.0),
    "above_level_violation_rate_lower_bound": (0.0, 1.0),
    "above_level_violation_rate_upper_bound": (0.0, 1.0),
    "in_level_strict": (0.0, 1.0),
    "in_level_freqbackstop": (0.0, 1.0),
    "oov_rate": (0.0, 1.0),
}
VISIBLE_METRICS = {"visible_target_recall", "visible_lex_cov", "visible_gram_cov"}
CORE_METRICS = set(METRICS) - VISIBLE_METRICS
TARGET_BEARING_CONDITIONS = {"target_list", "full_kg", "wrong_profile"}
AUTOMATIC_RECALL_METRICS = {
    "intended_frontier_recall",
    "counterfactual_frontier_recall",
    "visible_target_recall",
    "visible_lex_cov",
    "visible_gram_cov",
}
AUTOMATIC_IN_LEVEL_METRICS = {
    "in_level_rate_lower_bound",
    "in_level_rate_upper_bound",
    "above_level_violation_rate_lower_bound",
    "above_level_violation_rate_upper_bound",
    "in_level_strict",
    "in_level_freqbackstop",
    "oov_rate",
}

ProfilePair = tuple[str, str]
BootstrapCell = tuple[ProfilePair, str, str]
PairedCellReplicates = dict[BootstrapCell, tuple[list[float], list[float]]]


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _float_or_none(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"metric value must be finite, got {value!r}")
    return parsed


def read_raw(path: Path) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            parsed: dict[str, Any] = dict(row)
            parsed["i"] = int(parsed["i"])
            for metric in METRICS:
                parsed[metric] = _float_or_none(parsed.get(metric))
            # A raw file is one experiment grid. Including experiment_id in
            # this key would let the same grid coordinate appear twice under
            # two experiment ids and silently double-weight the analysis.
            key = (
                parsed["profile"],
                parsed["scenario"],
                parsed["condition"],
                parsed["i"],
            )
            if key in seen:
                raise ValueError(f"duplicate raw row: {key}")
            seen.add(key)
            rows.append(parsed)
    return rows


def matched_profile_pairs(rows: Iterable[dict[str, Any]]) -> dict[str, ProfilePair]:
    """Return each profile's canonical matched pair and validate reciprocity."""

    counterpart_by_profile: dict[str, str] = {}
    for row in rows:
        profile = str(row.get("profile") or "")
        counterpart = str(row.get("counterfactual_profile") or "")
        if not profile or not counterpart or profile == counterpart:
            raise ValueError(
                "v2 rows require distinct profile and counterfactual_profile values"
            )
        previous = counterpart_by_profile.setdefault(profile, counterpart)
        if previous != counterpart:
            raise ValueError(
                f"profile {profile} has inconsistent counterfactual profiles: "
                f"{previous} and {counterpart}"
            )

    for profile, counterpart in counterpart_by_profile.items():
        if counterpart_by_profile.get(counterpart) != profile:
            raise ValueError(
                f"counterfactual profile mapping is not reciprocal: "
                f"{profile}->{counterpart}"
            )
    return {
        profile: tuple(sorted((profile, counterpart)))
        for profile, counterpart in counterpart_by_profile.items()
    }


def validate_grid(rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    expected_experiment_id = str(config["experiment_id"])
    observed_experiment_ids = {str(row.get("experiment_id") or "") for row in rows}
    if observed_experiment_ids != {expected_experiment_id}:
        raise ValueError(
            f"experiment_id mismatch: expected={expected_experiment_id!r} "
            f"observed={sorted(observed_experiment_ids)!r}"
        )

    expected = {
        (profile, scenario, condition, index)
        for profile in config["profiles"]
        for scenario in config["scenarios"]
        for condition in config["conditions"]
        for index in range(int(config["n_per_cell"]))
    }
    observed = {
        (row["profile"], row["scenario"], row["condition"], row["i"])
        for row in rows
    }
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing or extra:
        raise ValueError(
            f"grid mismatch: missing={len(missing)} extra={len(extra)}; "
            f"first_missing={missing[:3]} first_extra={extra[:3]}"
        )

    pair_by_profile = matched_profile_pairs(rows)
    if set(pair_by_profile) != set(config["profiles"]):
        raise ValueError(
            "matched profile mapping does not cover exactly the configured profiles"
        )

    levels_by_profile: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        target_cefr = str(row.get("target_cefr") or "")
        levels_by_profile[row["profile"]].add(target_cefr)
        missing_core = sorted(
            metric for metric in CORE_METRICS if row.get(metric) is None
        )
        if missing_core:
            raise ValueError(
                f"v2 row is missing core metrics for {row['profile']}/"
                f"{row['scenario']}/{row['condition']}/{row['i']}: {missing_core}"
            )
        missing_visible = sorted(
            metric for metric in VISIBLE_METRICS if row.get(metric) is None
        )
        if row["condition"] in TARGET_BEARING_CONDITIONS and missing_visible:
            raise ValueError(
                f"target-bearing condition {row['condition']} is missing "
                f"visible metrics: {missing_visible}"
            )
        if row["condition"] not in TARGET_BEARING_CONDITIONS and any(
            row.get(metric) is not None for metric in VISIBLE_METRICS
        ):
            raise ValueError(
                f"condition {row['condition']} must not carry prompt-visible metrics"
            )
        for metric in METRICS:
            value = row.get(metric)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"metric {metric} must be finite: {value}")
        for metric, (lower, upper) in BOUNDED_METRICS.items():
            value = row.get(metric)
            if value is not None and not lower <= float(value) <= upper:
                raise ValueError(
                    f"metric {metric} outside [{lower}, {upper}]: {value}"
                )
        dose = row.get("distinct_frontier_dose_per_100_content_tokens")
        if dose is not None and float(dose) < 0:
            raise ValueError("frontier dose must be non-negative")
        for lower_name, upper_name in (
            ("in_level_rate_lower_bound", "in_level_rate_upper_bound"),
            (
                "above_level_violation_rate_lower_bound",
                "above_level_violation_rate_upper_bound",
            ),
        ):
            lower_value = row.get(lower_name)
            upper_value = row.get(upper_name)
            if (
                lower_value is not None
                and upper_value is not None
                and float(lower_value) > float(upper_value)
            ):
                raise ValueError(f"metric bounds are reversed: {lower_name}/{upper_name}")

    if any(len(levels) != 1 or "" in levels for levels in levels_by_profile.values()):
        raise ValueError("each profile must have exactly one non-empty target_cefr")
    for profile, pair in pair_by_profile.items():
        counterpart = pair[0] if pair[1] == profile else pair[1]
        if levels_by_profile[profile] != levels_by_profile[counterpart]:
            raise ValueError(
                f"matched profiles {profile}/{counterpart} must share target_cefr"
            )


def percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile requires values")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _values(rows: Iterable[dict[str, Any]], metric: str) -> list[float]:
    return [float(row[metric]) for row in rows if row.get(metric) is not None]


def _bootstrap_dimensions(
    by_cell: dict[BootstrapCell, Any],
) -> tuple[list[ProfilePair], list[str], dict[ProfilePair, set[str]]]:
    """Validate a complete matched-pair × profile × scenario cell layout."""

    pairs = sorted({pair for pair, _, _ in by_cell})
    scenarios = sorted({scenario for _, _, scenario in by_cell})
    profiles_by_pair: dict[ProfilePair, set[str]] = defaultdict(set)
    for pair, profile, _ in by_cell:
        profiles_by_pair[pair].add(profile)
    incomplete_pairs = [
        pair for pair in pairs if profiles_by_pair[pair] != set(pair)
    ]
    if incomplete_pairs:
        raise ValueError(
            f"metric is missing a member of matched profile pairs: {incomplete_pairs}"
        )
    missing_cells = [
        (pair, profile, scenario)
        for pair in pairs
        for profile in sorted(profiles_by_pair[pair])
        for scenario in scenarios
        if (pair, profile, scenario) not in by_cell
    ]
    if missing_cells:
        raise ValueError(
            "hierarchical bootstrap requires every matched profile/scenario cell; "
            f"first_missing={missing_cells[:3]}"
        )
    return pairs, scenarios, profiles_by_pair


def _hierarchical_bootstrap(
    by_cell: dict[BootstrapCell, list[float]],
    *,
    iterations: int,
    seed: int,
) -> list[float]:
    """Resample matched profile pairs, scenarios, then cell replications."""

    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    if not by_cell:
        return []

    pairs, scenarios, profiles_by_pair = _bootstrap_dimensions(by_cell)
    empty_cells = [key for key, members in by_cell.items() if not members]
    if empty_cells:
        raise ValueError(
            "hierarchical bootstrap requires non-empty cell values; "
            f"first_empty={empty_cells[:3]}"
        )

    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        sampled_pairs = rng.choices(pairs, k=len(pairs))
        sampled_scenarios = rng.choices(scenarios, k=len(scenarios))
        draw = []
        for pair in sampled_pairs:
            # Keep both members together: sampling profiles independently
            # destroys the controlled same-CEFR matched-pair design.
            for profile in sorted(profiles_by_pair[pair]):
                for scenario in sampled_scenarios:
                    members = by_cell[(pair, profile, scenario)]
                    draw.extend(rng.choices(members, k=len(members)))
        estimates.append(mean(draw))
    return estimates


def clustered_condition_bootstrap(
    rows: list[dict[str, Any]],
    condition: str,
    metric: str,
    *,
    iterations: int,
    seed: int,
) -> list[float]:
    pair_by_profile = matched_profile_pairs(rows)
    by_cell: dict[BootstrapCell, list[float]] = defaultdict(list)
    for row in rows:
        if row["condition"] == condition and row.get(metric) is not None:
            profile = row["profile"]
            key = (pair_by_profile[profile], profile, row["scenario"])
            by_cell[key].append(float(row[metric]))
    return _hierarchical_bootstrap(by_cell, iterations=iterations, seed=seed)


def paired_rows(
    rows: list[dict[str, Any]],
    first: str,
    second: str,
    metric: str,
) -> PairedCellReplicates:
    """Pair conditions at cell level without pairing independent replicate ids."""

    pair_by_profile = matched_profile_pairs(rows)
    table: dict[BootstrapCell, dict[str, list[float]]] = {}
    for row in rows:
        if row["condition"] not in {first, second}:
            continue
        profile = row["profile"]
        key = (pair_by_profile[profile], profile, row["scenario"])
        cell = table.setdefault(key, {first: [], second: []})
        if row.get(metric) is not None:
            cell[row["condition"]].append(float(row[metric]))

    paired_cells: PairedCellReplicates = {}
    for key, cell in table.items():
        first_values = cell[first]
        second_values = cell[second]
        if not first_values or not second_values:
            raise ValueError(
                f"incomplete cell-level metric {metric} for {key[1]}/{key[2]}: "
                f"expected non-empty {first} and {second} replicates"
            )
        if len(first_values) != len(second_values):
            raise ValueError(
                f"unequal replicate counts for {metric} in {key[1]}/{key[2]}: "
                f"{first}={len(first_values)} {second}={len(second_values)}"
            )
        paired_cells[key] = (first_values, second_values)
    _bootstrap_dimensions(paired_cells)
    return paired_cells


def clustered_difference_bootstrap(
    paired_cells: PairedCellReplicates,
    *,
    iterations: int,
    seed: int,
) -> list[float]:
    """Bootstrap cell contrasts with independent replicate resampling by condition."""

    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    if not paired_cells:
        return []
    pairs, scenarios, profiles_by_pair = _bootstrap_dimensions(paired_cells)

    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        sampled_pairs = rng.choices(pairs, k=len(pairs))
        sampled_scenarios = rng.choices(scenarios, k=len(scenarios))
        cell_differences = []
        for pair in sampled_pairs:
            for profile in sorted(profiles_by_pair[pair]):
                for scenario in sampled_scenarios:
                    first_values, second_values = paired_cells[
                        (pair, profile, scenario)
                    ]
                    # Replicate indices are labels, not shared random draws.
                    # Resample the two conditions independently within cell.
                    first_draw = rng.choices(first_values, k=len(first_values))
                    second_draw = rng.choices(second_values, k=len(second_values))
                    cell_differences.append(mean(first_draw) - mean(second_draw))
        estimates.append(mean(cell_differences))
    return estimates


def bootstrap_p_two_sided(estimates: list[float], observed: float) -> float:
    """Two-sided p-value from a bootstrap distribution recentered at the null."""

    if not estimates:
        return 1.0
    extreme = sum(abs(value - observed) >= abs(observed) for value in estimates)
    return (extreme + 1) / (len(estimates) + 1)


def holm_adjust(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(enumerate(rows), key=lambda item: item[1]["bootstrap_p"])
    running = 0.0
    total = len(rows)
    adjusted: dict[int, float] = {}
    for rank, (original_index, row) in enumerate(ordered):
        candidate = min(1.0, (total - rank) * float(row["bootstrap_p"]))
        running = max(running, candidate)
        adjusted[original_index] = running
    for index, row in enumerate(rows):
        row["holm_adjusted_p"] = adjusted[index]


def automatic_sensitivity_status(ci_low: float, margin: float) -> str:
    """Classify a secondary automatic non-inferiority sensitivity check."""

    return "noninferior" if float(ci_low) > float(margin) else "not_established"


def summary_rows(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    summaries = []
    pair_by_profile = matched_profile_pairs(rows)
    for condition in config["conditions"]:
        condition_rows = [row for row in rows if row["condition"] == condition]
        for metric in METRICS:
            metric_rows = [row for row in condition_rows if row.get(metric) is not None]
            values = _values(metric_rows, metric)
            if not values:
                continue
            estimates = clustered_condition_bootstrap(
                rows,
                condition,
                metric,
                iterations=iterations,
                seed=seed + len(summaries),
            )
            summaries.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "confirmatory": False,
                    "analysis_role": "secondary",
                    "metric_family": (
                        "automatic_recall"
                        if metric in AUTOMATIC_RECALL_METRICS
                        else "automatic_in_level_guardrail"
                        if metric in AUTOMATIC_IN_LEVEL_METRICS
                        else "automatic_screening"
                    ),
                    "mean": mean(values),
                    "cluster_bootstrap_ci95_low": percentile(estimates, 0.025),
                    "cluster_bootstrap_ci95_high": percentile(estimates, 0.975),
                    "n_outputs": len(values),
                    "n_profile_scenario_cells": len(
                        {(row["profile"], row["scenario"]) for row in metric_rows}
                    ),
                    "n_matched_profile_pairs": len(
                        {pair_by_profile[row["profile"]] for row in metric_rows}
                    ),
                    "bootstrap_resampling_units": (
                        "matched_profile_pair,scenario,replication"
                    ),
                }
            )
    return summaries


def comparison_rows(
    rows: list[dict[str, Any]],
    *,
    iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    comparisons = []
    contrast_offset = 0
    families = [
        (
            "automatic_screening",
            "holm",
            "secondary",
            AUTOMATIC_SCREENING_CONTRASTS,
        ),
        ("secondary_descriptive", "none", "descriptive", SECONDARY_CONTRASTS),
        (
            "automatic_in_level_sensitivity",
            "none",
            "secondary",
            AUTOMATIC_IN_LEVEL_SENSITIVITY_CONTRASTS,
        ),
    ]
    for family, adjustment, analysis_role, contrasts in families:
        for name, first, second, metric in contrasts:
            paired_cells = paired_rows(rows, first, second, metric)
            cell_differences = [
                mean(first_values) - mean(second_values)
                for first_values, second_values in paired_cells.values()
            ]
            if not cell_differences:
                continue
            estimates = clustered_difference_bootstrap(
                paired_cells,
                iterations=iterations,
                seed=seed + contrast_offset,
            )
            contrast_offset += 1
            observed_difference = mean(cell_differences)
            first_output_count = sum(
                len(first_values) for first_values, _ in paired_cells.values()
            )
            second_output_count = sum(
                len(second_values) for _, second_values in paired_cells.values()
            )
            if first_output_count != second_output_count:
                raise ValueError(
                    f"contrast {name} has unequal total output counts: "
                    f"{first}={first_output_count} {second}={second_output_count}"
                )
            comparisons.append(
                {
                    "contrast": name,
                    "confirmatory": False,
                    "family": family,
                    "adjustment": adjustment,
                    "analysis_role": analysis_role,
                    "first_condition": first,
                    "second_condition": second,
                    "metric": metric,
                    "mean_difference_first_minus_second": observed_difference,
                    "cluster_bootstrap_ci95_low": percentile(estimates, 0.025),
                    "cluster_bootstrap_ci95_high": percentile(estimates, 0.975),
                    "bootstrap_p": bootstrap_p_two_sided(
                        estimates, observed_difference
                    ),
                    "n_outputs_per_condition": first_output_count,
                    "n_paired_cells": len(paired_cells),
                    "n_matched_profile_pairs": len(
                        {pair for pair, _, _ in paired_cells}
                    ),
                    "bootstrap_resampling_units": (
                        "matched_profile_pair,scenario,"
                        "independent_condition_replicates"
                    ),
                    "comparison_pairing_unit": "profile,scenario cell",
                    "bootstrap_p_method": (
                        "two-sided centered hierarchical bootstrap"
                    ),
                    "noninferiority_margin": (
                        AUTOMATIC_IN_LEVEL_SENSITIVITY_MARGIN
                        if family == "automatic_in_level_sensitivity"
                        else ""
                    ),
                    "sensitivity_status": (
                        automatic_sensitivity_status(
                            percentile(estimates, 0.025),
                            AUTOMATIC_IN_LEVEL_SENSITIVITY_MARGIN,
                        )
                        if family == "automatic_in_level_sensitivity"
                        else ""
                    ),
                }
            )

    primary_rows = [
        row for row in comparisons if row["family"] == "automatic_screening"
    ]
    holm_adjust(primary_rows)
    for row in comparisons:
        if row["family"] != "automatic_screening":
            row["holm_adjusted_p"] = ""
    return comparisons


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header: {path}")
        return [dict(row) for row in reader]


def _required_binary(row: dict[str, str], field: str) -> int:
    """Read one adjudicated binary field without falling back past blanks."""

    aliases = (f"adjudicated_{field}", f"final_{field}", field)
    selected = next((alias for alias in aliases if alias in row), None)
    if selected is None:
        raise ValueError(f"adjudicated target table is missing {field}")
    value = str(row.get(selected) or "").strip()
    if value not in {"0", "1"}:
        raise ValueError(
            f"{selected} must be an adjudicated binary 0/1 value, got {value!r}"
        )
    return int(value)


def human_outcome_rows(
    adjudicated_targets_path: Path,
    annotation_key_path: Path,
) -> list[dict[str, Any]]:
    """Derive output-level human CS and correct-natural target realization.

    The adjudicated target table stays blinded; the private key supplies the
    experimental coordinate and intended/counterfactual target roles only at
    analysis time.
    """

    target_rows = _read_csv_dicts(adjudicated_targets_path)
    key_rows = _read_csv_dicts(annotation_key_path)
    if not target_rows or not key_rows:
        raise ValueError("human analysis requires non-empty target and key tables")

    key_by_target: dict[str, dict[str, str]] = {}
    for row in key_rows:
        target_annotation_id = str(row.get("target_annotation_id") or "")
        if not target_annotation_id:
            raise ValueError("annotation key contains an empty target_annotation_id")
        if target_annotation_id in key_by_target:
            raise ValueError(
                f"duplicate target_annotation_id in annotation key: "
                f"{target_annotation_id}"
            )
        key_by_target[target_annotation_id] = row

    target_by_id: dict[str, dict[str, str]] = {}
    for row in target_rows:
        target_annotation_id = str(row.get("target_annotation_id") or "")
        if not target_annotation_id:
            raise ValueError(
                "adjudicated target table contains an empty target_annotation_id"
            )
        if target_annotation_id in target_by_id:
            raise ValueError(
                f"duplicate adjudicated target row: {target_annotation_id}"
            )
        target_by_id[target_annotation_id] = row

    if set(target_by_id) != set(key_by_target):
        missing_decisions = sorted(set(key_by_target) - set(target_by_id))
        missing_keys = sorted(set(target_by_id) - set(key_by_target))
        raise ValueError(
            "adjudicated targets and annotation key do not match exactly: "
            f"missing_decisions={missing_decisions[:3]} "
            f"missing_keys={missing_keys[:3]}"
        )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    coordinates: dict[str, tuple[str, str, str, str, int]] = {}
    for target_annotation_id in sorted(target_by_id):
        decision = target_by_id[target_annotation_id]
        key = key_by_target[target_annotation_id]
        annotation_id = str(key.get("annotation_id") or "")
        if not annotation_id or decision.get("annotation_id") != annotation_id:
            raise ValueError(
                f"annotation_id mismatch for target {target_annotation_id}"
            )
        if decision.get("target_id") and decision.get("target_id") != key.get(
            "target_id"
        ):
            raise ValueError(f"target_id mismatch for {target_annotation_id}")

        profile = str(key.get("profile") or "")
        counterfactual_profile = str(key.get("counterfactual_profile") or "")
        condition = str(key.get("condition") or "")
        scenario = str(key.get("scenario") or "")
        try:
            index = int(str(key.get("index") or ""))
        except ValueError as exc:
            raise ValueError(
                f"annotation key has an invalid index for {target_annotation_id}"
            ) from exc
        coordinate = (profile, counterfactual_profile, scenario, condition, index)
        previous = coordinates.setdefault(annotation_id, coordinate)
        if previous != coordinate:
            raise ValueError(
                f"annotation {annotation_id} maps to multiple experiment coordinates"
            )

        roles: dict[str, int] = {}
        for role in ("intended_role", "counterfactual_role", "visible_role"):
            raw_role = str(key.get(role) or "")
            if raw_role not in {"0", "1"}:
                raise ValueError(
                    f"annotation key {target_annotation_id}/{role} must be 0 or 1"
                )
            roles[role] = int(raw_role)
        if roles["intended_role"] and roles["counterfactual_role"]:
            raise ValueError(
                f"target {target_annotation_id} cannot belong to both matched frontiers"
            )

        realized = _required_binary(decision, "realized")
        correct = _required_binary(decision, "correct")
        natural = _required_binary(decision, "natural")
        grouped[annotation_id].append(
            {
                **roles,
                "human_correct_natural": int(realized and correct and natural),
            }
        )

    outcomes: list[dict[str, Any]] = []
    seen_cells: set[tuple[str, str, str]] = set()
    for annotation_id in sorted(grouped):
        profile, counterfactual_profile, scenario, condition, index = coordinates[
            annotation_id
        ]
        decisions = grouped[annotation_id]
        intended = [
            row["human_correct_natural"]
            for row in decisions
            if row["intended_role"]
        ]
        counterfactual = [
            row["human_correct_natural"]
            for row in decisions
            if row["counterfactual_role"]
        ]
        if not intended or not counterfactual:
            raise ValueError(
                f"annotation {annotation_id} must include both matched frontiers"
            )
        if condition in {"target_list", "full_kg"} and any(
            row["visible_role"] != row["intended_role"] for row in decisions
        ):
            raise ValueError(
                f"{condition} annotation {annotation_id} must expose the intended frontier"
            )
        cell = (profile, scenario, condition)
        if cell in seen_cells:
            raise ValueError(
                "confirmatory human sample must contain one output per "
                f"profile/scenario/condition cell; duplicate={cell}"
            )
        seen_cells.add(cell)

        intended_recall = mean(intended)
        counterfactual_recall = mean(counterfactual)
        outcomes.append(
            {
                "annotation_id": annotation_id,
                "profile": profile,
                "counterfactual_profile": counterfactual_profile,
                "scenario": scenario,
                "condition": condition,
                "i": index,
                "human_intended_frontier_recall": intended_recall,
                "human_counterfactual_frontier_recall": counterfactual_recall,
                HUMAN_CS_METRIC: intended_recall - counterfactual_recall,
                HUMAN_TARGET_REALIZATION_METRIC: intended_recall,
                "n_intended_targets": len(intended),
                "n_counterfactual_targets": len(counterfactual),
            }
        )
    matched_profile_pairs(outcomes)
    return outcomes


def confirmatory_comparison_rows(
    human_rows: list[dict[str, Any]],
    *,
    iterations: int,
    seed: int = PROTOCOL_SEED,
) -> list[dict[str, Any]]:
    """Compute the predeclared four-test adjudicated-human family."""

    comparisons: list[dict[str, Any]] = []
    for contrast_offset, (name, first, second, metric) in enumerate(
        CONFIRMATORY_CONTRASTS
    ):
        paired_cells = paired_rows(human_rows, first, second, metric)
        cell_differences = [
            mean(first_values) - mean(second_values)
            for first_values, second_values in paired_cells.values()
        ]
        estimates = clustered_difference_bootstrap(
            paired_cells,
            iterations=iterations,
            seed=seed + contrast_offset,
        )
        observed_difference = mean(cell_differences)
        first_output_count = sum(
            len(first_values) for first_values, _ in paired_cells.values()
        )
        second_output_count = sum(
            len(second_values) for _, second_values in paired_cells.values()
        )
        if first_output_count != second_output_count:
            raise ValueError(
                f"confirmatory contrast {name} has unequal output counts"
            )
        comparisons.append(
            {
                "contrast": name,
                "confirmatory": True,
                "family": "confirmatory_human",
                "adjustment": "holm",
                "analysis_role": "confirmatory",
                "first_condition": first,
                "second_condition": second,
                "metric": metric,
                "mean_difference_first_minus_second": observed_difference,
                "cluster_bootstrap_ci95_low": percentile(estimates, 0.025),
                "cluster_bootstrap_ci95_high": percentile(estimates, 0.975),
                "bootstrap_p": bootstrap_p_two_sided(
                    estimates, observed_difference
                ),
                "n_outputs_per_condition": first_output_count,
                "n_paired_cells": len(paired_cells),
                "n_matched_profile_pairs": len(
                    {pair for pair, _, _ in paired_cells}
                ),
                "bootstrap_resampling_units": "matched_profile_pair,scenario",
                "comparison_pairing_unit": "profile,scenario cell",
                "bootstrap_p_method": (
                    "two-sided centered hierarchical bootstrap"
                ),
                "protocol_seed": seed,
            }
        )
    holm_adjust(comparisons)
    return comparisons


def protocol_registry() -> dict[str, Any]:
    """Machine-readable copy of the frozen analysis thresholds and gates."""

    return {
        "schema_version": 1,
        "analysis_git_revision": analysis_git_revision(),
        "analysis_source_sha256": analysis_source_sha256s(),
        "seed": PROTOCOL_SEED,
        "confirmatory_contrasts": [
            {
                "name": name,
                "first_condition": first,
                "second_condition": second,
                "metric": metric,
            }
            for name, first, second, metric in CONFIRMATORY_CONTRASTS
        ],
        "confirmatory_adjustment": "Holm across four adjudicated-human tests",
        "automatic_metrics_role": "secondary",
        "automatic_in_level_lower_bound_sensitivity_contrast": {
            "name": AUTOMATIC_IN_LEVEL_SENSITIVITY_CONTRASTS[0][0],
            "first_condition": AUTOMATIC_IN_LEVEL_SENSITIVITY_CONTRASTS[0][1],
            "second_condition": AUTOMATIC_IN_LEVEL_SENSITIVITY_CONTRASTS[0][2],
            "metric": AUTOMATIC_IN_LEVEL_SENSITIVITY_CONTRASTS[0][3],
            "family": "automatic_in_level_sensitivity",
            "analysis_role": "secondary",
            "adjustment": "none",
        },
        "human_guardrail_noninferiority_margin_points": (
            HUMAN_GUARDRAIL_NONINFERIORITY_MARGIN
        ),
        "mode_selection_human_correct_natural_rate_margin": (
            MODE_SELECTION_HUMAN_TARGET_RATE_MARGIN
        ),
        "automatic_in_level_lower_bound_sensitivity_margin": (
            AUTOMATIC_IN_LEVEL_SENSITIVITY_MARGIN
        ),
        "gates": [
            "mode_selection_locked",
            "frontier_review_generation_ready",
            "pilot_complete_and_approved",
            "full_run_complete_then_frozen",
        ],
    }


def cell_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["profile"], row["scenario"], row["condition"])].append(row)
    result = []
    for (profile, scenario, condition), members in sorted(grouped.items()):
        item: dict[str, Any] = {
            "profile": profile,
            "scenario": scenario,
            "condition": condition,
            "n": len(members),
        }
        for metric in METRICS:
            values = _values(members, metric)
            item[metric] = mean(values) if values else ""
        result.append(item)
    return result


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"cannot write an empty analysis table: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def print_rows(title: str, rows: list[dict[str, Any]], columns: list[str]) -> None:
    print(title)
    print("\t".join(columns))
    for row in rows:
        print(
            "\t".join(
                f"{row[column]:.4f}" if isinstance(row[column], float) else str(row[column])
                for column in columns
            )
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config.yaml"))
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=PROTOCOL_SEED)
    parser.add_argument(
        "--human-target-decisions",
        "--adjudicated-targets",
        dest="human_target_decisions",
        default=None,
    )
    parser.add_argument("--annotation-key", default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    raw_path = ROOT / config.get("results_raw", "results/raw.csv")
    output_dir = raw_path.parent
    raw_rows = read_raw(raw_path)
    validate_grid(raw_rows, config)
    summaries = summary_rows(
        raw_rows,
        config,
        iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    comparisons = comparison_rows(
        raw_rows,
        iterations=args.bootstrap_iterations,
        seed=args.seed + 1000,
    )
    cells = cell_rows(raw_rows)
    write_csv(summaries, output_dir / "summary.csv")
    write_csv(comparisons, output_dir / "comparisons.csv")
    write_csv(cells, output_dir / "cell_breakdown.csv")
    write_json(protocol_registry(), output_dir / "analysis_protocol.json")

    human_target_decisions = (
        Path(args.human_target_decisions)
        if args.human_target_decisions
        else output_dir / "human_results" / "target_decisions.csv"
    )
    annotation_key = (
        Path(args.annotation_key)
        if args.annotation_key
        else output_dir / "annotations" / "private" / "annotation_key.csv"
    )
    if human_target_decisions.exists() != annotation_key.exists():
        raise FileNotFoundError(
            "human confirmatory cross-check requires both final target decisions "
            f"and the private annotation key: {human_target_decisions}, "
            f"{annotation_key}"
        )
    if human_target_decisions.exists():
        human_rows = human_outcome_rows(human_target_decisions, annotation_key)
        confirmatory_rows = confirmatory_comparison_rows(
            human_rows,
            iterations=args.bootstrap_iterations,
            seed=args.seed,
        )
        write_csv(human_rows, output_dir / "human_outcomes.csv")
        write_csv(
            confirmatory_rows,
            output_dir / "confirmatory_comparisons.csv",
        )

    print_rows(
        "Condition summaries with clustered bootstrap intervals",
        [
            row
            for row in summaries
            if row["metric"]
            in {
                "same_cefr_counterfactual_selectivity",
                "visible_target_recall",
                "in_level_rate_lower_bound",
            }
        ],
        [
            "condition",
            "metric",
            "mean",
            "cluster_bootstrap_ci95_low",
            "cluster_bootstrap_ci95_high",
        ],
    )
    print_rows(
        "Secondary automatic-screening contrasts",
        comparisons,
        [
            "contrast",
            "family",
            "adjustment",
            "metric",
            "mean_difference_first_minus_second",
            "cluster_bootstrap_ci95_low",
            "cluster_bootstrap_ci95_high",
            "holm_adjusted_p",
        ],
    )
    if human_target_decisions.exists():
        print_rows(
            "Confirmatory adjudicated-human Holm family",
            confirmatory_rows,
            [
                "contrast",
                "metric",
                "mean_difference_first_minus_second",
                "cluster_bootstrap_ci95_low",
                "cluster_bootstrap_ci95_high",
                "holm_adjusted_p",
            ],
        )
    print(f"Wrote analysis tables to {output_dir}")


if __name__ == "__main__":
    main()
