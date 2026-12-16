"""Render honest v2 personalization figures from analyzed CSV tables only."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Iterable

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
CONDITION_ORDER = [
    "cefr_only",
    "profile_prompt",
    "target_list",
    "full_kg",
    "wrong_profile",
]
CONDITION_LABELS = {
    "cefr_only": "CEFR only",
    "profile_prompt": "Profile prompt",
    "target_list": "Target list",
    "full_kg": "Full KG",
    "wrong_profile": "Wrong-profile KG",
}
CONTRAST_ORDER = [
    "profile_prompt_minus_cefr_only",
    "target_list_minus_profile_prompt",
    "full_kg_minus_target_list",
    "full_kg_minus_wrong_profile",
    "full_kg_minus_target_list_visible_target_recall",
]
CONTRAST_LABELS = {
    "profile_prompt_minus_cefr_only": "Profile prompt − CEFR only",
    "target_list_minus_profile_prompt": "Target list − profile prompt",
    "full_kg_minus_target_list": "Full KG − target list",
    "full_kg_minus_wrong_profile": "Full KG − wrong-profile KG",
    "full_kg_minus_target_list_visible_target_recall": (
        "Full KG − target list"
    ),
}
CI_LOW = "cluster_bootstrap_ci95_low"
CI_HIGH = "cluster_bootstrap_ci95_high"
BLUE = "#2F6F9F"
INK = "#24303A"
CELL_EDGE = "#8996A3"
GRID = "#DCE2E7"


def read_table(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"analysis table not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"analysis table is empty: {path}")
    return rows


def _require_columns(
    rows: list[dict[str, Any]], required: Iterable[str], table_name: str
) -> None:
    missing = sorted(set(required) - set(rows[0]))
    if missing:
        raise ValueError(f"{table_name} missing required columns: {missing}")


def load_v2_tables(
    summary_path: Path,
    comparisons_path: Path,
    cell_breakdown_path: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Load and schema-check the three derived v2 analysis tables."""

    summaries = read_table(summary_path)
    comparisons = read_table(comparisons_path)
    cells = read_table(cell_breakdown_path)
    _require_columns(
        summaries,
        {"condition", "metric", "mean", CI_LOW, CI_HIGH, "n_outputs"},
        "summary.csv",
    )
    _require_columns(
        comparisons,
        {
            "contrast",
            "family",
            "adjustment",
            "analysis_role",
            "metric",
            "mean_difference_first_minus_second",
            CI_LOW,
            CI_HIGH,
            "n_outputs_per_condition",
            "n_paired_cells",
        },
        "comparisons.csv",
    )
    _require_columns(
        cells,
        {"profile", "scenario", "condition", "n"},
        "cell_breakdown.csv",
    )
    return summaries, comparisons, cells


def _number(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    if value is None or value == "":
        raise ValueError(f"missing numeric value for {key}")
    return float(value)


def _ordered_values(values: set[str], preferred_order: list[str]) -> list[str]:
    return [value for value in preferred_order if value in values] + sorted(
        values - set(preferred_order)
    )


def summary_metric_rows(
    summaries: list[dict[str, Any]], metric: str
) -> list[dict[str, Any]]:
    """Select one unique summary row per condition in stable v2 order."""

    selected = [row for row in summaries if row.get("metric") == metric]
    by_condition: dict[str, dict[str, Any]] = {}
    for row in selected:
        condition = str(row["condition"])
        if condition in by_condition:
            raise ValueError(f"duplicate summary row for {condition}/{metric}")
        by_condition[condition] = row
    return [
        by_condition[condition]
        for condition in _ordered_values(set(by_condition), CONDITION_ORDER)
    ]


def comparison_metric_rows(
    comparisons: list[dict[str, Any]],
    metric: str,
    *,
    family: str | None = None,
) -> list[dict[str, Any]]:
    """Select one unique comparison row per contrast in stable v2 order."""

    selected = [
        row
        for row in comparisons
        if row.get("metric") == metric
        and (family is None or row.get("family") == family)
    ]
    by_contrast: dict[str, dict[str, Any]] = {}
    for row in selected:
        contrast = str(row["contrast"])
        if contrast in by_contrast:
            raise ValueError(f"duplicate comparison row for {contrast}/{metric}")
        by_contrast[contrast] = row
    return [
        by_contrast[contrast]
        for contrast in _ordered_values(set(by_contrast), CONTRAST_ORDER)
    ]


def _cell_values(
    cells: list[dict[str, Any]], condition: str, metric: str
) -> list[float]:
    values = []
    for row in cells:
        if row.get("condition") != condition:
            continue
        value = row.get(metric)
        if value is not None and value != "":
            values.append(float(value))
    return values


def _jitter(center: float, count: int, width: float = 0.24) -> list[float]:
    if count <= 1:
        return [center] * count
    return [center - width / 2 + width * index / (count - 1) for index in range(count)]


def _style_axis(ax: Any) -> None:
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AAB4BD")
    ax.tick_params(colors=INK, labelsize=10.5)


def _validate_plotted_values(
    values: Iterable[float], limits: tuple[float, float], context: str
) -> None:
    outside = [value for value in values if not limits[0] <= value <= limits[1]]
    if outside:
        raise ValueError(
            f"{context} contains values outside plotted range {limits}: {outside[:3]}"
        )


def _plot_condition_intervals(
    ax: Any,
    summaries: list[dict[str, Any]],
    cells: list[dict[str, Any]],
    metric: str,
    *,
    title: str,
    x_label: str,
    x_limits: tuple[float, float],
    zero_reference: bool,
) -> None:
    if not summaries:
        raise ValueError(f"no summary rows for metric {metric}")
    positions = list(range(len(summaries)))
    labels = []
    for position, row in zip(positions, summaries):
        condition = str(row["condition"])
        values = _cell_values(cells, condition, metric)
        if values:
            ax.scatter(
                values,
                _jitter(position, len(values)),
                marker="o",
                s=24,
                facecolors="none",
                edgecolors=CELL_EDGE,
                linewidths=0.8,
                alpha=0.75,
                zorder=2,
            )
        low = _number(row, CI_LOW)
        high = _number(row, CI_HIGH)
        estimate = _number(row, "mean")
        if low > high:
            raise ValueError(f"reversed confidence interval for {condition}/{metric}")
        _validate_plotted_values(
            [*values, low, high, estimate], x_limits, f"{condition}/{metric}"
        )
        ax.hlines(position, low, high, color=BLUE, linewidth=3, zorder=3)
        ax.scatter(
            [estimate],
            [position],
            marker="D",
            s=48,
            color=INK,
            edgecolors="white",
            linewidths=0.7,
            zorder=4,
        )
        labels.append(CONDITION_LABELS.get(condition, condition))
    if zero_reference:
        ax.axvline(0, color="#6E7881", linewidth=1.1, linestyle="--", zorder=1)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(*x_limits)
    ax.set_xlabel(x_label, color=INK, fontsize=10.5)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    _style_axis(ax)


def _plot_contrast_intervals(
    ax: Any, comparisons: list[dict[str, Any]]
) -> None:
    if not comparisons:
        raise ValueError("no same-CEFR counterfactual-selectivity comparisons")
    if any(
        row.get("family") != "automatic_screening"
        or row.get("adjustment") != "holm"
        for row in comparisons
    ):
        raise ValueError("CS panel accepts only the automatic-screening Holm family")
    positions = list(range(len(comparisons)))
    labels = []
    x_limits = (-2.05, 2.05)
    for position, row in zip(positions, comparisons):
        low = _number(row, CI_LOW)
        high = _number(row, CI_HIGH)
        estimate = _number(row, "mean_difference_first_minus_second")
        if low > high:
            raise ValueError(f"reversed confidence interval for {row['contrast']}")
        _validate_plotted_values(
            [low, high, estimate], x_limits, str(row["contrast"])
        )
        ax.hlines(position, low, high, color=BLUE, linewidth=3, zorder=2)
        ax.scatter(
            [estimate],
            [position],
            marker="D",
            s=48,
            color=INK,
            edgecolors="white",
            linewidths=0.7,
            zorder=3,
        )
        contrast = str(row["contrast"])
        labels.append(CONTRAST_LABELS.get(contrast, contrast))
    ax.axvline(0, color="#6E7881", linewidth=1.1, linestyle="--", zorder=1)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    # A difference between two CS values has the fixed theoretical range
    # [-2, 2]; retaining it prevents visual exaggeration of small contrasts.
    ax.set_xlim(*x_limits)
    ax.set_xlabel(
        "Mean difference in CS (first − second)", color=INK, fontsize=10.5
    )
    ax.set_title(
        "Automatic-screening CS contrasts (Holm family)",
        loc="left",
        fontsize=12,
        color=INK,
        pad=10,
    )
    _style_axis(ax)


def _plot_secondary_descriptive(
    ax: Any, comparisons: list[dict[str, Any]]
) -> None:
    if len(comparisons) != 1:
        raise ValueError("expected exactly one secondary visible-target contrast")
    row = comparisons[0]
    if (
        row.get("family") != "secondary_descriptive"
        or row.get("adjustment") != "none"
        or row.get("analysis_role") != "descriptive"
    ):
        raise ValueError("secondary contrast must be unadjusted and descriptive")
    x_limits = (-1.05, 1.05)
    low = _number(row, CI_LOW)
    high = _number(row, CI_HIGH)
    estimate = _number(row, "mean_difference_first_minus_second")
    if low > high:
        raise ValueError(f"reversed confidence interval for {row['contrast']}")
    _validate_plotted_values([low, high, estimate], x_limits, str(row["contrast"]))
    gold = "#B07D22"
    ax.hlines(0, low, high, color=gold, linewidth=3, zorder=2)
    ax.scatter(
        [estimate],
        [0],
        marker="s",
        s=58,
        facecolors="white",
        edgecolors=gold,
        linewidths=2,
        zorder=3,
    )
    ax.axvline(0, color="#6E7881", linewidth=1.1, linestyle="--", zorder=1)
    contrast = str(row["contrast"])
    label = (
        f"{CONTRAST_LABELS.get(contrast, contrast)}\n"
        f"cells={int(_number(row, 'n_paired_cells'))}; "
        f"n/cond={int(_number(row, 'n_outputs_per_condition'))}"
    )
    ax.set_yticks([0], [label])
    ax.set_ylim(0.8, -0.8)
    ax.set_xlim(*x_limits)
    ax.set_xlabel("Difference in prompt-visible target recall", color=INK)
    ax.set_title(
        "Secondary descriptive contrast",
        loc="left",
        fontsize=11,
        color=INK,
        pad=10,
    )
    ax.text(
        0.02,
        0.08,
        "Not in Holm family\nDescriptive only",
        transform=ax.transAxes,
        color="#78602F",
        fontsize=9,
    )
    _style_axis(ax)


def plot_counterfactual_selectivity(
    summaries: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    cells: list[dict[str, Any]],
    out_path: Path,
) -> None:
    metric = "same_cefr_counterfactual_selectivity"
    condition_rows = summary_metric_rows(summaries, metric)
    contrast_rows = comparison_metric_rows(
        comparisons, metric, family="automatic_screening"
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.0, 4.8),
        gridspec_kw={"width_ratios": [1.0, 1.1]},
    )
    _plot_condition_intervals(
        axes[0],
        condition_rows,
        cells,
        metric,
        title="Condition-level counterfactual selectivity",
        x_label="CS = intended recall − same-CEFR other-profile recall",
        x_limits=(-1.05, 1.05),
        zero_reference=True,
    )
    _plot_contrast_intervals(axes[1], contrast_rows)
    fig.suptitle(
        "Same-CEFR counterfactual selectivity (CS)",
        x=0.04,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.015,
        "Positive CS favors the intended learner frontier; zero means no selectivity. "
        "Both panels use their full theoretical ranges.\n"
        "Intervals use hierarchical resampling; the right panel is the automatic-screening "
        "Holm family.",
        fontsize=10,
        color="#56616B",
    )
    fig.tight_layout(rect=(0.02, 0.14, 0.99, 0.90))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_frontier_recall(
    summaries: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    cells: list[dict[str, Any]],
    out_path: Path,
) -> None:
    pfr_metric = "intended_frontier_recall"
    visible_metric = "visible_target_recall"
    pfr_rows = summary_metric_rows(summaries, pfr_metric)
    visible_rows = summary_metric_rows(summaries, visible_metric)
    secondary_rows = comparison_metric_rows(
        comparisons, visible_metric, family="secondary_descriptive"
    )
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 6.4),
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.85]},
    )
    _plot_condition_intervals(
        axes[0],
        pfr_rows,
        cells,
        pfr_metric,
        title="Personalized frontier recall (PFR)",
        x_label="Recall of the intended learner frontier",
        x_limits=(-0.02, 1.02),
        zero_reference=False,
    )
    _plot_secondary_descriptive(axes[2], secondary_rows)
    _plot_condition_intervals(
        axes[1],
        visible_rows,
        cells,
        visible_metric,
        title="Prompt-visible target recall",
        x_label="Recall of targets explicitly supplied in the prompt",
        x_limits=(-0.02, 1.02),
        zero_reference=False,
    )
    fig.suptitle(
        "Frontier realization and explicit target compliance",
        x=0.04,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.012,
        "Panels have different target sets and must not be read as the same coverage metric.\n"
        "PFR evaluates every output against its intended frontier; visible recall is shown "
        "only for target-bearing prompts (wrong-profile KG uses the shown other frontier).\n"
        "The gold-square contrast is secondary descriptive evidence and receives no Holm "
        "adjustment.",
        fontsize=9,
        color="#56616B",
    )
    fig.tight_layout(rect=(0.02, 0.1, 0.99, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--summary", default=None)
    parser.add_argument("--comparisons", default=None)
    parser.add_argument("--cell-breakdown", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary_path = Path(args.summary) if args.summary else results_dir / "summary.csv"
    comparisons_path = (
        Path(args.comparisons) if args.comparisons else results_dir / "comparisons.csv"
    )
    cell_path = (
        Path(args.cell_breakdown)
        if args.cell_breakdown
        else results_dir / "cell_breakdown.csv"
    )
    output_dir = Path(args.output_dir) if args.output_dir else results_dir
    summaries, comparisons, cells = load_v2_tables(
        summary_path, comparisons_path, cell_path
    )
    cs_path = output_dir / "fig_counterfactual_selectivity.png"
    recall_path = output_dir / "fig_frontier_recall.png"
    plot_counterfactual_selectivity(summaries, comparisons, cells, cs_path)
    plot_frontier_recall(summaries, comparisons, cells, recall_path)
    print(f"Wrote {cs_path}")
    print(f"Wrote {recall_path}")


if __name__ == "__main__":
    main()
