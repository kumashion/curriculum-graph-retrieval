"""Plot the human paired-profile target-selectivity result for the paper."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
RESULTS = (
    ROOT
    / "results"
    / "frozen"
    / "english_personalization_v3"
    / "results"
    / "human_results"
)
OUT_DIR = ROOT / "paper_output" / "figures"
METRIC = "human_same_cefr_counterfactual_selectivity"
BLUE = "#2F6F9F"
INK = "#24303A"
POINT = "#8996A3"
MID = "#6E7881"
LIGHT = "#DCE2E7"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty analysis table: {path}")
    return rows


def number(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        raise ValueError(f"missing {key} in {row}")
    return float(value)


def jitter(count: int, seed: int, width: float = 0.24) -> list[float]:
    rng = random.Random(seed)
    return [rng.uniform(-width / 2, width / 2) for _ in range(count)]


def style_axis(ax: plt.Axes) -> None:
    ax.grid(axis="x", color=LIGHT, linewidth=0.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AAB4BD")
    ax.tick_params(colors=INK, labelsize=8.5)


def main() -> None:
    outcomes = read_csv(RESULTS / "human_outcomes.csv")
    summaries = read_csv(RESULTS / "human_condition_summary.csv")
    comparisons = read_csv(RESULTS / "confirmatory_comparisons.csv")

    if len(outcomes) != 80:
        raise ValueError(f"expected 80 human outcomes, found {len(outcomes)}")

    by_condition: dict[str, list[dict[str, str]]] = {
        "cefr_only": [],
        "graph_targets": [],
    }
    by_unit: dict[str, dict[str, float]] = {}
    for row in outcomes:
        condition = row["condition"]
        if condition not in by_condition:
            raise ValueError(f"unexpected condition: {condition}")
        by_condition[condition].append(row)
        by_unit.setdefault(row["unit_id"], {})[condition] = number(row, METRIC)

    if any(len(rows) != 40 for rows in by_condition.values()):
        raise ValueError("expected 40 outcomes per condition")
    if len(by_unit) != 40 or any(len(pair) != 2 for pair in by_unit.values()):
        raise ValueError("expected 40 complete paired units")

    summary_by_condition = {
        row["condition"]: row
        for row in summaries
        if row["metric"] == METRIC
    }
    contrast = next(
        row
        for row in comparisons
        if row["metric"] == METRIC
        and row["contrast"] == "graph_targets_minus_cefr_only"
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "axes.labelcolor": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.15, 2.55),
    )
    # Fix both plotting rectangles to the same width and height.  The manual
    # right-panel label sits in the inter-panel gap and does not resize either
    # axis, unlike an ordinary y-tick label under constrained_layout.
    fig.subplots_adjust(
        left=0.17,
        right=0.98,
        bottom=0.23,
        top=0.82,
        wspace=0.48,
    )

    condition_order = ["cefr_only", "graph_targets"]
    condition_labels = ["CEFR only", "Graph targets"]
    positions = [1, 0]
    for index, (condition, label, position) in enumerate(
        zip(condition_order, condition_labels, positions)
    ):
        values = [number(row, METRIC) for row in by_condition[condition]]
        y_values = [position + offset for offset in jitter(len(values), 100 + index)]
        axes[0].scatter(
            values,
            y_values,
            s=20,
            facecolors="white",
            edgecolors=POINT,
            linewidths=0.7,
            zorder=2,
        )
        summary = summary_by_condition[condition]
        low = number(summary, "cluster_bootstrap_ci95_low")
        high = number(summary, "cluster_bootstrap_ci95_high")
        mean = number(summary, "mean")
        axes[0].hlines(position, low, high, color=BLUE, linewidth=2.4, zorder=3)
        axes[0].scatter(
            mean,
            position,
            marker="D",
            s=38,
            color=INK,
            edgecolors="white",
            linewidths=0.6,
            zorder=4,
        )
    axes[0].axvline(0, color=MID, linewidth=0.9, linestyle="--", zorder=1)
    axes[0].set_xlim(-1.05, 1.05)
    axes[0].set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    axes[0].set_yticks(positions, [f"{label}  (n=40)" for label in condition_labels])
    axes[0].set_ylim(-0.38, 1.38)
    axes[0].set_xlabel("Paired-profile target selectivity")
    axes[0].set_title("(a) Human-rated PTS by condition", loc="left", fontsize=9.5)
    style_axis(axes[0])

    differences = [
        pair["graph_targets"] - pair["cefr_only"]
        for _, pair in sorted(by_unit.items())
    ]
    axes[1].scatter(
        differences,
        jitter(len(differences), 20260710),
        s=20,
        facecolors="white",
        edgecolors=POINT,
        linewidths=0.7,
        zorder=2,
    )
    low = number(contrast, "cluster_bootstrap_ci95_low")
    high = number(contrast, "cluster_bootstrap_ci95_high")
    mean = number(contrast, "mean_difference_first_minus_second")
    axes[1].hlines(0, low, high, color=BLUE, linewidth=2.4, zorder=3)
    axes[1].scatter(
        mean,
        0,
        marker="D",
        s=38,
        color=INK,
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
    )
    axes[1].axvline(0, color=MID, linewidth=0.9, linestyle="--", zorder=1)
    axes[1].set_xlim(-2.05, 2.05)
    axes[1].set_xticks([-2, -1, 0, 1, 2])
    axes[1].set_yticks([0], [""])
    axes[1].text(
        -0.25,
        0.5,
        "Graph targets\nminus CEFR only\n(n=40 pairs)",
        transform=axes[1].transAxes,
        ha="center",
        va="center",
        multialignment="center",
        fontsize=8.5,
        color=INK,
    )
    axes[1].set_ylim(-0.38, 0.38)
    axes[1].set_xlabel("Paired difference in PTS")
    axes[1].set_title("(b) Target-conditioning effect", loc="left", fontsize=9.5)
    style_axis(axes[1])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "fig_paired_profile_target_selectivity.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
