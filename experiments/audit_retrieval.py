"""Produce a deterministic audit of the profile-conditioned retrieval layer."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import networkx as nx

from learner.profiles import (
    COUNTERFACTUAL_PAIR,
    PROFILE_LABELS,
    PROFILES,
    TARGET,
    WEAK,
)
from retrieval.frontier import (
    GRAPH_PATH,
    ORDER,
    belief_for,
    level_eligible,
    load_graph,
    prerequisite_targets,
    prerequisites_mastered,
    resolve_scenario_node,
    retrieve_lesson,
    scenario_lexical_nodes,
)


ROOT = Path(__file__).resolve().parents[1]
PROFILE_ORDER = ("P1", "P4", "P2", "P3")
PROFILE_PAIRS = (("P1", "P4"), ("P2", "P3"))
SCENARIO_ORDER = (
    "ordering at a cafe",
    "asking for directions",
    "checking into a hotel",
    "a job interview small-talk",
    "renting an apartment",
)

K_LEX = 3
K_GRAM = 2
THETA_LOW = 0.15
THETA_HIGH = 0.65
THETA_MASTERED = 0.7

CSV_FIELDS = (
    "profile",
    "profile_label",
    "paired_profile",
    "target_cefr",
    "scenario",
    "target_ids",
    "lexical_target_ids",
    "grammatical_target_ids",
    "support_ids",
    "target_count",
    "lexical_target_count",
    "grammatical_target_count",
    "target_cefr_counts",
    "target_below_ceiling_count",
    "target_at_ceiling_count",
    "target_above_ceiling_count",
    "target_unlevelled_count",
    "target_level_eligible_rate",
    "learnable_target_count",
    "learnable_target_rate",
    "target_with_prerequisites_count",
    "prerequisite_edge_count",
    "prerequisite_violation_count",
    "support_count",
    "support_above_ceiling_count",
    "support_scenario_node_count",
    "support_level_eligible_rate",
    "scenario_relevant_lexical_target_count",
    "scenario_irrelevant_lexical_target_count",
    "scenario_relevant_lexical_target_rate",
    "scenario_relevant_lexical_support_count",
    "scenario_irrelevant_lexical_support_count",
    "pair_target_jaccard_distance",
    "pair_lexical_jaccard_distance",
    "pair_grammar_jaccard_distance",
    "pair_target_symmetric_difference_count",
)


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 1.0


def _jaccard_distance(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return round(1.0 - (len(left & right) / len(union)), 6)


def _mean(values: Iterable[float]) -> float:
    values = tuple(values)
    return round(sum(values) / len(values), 6) if values else 0.0


def _level_counts(graph: nx.DiGraph, node_ids: list[str]) -> dict[str, int]:
    counts = Counter(
        graph.nodes[node_id].get("cefr")
        for node_id in node_ids
        if graph.nodes[node_id].get("cefr") in ORDER
    )
    return {level: counts[level] for level in ORDER if counts[level]}


def _base_row(
    graph: nx.DiGraph,
    profile: str,
    scenario: str,
) -> dict[str, Any]:
    beliefs = PROFILES[profile]
    target_cefr = TARGET[profile]
    lesson = retrieve_lesson(
        graph,
        beliefs,
        target_cefr,
        WEAK[profile],
        k_lex=K_LEX,
        k_gram=K_GRAM,
        theta_low=THETA_LOW,
        theta_high=THETA_HIGH,
        theta_mastered=THETA_MASTERED,
        scenario=scenario,
    )
    target_ids = sorted(node["id"] for node in lesson["targets"])
    lexical_ids = sorted(
        node["id"] for node in lesson["targets"] if node.get("kind") == "lexical"
    )
    grammatical_ids = sorted(
        node["id"]
        for node in lesson["targets"]
        if node.get("kind") == "grammatical"
    )
    support_ids = sorted(node["id"] for node in lesson["support"])

    below_ceiling = 0
    at_ceiling = 0
    above_ceiling = 0
    unlevelled = 0
    for node_id in target_ids:
        level = graph.nodes[node_id].get("cefr")
        if level not in ORDER:
            unlevelled += 1
        elif ORDER[level] < ORDER[target_cefr]:
            below_ceiling += 1
        elif level == target_cefr:
            at_ceiling += 1
        else:
            above_ceiling += 1

    level_eligible_count = sum(
        level_eligible(graph.nodes[node_id], target_cefr) for node_id in target_ids
    )
    learnable_count = sum(
        level_eligible(graph.nodes[node_id], target_cefr)
        and THETA_LOW <= belief_for(beliefs, node_id) <= THETA_HIGH
        and prerequisites_mastered(graph, beliefs, node_id, THETA_MASTERED)
        for node_id in target_ids
    )

    prerequisite_edges = [
        (node_id, prerequisite)
        for node_id in target_ids
        for prerequisite in prerequisite_targets(graph, node_id)
    ]
    targets_with_prerequisites = {
        node_id for node_id, _ in prerequisite_edges
    }
    prerequisite_violations = sum(
        belief_for(beliefs, prerequisite) < THETA_MASTERED
        for _, prerequisite in prerequisite_edges
    )

    support_above = sum(
        graph.nodes[node_id].get("cefr") in ORDER
        and ORDER[graph.nodes[node_id]["cefr"]] > ORDER[target_cefr]
        for node_id in support_ids
    )
    support_scenarios = sum(
        graph.nodes[node_id].get("kind") == "scenario" for node_id in support_ids
    )
    support_level_eligible_count = sum(
        level_eligible(graph.nodes[node_id], target_cefr) for node_id in support_ids
    )

    topic_id = resolve_scenario_node(graph, scenario)
    relevant_lexical = scenario_lexical_nodes(graph, topic_id)
    relevant_targets = len(set(lexical_ids) & relevant_lexical)
    relevant_support = len(
        {
            node_id
            for node_id in support_ids
            if graph.nodes[node_id].get("kind") == "lexical"
        }
        & relevant_lexical
    )
    lexical_support_count = sum(
        graph.nodes[node_id].get("kind") == "lexical" for node_id in support_ids
    )

    return {
        "profile": profile,
        "profile_label": PROFILE_LABELS[profile],
        "paired_profile": COUNTERFACTUAL_PAIR[profile],
        "target_cefr": target_cefr,
        "scenario": scenario,
        "target_ids": target_ids,
        "lexical_target_ids": lexical_ids,
        "grammatical_target_ids": grammatical_ids,
        "support_ids": support_ids,
        "target_count": len(target_ids),
        "lexical_target_count": len(lexical_ids),
        "grammatical_target_count": len(grammatical_ids),
        "target_cefr_counts": _level_counts(graph, target_ids),
        "target_below_ceiling_count": below_ceiling,
        "target_at_ceiling_count": at_ceiling,
        "target_above_ceiling_count": above_ceiling,
        "target_unlevelled_count": unlevelled,
        "target_level_eligible_rate": _rate(level_eligible_count, len(target_ids)),
        "learnable_target_count": learnable_count,
        "learnable_target_rate": _rate(learnable_count, len(target_ids)),
        "target_with_prerequisites_count": len(targets_with_prerequisites),
        "prerequisite_edge_count": len(prerequisite_edges),
        "prerequisite_violation_count": prerequisite_violations,
        "support_count": len(support_ids),
        "support_above_ceiling_count": support_above,
        "support_scenario_node_count": support_scenarios,
        "support_level_eligible_rate": _rate(
            support_level_eligible_count, len(support_ids)
        ),
        "scenario_relevant_lexical_target_count": relevant_targets,
        "scenario_irrelevant_lexical_target_count": len(lexical_ids)
        - relevant_targets,
        "scenario_relevant_lexical_target_rate": _rate(
            relevant_targets, len(lexical_ids)
        ),
        "scenario_relevant_lexical_support_count": relevant_support,
        "scenario_irrelevant_lexical_support_count": lexical_support_count
        - relevant_support,
    }


def build_audit(graph: nx.DiGraph | None = None) -> dict[str, Any]:
    graph = graph or load_graph()
    rows = [
        _base_row(graph, profile, scenario)
        for profile in PROFILE_ORDER
        for scenario in SCENARIO_ORDER
    ]
    row_by_key = {(row["profile"], row["scenario"]): row for row in rows}

    for row in rows:
        paired = row_by_key[(row["paired_profile"], row["scenario"])]
        target_ids = set(row["target_ids"])
        paired_target_ids = set(paired["target_ids"])
        lexical_ids = set(row["lexical_target_ids"])
        paired_lexical_ids = set(paired["lexical_target_ids"])
        grammar_ids = set(row["grammatical_target_ids"])
        paired_grammar_ids = set(paired["grammatical_target_ids"])
        row.update(
            {
                "pair_target_jaccard_distance": _jaccard_distance(
                    target_ids, paired_target_ids
                ),
                "pair_lexical_jaccard_distance": _jaccard_distance(
                    lexical_ids, paired_lexical_ids
                ),
                "pair_grammar_jaccard_distance": _jaccard_distance(
                    grammar_ids, paired_grammar_ids
                ),
                "pair_target_symmetric_difference_count": len(
                    target_ids ^ paired_target_ids
                ),
            }
        )

    pair_scenarios = []
    for left, right in PROFILE_PAIRS:
        if TARGET[left] != TARGET[right]:
            raise ValueError(f"profile pair {left}/{right} does not share a CEFR ceiling")
        for scenario in SCENARIO_ORDER:
            left_row = row_by_key[(left, scenario)]
            right_row = row_by_key[(right, scenario)]
            left_targets = set(left_row["target_ids"])
            right_targets = set(right_row["target_ids"])
            left_lexical = set(left_row["lexical_target_ids"])
            right_lexical = set(right_row["lexical_target_ids"])
            left_grammar = set(left_row["grammatical_target_ids"])
            right_grammar = set(right_row["grammatical_target_ids"])
            pair_scenarios.append(
                {
                    "pair": f"{left}_vs_{right}",
                    "left_profile": left,
                    "right_profile": right,
                    "target_cefr": TARGET[left],
                    "scenario": scenario,
                    "left_target_ids": sorted(left_targets),
                    "right_target_ids": sorted(right_targets),
                    "target_overlap_ids": sorted(left_targets & right_targets),
                    "target_jaccard_distance": _jaccard_distance(
                        left_targets, right_targets
                    ),
                    "lexical_jaccard_distance": _jaccard_distance(
                        left_lexical, right_lexical
                    ),
                    "grammar_jaccard_distance": _jaccard_distance(
                        left_grammar, right_grammar
                    ),
                    "target_symmetric_difference_count": len(
                        left_targets ^ right_targets
                    ),
                }
            )

    aggregate = {
        "row_count": len(rows),
        "pair_scenario_count": len(pair_scenarios),
        "target_count": sum(row["target_count"] for row in rows),
        "lexical_target_count": sum(row["lexical_target_count"] for row in rows),
        "grammatical_target_count": sum(
            row["grammatical_target_count"] for row in rows
        ),
        "mean_targets_per_lesson": _mean(row["target_count"] for row in rows),
        "target_above_ceiling_count": sum(
            row["target_above_ceiling_count"] for row in rows
        ),
        "unlearnable_target_count": sum(
            row["target_count"] - row["learnable_target_count"] for row in rows
        ),
        "prerequisite_violation_count": sum(
            row["prerequisite_violation_count"] for row in rows
        ),
        "support_above_ceiling_count": sum(
            row["support_above_ceiling_count"] for row in rows
        ),
        "support_scenario_node_count": sum(
            row["support_scenario_node_count"] for row in rows
        ),
        "scenario_irrelevant_lexical_target_count": sum(
            row["scenario_irrelevant_lexical_target_count"] for row in rows
        ),
        "mean_pair_target_jaccard_distance": _mean(
            item["target_jaccard_distance"] for item in pair_scenarios
        ),
        "minimum_pair_target_jaccard_distance": min(
            item["target_jaccard_distance"] for item in pair_scenarios
        ),
        "mean_pair_lexical_jaccard_distance": _mean(
            item["lexical_jaccard_distance"] for item in pair_scenarios
        ),
        "mean_pair_grammar_jaccard_distance": _mean(
            item["grammar_jaccard_distance"] for item in pair_scenarios
        ),
    }

    return {
        "schema_version": 1,
        "parameters": {
            "k_lex": K_LEX,
            "k_gram": K_GRAM,
            "theta_low": THETA_LOW,
            "theta_high": THETA_HIGH,
            "theta_mastered": THETA_MASTERED,
        },
        "graph": {
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
        },
        "profiles": list(PROFILE_ORDER),
        "scenarios": list(SCENARIO_ORDER),
        "aggregate": aggregate,
        "pair_scenarios": pair_scenarios,
        "rows": rows,
    }


def _csv_value(value: Any) -> Any:
    if isinstance(value, list):
        return "|".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def write_audit(
    audit: dict[str, Any],
    csv_path: Path,
    json_path: Path,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in audit["rows"]:
        writer.writerow({field: _csv_value(row[field]) for field in CSV_FIELDS})
    csv_path.write_text(buffer.getvalue(), encoding="utf-8", newline="")
    json_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default=str(GRAPH_PATH))
    parser.add_argument("--csv", default=str(ROOT / "results" / "retrieval_audit.csv"))
    parser.add_argument("--json", default=str(ROOT / "results" / "retrieval_audit.json"))
    args = parser.parse_args()

    audit = build_audit(load_graph(args.graph))
    write_audit(audit, Path(args.csv), Path(args.json))
    aggregate = audit["aggregate"]
    print(
        f"wrote {args.csv} and {args.json}: "
        f"{aggregate['row_count']} rows, "
        f"{aggregate['target_count']} targets, "
        f"{aggregate['support_above_ceiling_count']} above-level support, "
        f"mean paired Jaccard distance "
        f"{aggregate['mean_pair_target_jaccard_distance']:.3f}"
    )


if __name__ == "__main__":
    main()
