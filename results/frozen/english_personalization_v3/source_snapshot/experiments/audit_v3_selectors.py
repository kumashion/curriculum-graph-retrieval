"""Deterministic 80-cell audit for the v3 graph/flat selector comparison."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from pathlib import Path
from typing import Any, Iterable

import networkx as nx

from learner.profiles_v3 import V3_PROFILE_PAIRS, V3_PROFILES, V3_SCENARIOS
from retrieval.frontier import belief_for
from retrieval.frontier_v3 import (
    THETA_MASTERED,
    encoded_prerequisite_violations,
    load_v3_graph,
    prerequisite_closure,
    resolve_v3_scenario,
    retrieve_v3_frontier,
    v3_scenario_lexical_nodes,
)


ROOT = Path(__file__).resolve().parents[1]
PROFILE_ORDER = tuple(profile for pair in V3_PROFILE_PAIRS for profile in pair)


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _mean(values: Iterable[float]) -> float:
    values = tuple(values)
    return round(sum(values) / len(values), 6) if values else 0.0


def _cell_id(profile: str, scenario: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", scenario.casefold()).strip("_")
    return f"{profile}__{slug}"


def _context_node(
    graph: nx.DiGraph,
    beliefs: dict[str, float],
    node_id: str,
) -> dict[str, Any]:
    node = graph.nodes[node_id]
    return {
        "id": node_id,
        "label": node.get("label"),
        "kind": node.get("kind"),
        "cefr": node.get("cefr"),
        "belief": belief_for(beliefs, node_id),
    }


def _review_context(
    graph: nx.DiGraph,
    profile: dict[str, Any],
    scenario_id: str,
    graph_target_ids: list[str],
    flat_target_ids: list[str],
) -> dict[str, Any]:
    beliefs = profile["beliefs"]
    scenario_nodes = v3_scenario_lexical_nodes(graph, scenario_id)
    visible_weaknesses = sorted(
        (profile["lexical_weaknesses"] & scenario_nodes)
        | profile["grammar_weaknesses"]
    )
    relevant_prerequisites = sorted(
        {
            prerequisite
            for target_id in graph_target_ids + flat_target_ids
            for prerequisite in prerequisite_closure(graph, target_id)
        }
    )
    mastered = [
        node_id
        for node_id in relevant_prerequisites
        if belief_for(beliefs, node_id) >= THETA_MASTERED
    ]
    unmastered = [
        node_id
        for node_id in relevant_prerequisites
        if belief_for(beliefs, node_id) < THETA_MASTERED
    ]
    # No selector, pair role, stress label, or target provenance is exposed.
    return {
        "target_cefr": profile["target_cefr"],
        "declared_weaknesses": [
            _context_node(graph, beliefs, node_id) for node_id in visible_weaknesses
        ],
        "mastered_prerequisites": [
            _context_node(graph, beliefs, node_id) for node_id in mastered
        ],
        "unmastered_prerequisites": [
            _context_node(graph, beliefs, node_id) for node_id in unmastered
        ],
    }


def _selector_metrics(
    graph: nx.DiGraph,
    profile: dict[str, Any],
    scenario_id: str,
    lesson: dict[str, Any],
) -> dict[str, Any]:
    target_ids = [node["id"] for node in lesson["targets"]]
    lexical_ids = [
        node["id"] for node in lesson["targets"] if node.get("kind") == "lexical"
    ]
    grammar_ids = [
        node["id"]
        for node in lesson["targets"]
        if node.get("kind") == "grammatical"
    ]
    relevant = v3_scenario_lexical_nodes(graph, scenario_id)
    prerequisite_audit = encoded_prerequisite_violations(
        graph, profile["beliefs"], target_ids
    )
    return {
        "target_ids": target_ids,
        "lexical_target_ids": lexical_ids,
        "grammar_target_ids": grammar_ids,
        "target_count": len(target_ids),
        "target_yield_rate": _rate(len(target_ids), 3),
        "lexical_target_count": len(lexical_ids),
        "grammar_target_count": len(grammar_ids),
        "scenario_relevant_lexical_target_count": len(set(lexical_ids) & relevant),
        "scenario_coverage_rate": _rate(len(set(lexical_ids) & relevant), len(lexical_ids)),
        "prerequisite_requirement_count": prerequisite_audit["requirement_count"],
        "prerequisite_violation_count": prerequisite_audit["violation_count"],
        "prerequisite_violation_rate": _rate(
            prerequisite_audit["violation_count"],
            prerequisite_audit["requirement_count"],
        ),
        "prerequisite_violations": prerequisite_audit["violations"],
    }


def _base_row(
    graph: nx.DiGraph,
    profile_id: str,
    scenario: str,
) -> dict[str, Any]:
    profile = V3_PROFILES[profile_id]
    graph_lesson = retrieve_v3_frontier(profile_id, scenario, "graph", graph=graph)
    flat_lesson = retrieve_v3_frontier(profile_id, scenario, "flat", graph=graph)
    scenario_id = resolve_v3_scenario(graph, scenario)
    graph_metrics = _selector_metrics(graph, profile, scenario_id, graph_lesson)
    flat_metrics = _selector_metrics(graph, profile, scenario_id, flat_lesson)
    graph_ids = graph_metrics["target_ids"]
    flat_ids = flat_metrics["target_ids"]
    union = set(graph_ids) | set(flat_ids)
    return {
        "cell_id": _cell_id(profile_id, scenario),
        "profile": profile_id,
        "profile_label": profile["label"],
        "pair_id": profile["pair_id"],
        "pair_role": profile["pair_role"],
        "target_cefr": profile["target_cefr"],
        "stratum": profile["stratum"],
        "stress_blocked_target": profile["stress_blocked_target"],
        "stress_safe_alternative": profile["stress_safe_alternative"],
        "scenario": graph_lesson["scenario"],
        "scenario_id": scenario_id,
        "graph_targets": graph_lesson["targets"],
        "flat_targets": flat_lesson["targets"],
        "graph_target_ids": graph_ids,
        "flat_target_ids": flat_ids,
        "graph_metrics": graph_metrics,
        "flat_metrics": flat_metrics,
        "target_overlap_count": len(set(graph_ids) & set(flat_ids)),
        "target_jaccard_similarity": _rate(
            len(set(graph_ids) & set(flat_ids)), len(union)
        ),
        "shared_ranked_candidate_ids": graph_lesson["selection_provenance"][
            "shared_ranked_candidate_ids"
        ],
        "graph_rejected_for_prerequisite": graph_lesson["selection_provenance"][
            "rejected_for_prerequisite"
        ],
        "review_context": _review_context(
            graph, profile, scenario_id, graph_ids, flat_ids
        ),
        "graph_pair_target_overlap_count": None,
        "flat_pair_target_overlap_count": None,
    }


def _stratum_summary(rows: list[dict[str, Any]], stratum: str) -> dict[str, Any]:
    selected = [row for row in rows if row["stratum"] == stratum]
    summary: dict[str, Any] = {"cell_count": len(selected)}
    for selector in ("graph", "flat"):
        metrics = [row[f"{selector}_metrics"] for row in selected]
        requirements = sum(row["prerequisite_requirement_count"] for row in metrics)
        violations = sum(row["prerequisite_violation_count"] for row in metrics)
        summary[selector] = {
            "target_count": sum(row["target_count"] for row in metrics),
            "target_yield_rate": _mean(row["target_yield_rate"] for row in metrics),
            "prerequisite_requirement_count": requirements,
            "prerequisite_violation_count": violations,
            "prerequisite_violation_rate": _rate(violations, requirements),
            "scenario_coverage_rate": _mean(
                row["scenario_coverage_rate"] for row in metrics
            ),
        }
    summary["mean_target_jaccard_similarity"] = _mean(
        row["target_jaccard_similarity"] for row in selected
    )
    return summary


def build_v3_selector_audit(graph: nx.DiGraph | None = None) -> dict[str, Any]:
    """Build the frozen-order 8-profile by 10-scenario selector inventory."""

    graph = graph or load_v3_graph()
    rows = [
        _base_row(graph, profile_id, scenario)
        for profile_id in PROFILE_ORDER
        for scenario in V3_SCENARIOS
    ]
    if len(rows) != 80:
        raise ValueError(f"v3 selector audit expected 80 rows, found {len(rows)}")

    row_by_key = {(row["profile"], row["scenario"]): row for row in rows}
    pair_scenarios = []
    for left, right in V3_PROFILE_PAIRS:
        for scenario in V3_SCENARIOS:
            left_row = row_by_key[(left, scenario)]
            right_row = row_by_key[(right, scenario)]
            pair_row = {
                "pair_id": left_row["pair_id"],
                "scenario": scenario,
            }
            for selector in ("graph", "flat"):
                overlap = len(
                    set(left_row[f"{selector}_target_ids"])
                    & set(right_row[f"{selector}_target_ids"])
                )
                left_row[f"{selector}_pair_target_overlap_count"] = overlap
                right_row[f"{selector}_pair_target_overlap_count"] = overlap
                pair_row[f"{selector}_target_overlap_count"] = overlap
            pair_scenarios.append(pair_row)

    aggregate = {
        "row_count": len(rows),
        "profile_count": len(PROFILE_ORDER),
        "scenario_count": len(V3_SCENARIOS),
        "pair_scenario_count": len(pair_scenarios),
        "target_count_per_selector": sum(
            row["graph_metrics"]["target_count"] for row in rows
        ),
        "graph_prerequisite_violation_count": sum(
            row["graph_metrics"]["prerequisite_violation_count"] for row in rows
        ),
        "flat_prerequisite_violation_count": sum(
            row["flat_metrics"]["prerequisite_violation_count"] for row in rows
        ),
        "graph_pair_target_overlap_count": sum(
            row["graph_target_overlap_count"] for row in pair_scenarios
        ),
        "flat_pair_target_overlap_count": sum(
            row["flat_target_overlap_count"] for row in pair_scenarios
        ),
        "ordinary": _stratum_summary(rows, "ordinary"),
        "prerequisite_gap": _stratum_summary(rows, "prerequisite_gap"),
    }
    return {
        "experiment_id": "english_personalization_v3",
        "selector_protocol": {
            "selectors": ["graph", "flat"],
            "k_lex": 2,
            "k_gram": 1,
            "only_difference": "transitive prerequisite-mastered filtering",
            "synthetic_profiles": True,
        },
        "aggregate": aggregate,
        "pair_scenarios": pair_scenarios,
        "rows": rows,
    }


def write_v3_selector_audit(
    audit: dict[str, Any],
    json_path: Path,
    csv_path: Path | None = None,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if csv_path is None:
        return
    fields = (
        "cell_id",
        "profile",
        "pair_id",
        "pair_role",
        "target_cefr",
        "stratum",
        "scenario",
        "graph_target_ids",
        "flat_target_ids",
        "graph_prerequisite_violation_count",
        "flat_prerequisite_violation_count",
        "target_overlap_count",
        "target_jaccard_similarity",
    )
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in audit["rows"]:
        writer.writerow(
            {
                "cell_id": row["cell_id"],
                "profile": row["profile"],
                "pair_id": row["pair_id"],
                "pair_role": row["pair_role"],
                "target_cefr": row["target_cefr"],
                "stratum": row["stratum"],
                "scenario": row["scenario"],
                "graph_target_ids": "|".join(row["graph_target_ids"]),
                "flat_target_ids": "|".join(row["flat_target_ids"]),
                "graph_prerequisite_violation_count": row["graph_metrics"][
                    "prerequisite_violation_count"
                ],
                "flat_prerequisite_violation_count": row["flat_metrics"][
                    "prerequisite_violation_count"
                ],
                "target_overlap_count": row["target_overlap_count"],
                "target_jaccard_similarity": row["target_jaccard_similarity"],
            }
        )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(buffer.getvalue(), encoding="utf-8", newline="")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json",
        default=str(ROOT / "results" / "v3-selector-audit" / "audit.json"),
    )
    parser.add_argument(
        "--csv",
        default=str(ROOT / "results" / "v3-selector-audit" / "audit.csv"),
    )
    args = parser.parse_args()
    audit = build_v3_selector_audit()
    write_v3_selector_audit(audit, Path(args.json), Path(args.csv))
    aggregate = audit["aggregate"]
    print(
        f"wrote {aggregate['row_count']} cells; graph violations="
        f"{aggregate['graph_prerequisite_violation_count']}, flat violations="
        f"{aggregate['flat_prerequisite_violation_count']}"
    )


if __name__ == "__main__":
    main()
