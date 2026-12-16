"""Prerequisite-safe graph and matched flat selectors for v3.

The selectors share the same profile beliefs, scenario mapping, eligibility
rules, score function, and target cardinality. The only behavioral difference
is that ``graph`` traverses encoded prerequisite edges and removes targets with
an unmastered prerequisite; ``flat`` never reads those edges during selection.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import networkx as nx

from learner.profiles_v3 import (
    V3_SCENARIO_PATH,
    get_v3_profile,
    resolve_v3_profile,
)
from retrieval.frontier import (
    GRAPH_PATH,
    TARGETABLE_POS,
    belief_for,
    level_eligible,
    load_graph,
    score_key,
)


K_LEX = 2
K_GRAM = 1
THETA_LOW = 0.15
THETA_HIGH = 0.65
THETA_MASTERED = 0.7
SELECTORS = {"graph", "flat"}


def load_v3_scenario_spec(path: str | Path = V3_SCENARIO_PATH) -> dict[str, Any]:
    scenario_path = Path(path)
    payload = json.loads(scenario_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "english_personalization_v3":
        raise ValueError("v3 scenario mapping has an unexpected schema_version")
    if not isinstance(payload.get("scenarios"), list):
        raise ValueError("v3 scenario mapping must contain a scenarios list")
    return payload


def validate_v3_scenarios(
    graph: nx.DiGraph,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Validate the authored mapping against the frozen lexical inventory."""

    scenarios = payload.get("scenarios") or []
    if len(scenarios) != 10:
        raise ValueError(f"v3 requires exactly 10 scenarios, found {len(scenarios)}")
    minimum = int(payload.get("minimum_a1_a2_items", 6))
    labels = [str(row.get("label", "")).strip() for row in scenarios]
    ids = [str(row.get("id", "")).strip() for row in scenarios]
    if len(set(labels)) != len(labels) or not all(labels):
        raise ValueError("v3 scenario labels must be non-empty and unique")
    if len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("v3 scenario ids must be non-empty and unique")

    rows = []
    for scenario in scenarios:
        item_ids = scenario.get("items") or []
        if len(set(item_ids)) != len(item_ids):
            raise ValueError(f"duplicate scenario items for {scenario['label']!r}")
        valid_a1_a2 = 0
        for node_id in item_ids:
            if node_id not in graph:
                raise ValueError(f"scenario item is missing from lexicon: {node_id}")
            node = graph.nodes[node_id]
            if node.get("kind") != "lexical":
                raise ValueError(f"scenario item is not lexical: {node_id}")
            if node.get("pos") not in TARGETABLE_POS:
                raise ValueError(f"scenario item has non-targetable POS: {node_id}")
            if node.get("cefr") in {"A1", "A2"}:
                valid_a1_a2 += 1
        if valid_a1_a2 < minimum:
            raise ValueError(
                f"scenario {scenario['label']!r} has {valid_a1_a2} A1/A2 items; "
                f"at least {minimum} are required"
            )
        rows.append(
            {
                "id": scenario["id"],
                "label": scenario["label"],
                "item_count": len(item_ids),
                "a1_a2_item_count": valid_a1_a2,
            }
        )
    return {
        "scenario_count": len(rows),
        "minimum_a1_a2_items": minimum,
        "rows": rows,
    }


def load_v3_graph(
    graph_path: str | Path = GRAPH_PATH,
    scenarios_path: str | Path = V3_SCENARIO_PATH,
) -> nx.DiGraph:
    """Return an in-memory v3 graph without changing the frozen v2 graph."""

    graph = load_graph(graph_path)
    payload = load_v3_scenario_spec(scenarios_path)
    validate_v3_scenarios(graph, payload)
    graph.remove_nodes_from(
        [
            node_id
            for node_id, node in graph.nodes(data=True)
            if node.get("kind") == "scenario"
        ]
    )
    for scenario in payload["scenarios"]:
        graph.add_node(
            scenario["id"],
            id=scenario["id"],
            kind="scenario",
            label=scenario["label"],
            cefr=None,
            pos=None,
            gloss=f"Authored v3 domain topic: {scenario['label']}.",
            examples=[],
            features={"schematicity": 0.0, "authored_version": "v3"},
        )
        for node_id in scenario["items"]:
            graph.add_edge(node_id, scenario["id"], rel="relevant_to")
    graph.graph["v3_scenario_mapping_sha256"] = hashlib.sha256(
        Path(scenarios_path).read_bytes()
    ).hexdigest()
    return graph


@lru_cache(maxsize=1)
def default_v3_graph() -> nx.DiGraph:
    """Return one frozen, read-only-by-contract graph for repeated retrieval."""

    return nx.freeze(load_v3_graph())


def resolve_v3_scenario(graph: nx.DiGraph, scenario: str) -> str:
    if scenario in graph and graph.nodes[scenario].get("kind") == "scenario":
        return scenario
    normalized = scenario.strip().casefold()
    matches = [
        node_id
        for node_id, node in graph.nodes(data=True)
        if node.get("kind") == "scenario"
        and str(node.get("label", "")).strip().casefold() == normalized
    ]
    if len(matches) != 1:
        choices = sorted(
            node.get("label")
            for _, node in graph.nodes(data=True)
            if node.get("kind") == "scenario"
        )
        raise ValueError(f"unknown v3 scenario {scenario!r}; expected one of {choices}")
    return matches[0]


def v3_scenario_lexical_nodes(graph: nx.DiGraph, scenario_id: str) -> set[str]:
    return {
        source
        for source, _, data in graph.in_edges(scenario_id, data=True)
        if data.get("rel") == "relevant_to"
        and graph.nodes[source].get("kind") == "lexical"
    }


def prerequisite_closure(graph: nx.DiGraph, node_id: str) -> tuple[str, ...]:
    """Return the deterministic transitive closure of prerequisite targets."""

    found: set[str] = set()
    pending = [node_id]
    while pending:
        source = pending.pop()
        direct = sorted(
            target
            for _, target, data in graph.out_edges(source, data=True)
            if data.get("rel") == "prerequisite"
        )
        for target in direct:
            if target not in found:
                found.add(target)
                pending.append(target)
    return tuple(sorted(found))


def _base_candidates(
    graph: nx.DiGraph,
    beliefs: dict[str, float],
    target_cefr: str,
    theta_low: float,
    theta_high: float,
) -> list[tuple[str, dict[str, Any]]]:
    """Build the selector-shared candidate pool without reading graph edges."""

    candidates = []
    for node_id, node in graph.nodes(data=True):
        if node.get("kind") not in {"lexical", "grammatical"}:
            continue
        if node.get("kind") == "lexical" and node.get("pos") not in TARGETABLE_POS:
            continue
        if not level_eligible(node, target_cefr):
            continue
        belief = belief_for(beliefs, node_id)
        if theta_low <= belief <= theta_high:
            candidates.append((node_id, node))
    return candidates


def _prerequisites_mastered(
    graph: nx.DiGraph,
    beliefs: dict[str, float],
    node_id: str,
    theta_mastered: float,
) -> bool:
    return all(
        belief_for(beliefs, prerequisite) >= theta_mastered
        for prerequisite in prerequisite_closure(graph, node_id)
    )


def _node_payload(graph: nx.DiGraph, node_ids: Iterable[str]) -> list[dict[str, Any]]:
    rows = []
    for node_id in node_ids:
        node = dict(graph.nodes[node_id])
        node["id"] = node_id
        rows.append(node)
    return rows


def retrieve_v3_frontier(
    profile_id: str,
    scenario: str,
    selector: str = "graph",
    *,
    graph: nx.DiGraph | None = None,
    k_lex: int = K_LEX,
    k_gram: int = K_GRAM,
    theta_low: float = THETA_LOW,
    theta_high: float = THETA_HIGH,
    theta_mastered: float = THETA_MASTERED,
) -> dict[str, Any]:
    """Select exactly two lexical and one grammar target for a v3 cell."""

    if selector not in SELECTORS:
        raise ValueError(f"unknown v3 selector {selector!r}; expected graph or flat")
    if (k_lex, k_gram) != (K_LEX, K_GRAM):
        raise ValueError("v3 protocol fixes target cardinality at 2 lexical + 1 grammar")
    resolved_profile = resolve_v3_profile(profile_id)
    profile = get_v3_profile(resolved_profile)
    graph = graph if graph is not None else default_v3_graph()
    scenario_id = resolve_v3_scenario(graph, scenario)
    scenario_label = str(graph.nodes[scenario_id]["label"])
    scenario_lexical = v3_scenario_lexical_nodes(graph, scenario_id)

    shared_candidates = _base_candidates(
        graph,
        profile["beliefs"],
        profile["target_cefr"],
        theta_low,
        theta_high,
    )
    shared_ranked = sorted(
        shared_candidates,
        key=lambda item: score_key(
            item[0], item[1], profile["beliefs"], profile["weak_nodes"]
        ),
    )

    rejected: list[str] = []
    if selector == "graph":
        ranked = []
        for item in shared_ranked:
            if _prerequisites_mastered(
                graph, profile["beliefs"], item[0], theta_mastered
            ):
                ranked.append(item)
            else:
                rejected.append(item[0])
    else:
        # Intentionally no prerequisite function or edge access in this branch.
        ranked = shared_ranked

    lexical = [
        node_id
        for node_id, node in ranked
        if node.get("kind") == "lexical" and node_id in scenario_lexical
    ][:k_lex]
    grammatical = [
        node_id
        for node_id, node in ranked
        if node.get("kind") == "grammatical"
    ][:k_gram]
    if len(lexical) != k_lex or len(grammatical) != k_gram:
        raise ValueError(
            f"v3 frontier cardinality failure for {resolved_profile}/{scenario_label}/"
            f"{selector}: found {len(lexical)} lexical and {len(grammatical)} grammar"
        )

    target_ids = lexical + grammatical
    return {
        "profile": resolved_profile,
        "profile_label": profile["label"],
        "pair_id": profile["pair_id"],
        "pair_role": profile["pair_role"],
        "stratum": profile["stratum"],
        "target_cefr": profile["target_cefr"],
        "scenario": scenario_label,
        "scenario_id": scenario_id,
        "selector": selector,
        "targets": _node_payload(graph, target_ids),
        "support": [],
        "relations": [],
        "selection_provenance": {
            "algorithm": f"v3_{selector}_frontier",
            "prerequisite_filter": selector == "graph",
            "scenario_mapping_sha256": graph.graph.get(
                "v3_scenario_mapping_sha256"
            ),
            "theta_low": theta_low,
            "theta_high": theta_high,
            "theta_mastered": theta_mastered,
            "k_lex": k_lex,
            "k_gram": k_gram,
            "shared_ranked_candidate_ids": [row[0] for row in shared_ranked],
            "rejected_for_prerequisite": rejected,
        },
    }


def encoded_prerequisite_violations(
    graph: nx.DiGraph,
    beliefs: dict[str, float],
    target_ids: Iterable[str],
    theta_mastered: float = THETA_MASTERED,
) -> dict[str, Any]:
    """Audit transitive encoded requirements after either selector runs."""

    requirements = [
        (target_id, prerequisite)
        for target_id in target_ids
        for prerequisite in prerequisite_closure(graph, target_id)
    ]
    violations = [
        {
            "target": target_id,
            "prerequisite": prerequisite,
            "belief": belief_for(beliefs, prerequisite),
        }
        for target_id, prerequisite in requirements
        if belief_for(beliefs, prerequisite) < theta_mastered
    ]
    return {
        "requirement_count": len(requirements),
        "violation_count": len(violations),
        "violations": violations,
    }
