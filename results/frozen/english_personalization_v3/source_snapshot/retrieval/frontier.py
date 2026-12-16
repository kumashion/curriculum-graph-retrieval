"""Frontier retrieval algorithm from PLAN.md section 2.5."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx


ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = ROOT / "data" / "graph.json"
ORDER = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
SUPPORT_RELS = {"inheritance", "composition", "evokes"}
TARGETABLE_POS = {"NOUN", "VERB", "ADJ", "ADV"}


def load_graph(path: str | Path = GRAPH_PATH) -> nx.DiGraph:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    graph_types = {
        (False, False): nx.Graph,
        (True, False): nx.DiGraph,
        (False, True): nx.MultiGraph,
        (True, True): nx.MultiDiGraph,
    }
    graph = graph_types[
        (bool(payload.get("directed")), bool(payload.get("multigraph")))
    ]()
    graph.graph.update(payload.get("graph") or {})
    for raw_node in payload.get("nodes", []):
        node = dict(raw_node)
        node_id = node.pop("id")
        graph.add_node(node_id, **node)
    for raw_edge in payload.get("links", payload.get("edges", [])):
        edge = dict(raw_edge)
        source = edge.pop("source")
        target = edge.pop("target")
        if graph.is_multigraph():
            key = edge.pop("key", None)
            graph.add_edge(source, target, key=key, **edge)
        else:
            graph.add_edge(source, target, **edge)
    return graph


def belief_for(beliefs: dict[str, float], node_id: str) -> float:
    return float(beliefs.get(node_id, 0.0))


def level_eligible(node: dict[str, Any], target_cefr: str) -> bool:
    cefr = node.get("cefr")
    if node.get("kind") == "grammatical" and cefr is None:
        return True
    if cefr is None:
        return False
    return ORDER[cefr] <= ORDER[target_cefr]


def prerequisite_targets(graph: nx.DiGraph, node_id: str) -> list[str]:
    return [
        target
        for _, target, data in graph.out_edges(node_id, data=True)
        if data.get("rel") == "prerequisite"
    ]


def prerequisites_mastered(
    graph: nx.DiGraph,
    beliefs: dict[str, float],
    node_id: str,
    theta_mastered: float,
) -> bool:
    return all(
        belief_for(beliefs, target) >= theta_mastered
        for target in prerequisite_targets(graph, node_id)
    )


def candidate_nodes(
    graph: nx.DiGraph,
    beliefs: dict[str, float],
    target_cefr: str,
    theta_low: float,
    theta_high: float,
    theta_mastered: float,
) -> list[tuple[str, dict[str, Any]]]:
    candidates = []
    for node_id, node in graph.nodes(data=True):
        if node.get("kind") not in {"lexical", "grammatical"}:
            continue
        if node.get("kind") == "lexical" and node.get("pos") not in TARGETABLE_POS:
            continue
        belief = belief_for(beliefs, node_id)
        if not level_eligible(node, target_cefr):
            continue
        if not (theta_low <= belief <= theta_high):
            continue
        if not prerequisites_mastered(graph, beliefs, node_id, theta_mastered):
            continue
        candidates.append((node_id, node))
    return candidates


def score_key(
    node_id: str,
    node: dict[str, Any],
    beliefs: dict[str, float],
    weak_nodes: set[str],
) -> tuple[float, float, float, str]:
    weak_score = 1.0 if node_id in weak_nodes else 0.0
    belief = belief_for(beliefs, node_id)
    freq = float((node.get("features") or {}).get("freq_zipf", 0.0))
    return (-weak_score, belief, -freq, node_id)


def resolve_scenario_node(graph: nx.DiGraph, scenario: str | None) -> str | None:
    if scenario is None:
        return None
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
            str(node.get("label"))
            for _, node in graph.nodes(data=True)
            if node.get("kind") == "scenario"
        )
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {choices}")
    return matches[0]


def scenario_lexical_nodes(graph: nx.DiGraph, scenario_id: str | None) -> set[str]:
    if scenario_id is None:
        return set()
    return {
        source
        for source, _, data in graph.in_edges(scenario_id, data=True)
        if data.get("rel") == "relevant_to"
        and graph.nodes[source].get("kind") == "lexical"
    }


def one_hop_support(
    graph: nx.DiGraph,
    target_ids: set[str],
    target_cefr: str,
    scenario_id: str | None = None,
) -> set[str]:
    """Collect bounded, pedagogically usable support for selected targets.

    Incoming ``evokes`` edges are intentionally ignored: once the full CEFR
    lexicon is loaded, a grammar target has thousands of such neighbours.
    """

    support: set[str] = set()
    for node_id in target_ids:
        for _, target, data in graph.out_edges(node_id, data=True):
            relation = data.get("rel")
            target_node = graph.nodes[target]
            if relation == "prerequisite":
                support.add(target)
            elif relation in SUPPORT_RELS and target_node.get("kind") == "grammatical":
                support.add(target)

    # Topic words are a small authored set, so they are safe and useful as
    # prompt context even when their learner beliefs place them outside the
    # target frontier.
    support.update(scenario_lexical_nodes(graph, scenario_id))
    return {
        node_id
        for node_id in support - target_ids
        if graph.nodes[node_id].get("kind") != "scenario"
        and level_eligible(graph.nodes[node_id], target_cefr)
    }


def relation_payload(graph: nx.DiGraph, node_ids: set[str]) -> list[dict[str, str]]:
    relations = []
    for source, target, data in graph.edges(data=True):
        if source in node_ids and target in node_ids:
            relations.append({"source": source, "target": target, "rel": data.get("rel", "")})
    relations.sort(key=lambda item: (item["source"], item["target"], item["rel"]))
    return relations


def node_payload(graph: nx.DiGraph, node_ids: list[str] | set[str]) -> list[dict[str, Any]]:
    rows = []
    for node_id in node_ids:
        node = dict(graph.nodes[node_id])
        node["id"] = node_id
        rows.append(node)
    rows.sort(key=lambda item: item["id"])
    return rows


def retrieve_lesson(
    graph: nx.DiGraph,
    beliefs: dict[str, float],
    target_cefr: str,
    weak_nodes: set[str],
    k_lex: int = 3,
    k_gram: int = 2,
    theta_low: float = 0.15,
    theta_high: float = 0.65,
    theta_mastered: float = 0.7,
    scenario: str | None = None,
) -> dict[str, Any]:
    candidates = candidate_nodes(
        graph, beliefs, target_cefr, theta_low, theta_high, theta_mastered
    )
    ranked = sorted(
        candidates,
        key=lambda item: score_key(item[0], item[1], beliefs, weak_nodes),
    )
    topic_id = resolve_scenario_node(graph, scenario)
    topic_lexical = scenario_lexical_nodes(graph, topic_id)
    lexical = [
        node_id
        for node_id, node in ranked
        if node.get("kind") == "lexical"
        and (topic_id is None or node_id in topic_lexical)
    ][:k_lex]
    grammatical = [
        node_id for node_id, node in ranked if node.get("kind") == "grammatical"
    ][:k_gram]
    target_ids = set(lexical + grammatical)
    support_ids = one_hop_support(graph, target_ids, target_cefr, topic_id)
    selected_plus_support = target_ids | support_ids
    return {
        "targets": node_payload(graph, lexical + grammatical),
        "support": node_payload(graph, support_ids),
        "relations": relation_payload(graph, selected_plus_support),
    }
