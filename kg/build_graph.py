"""Build the NetworkX constructicon graph from CEFR lexical and grammar data."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import networkx as nx
from wordfreq import zipf_frequency


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ORDER = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
POS_SUFFIX = {
    "NOUN": "n",
    "VERB": "v",
    "ADJ": "adj",
    "ADV": "adv",
    "ADP": "adp",
    "PRON": "pron",
    "DET": "det",
    "CCONJ": "cconj",
    "NUM": "num",
    "INTJ": "intj",
}

# This small, authored domain layer is metadata rather than corpus evidence.  It
# deliberately remains separate from CEFR and frequency attributes.
SCENARIO_ITEMS = {
    "ordering at a cafe": [
        ("menu", "NOUN"),
        ("receipt", "NOUN"),
        ("customer", "NOUN"),
        ("serve", "VERB"),
        ("cafe", "NOUN"),
        ("coffee", "NOUN"),
        ("order", "VERB"),
    ],
    "asking for directions": [
        ("recommend", "VERB"),
        ("nearby", "ADV"),
        ("depart", "VERB"),
        ("direction", "NOUN"),
        ("train", "NOUN"),
    ],
    "checking into a hotel": [
        ("reservation", "NOUN"),
        ("available", "ADJ"),
        ("service", "NOUN"),
        ("request", "VERB"),
        ("confirm", "VERB"),
        ("hotel", "NOUN"),
        ("appointment", "NOUN"),
    ],
    "a job interview small-talk": [
        ("recommend", "VERB"),
        ("experience", "NOUN"),
        ("interview", "NOUN"),
        ("manager", "NOUN"),
        ("appointment", "NOUN"),
    ],
    "renting an apartment": [
        ("apartment", "NOUN"),
        ("rent", "VERB"),
    ],
}

PRIORITY_GLOSSES = {
    "recommend": "to say that someone or something is good or suitable",
    "reservation": "an arrangement to keep a table, room, or seat for someone",
    "available": "able to be used or obtained",
    "service": "help or work provided for customers",
    "request": "to ask for something politely or formally",
    "confirm": "to say that something is definite or correct",
    "experience": "knowledge or skill from doing or seeing something",
    "nearby": "not far away",
    "depart": "to leave a place",
    "direction": "information about how to get to a place",
    "apartment": "a set of rooms to live in",
    "rent": "to pay money to use a home or item",
    "interview": "a formal meeting where someone asks questions",
    "manager": "a person who controls work or staff",
    "appointment": "an arrangement to meet someone at a particular time",
    "menu": "a list of food and drinks available",
    "receipt": "a written record showing payment",
    "customer": "a person who buys goods or services",
    "serve": "to give food, drink, or help to a customer",
    "train": "a railway vehicle for carrying people or goods",
    "hotel": "a place where travelers pay to sleep",
    "cafe": "a small restaurant serving drinks and light meals",
    "coffee": "a hot drink made from roasted coffee beans",
    "order": "to ask for food, goods, or services",
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_lemma(lemma: str) -> str:
    clean = lemma.lower().strip()
    clean = re.sub(r"[^a-z0-9]+", "_", clean)
    return clean.strip("_")


def lexical_id(lemma: str, pos: str) -> str:
    return f"lex:{safe_lemma(lemma)}.{POS_SUFFIX[pos]}"


def scenario_id(label: str) -> str:
    return f"scenario:{safe_lemma(label)}"


def lexical_gloss(entry: dict[str, str]) -> str:
    lemma = entry["lemma"]
    if lemma in PRIORITY_GLOSSES:
        return PRIORITY_GLOSSES[lemma]
    return f"CEFR {entry['cefr']} {entry['pos'].lower()} item"


def select_lexical_entries(lexicon: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return every valid CEFR entry once, preserving source order."""

    selected: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for entry in lexicon:
        if entry.get("pos") not in POS_SUFFIX or entry.get("cefr") not in ORDER:
            continue
        node_id = lexical_id(entry["lemma"], entry["pos"])
        if not safe_lemma(entry["lemma"]) or node_id in seen_ids:
            continue
        seen_ids.add(node_id)
        selected.append(dict(entry))
    return selected


def add_lexical_nodes(graph: nx.DiGraph, lexicon: list[dict[str, str]]) -> None:
    for entry in select_lexical_entries(lexicon):
        node_id = lexical_id(entry["lemma"], entry["pos"])
        freq_zipf = zipf_frequency(entry["lemma"], "en")
        graph.add_node(
            node_id,
            id=node_id,
            kind="lexical",
            label=f"{entry['lemma']} ({entry['pos'].lower()})",
            cefr=entry["cefr"],
            pos=entry["pos"],
            gloss=lexical_gloss(entry),
            examples=[],
            features={"freq_zipf": freq_zipf, "schematicity": 0.0},
        )


def add_scenario_nodes_and_edges(graph: nx.DiGraph) -> None:
    for label, items in SCENARIO_ITEMS.items():
        topic_id = scenario_id(label)
        graph.add_node(
            topic_id,
            id=topic_id,
            kind="scenario",
            label=label,
            cefr=None,
            pos=None,
            gloss=f"Authored domain topic: {label}.",
            examples=[],
            features={"schematicity": 0.0},
        )
        for lemma, pos in items:
            node_id = lexical_id(lemma, pos)
            if node_id not in graph:
                raise ValueError(f"scenario item is missing from lexicon: {node_id}")
            graph.add_edge(node_id, topic_id, rel="relevant_to")


def add_grammar_nodes_and_edges(graph: nx.DiGraph, grammar: list[dict[str, Any]]) -> None:
    grammar_ids = {row["id"] for row in grammar}
    for row in grammar:
        node = dict(row)
        node_id = node.pop("id")
        prereqs = node.pop("prerequisites", [])
        root = node.pop("root", False)
        node.setdefault("kind", "grammatical")
        node.setdefault("pos", None)
        graph.add_node(node_id, **node, id=node_id, root=root)
        for prereq in prereqs:
            if prereq not in grammar_ids:
                raise ValueError(f"{node_id} has dangling prerequisite {prereq}")
            graph.add_edge(node_id, prereq, rel="prerequisite")


def add_lexical_evokes(graph: nx.DiGraph) -> None:
    evokes_by_pos = {
        "NOUN": "gram:articles_definite_indefinite",
        "VERB": "gram:transitive_svo",
        "ADJ": "gram:comparative",
        "ADV": "gram:adverbs_of_frequency",
    }
    for node_id, data in list(graph.nodes(data=True)):
        if data.get("kind") != "lexical":
            continue
        target = evokes_by_pos.get(data.get("pos"))
        if target and target in graph:
            graph.add_edge(node_id, target, rel="evokes")


def add_semantic_related_edges(graph: nx.DiGraph) -> None:
    related_groups = [
        ["lex:cafe.n", "lex:coffee.n", "lex:menu.n", "lex:order.v", "lex:serve.v"],
        ["lex:hotel.n", "lex:reservation.n", "lex:confirm.v", "lex:available.adj"],
        ["lex:direction.n", "lex:nearby.adv", "lex:train.n", "lex:depart.v"],
        ["lex:apartment.n", "lex:rent.v", "lex:manager.n"],
        ["lex:interview.n", "lex:experience.n", "lex:recommend.v"],
    ]
    for group in related_groups:
        existing = [node_id for node_id in group if node_id in graph]
        for source, target in zip(existing, existing[1:]):
            graph.add_edge(source, target, rel="semantic_related")
            graph.add_edge(target, source, rel="semantic_related")


def validate_graph(graph: nx.DiGraph) -> None:
    dangling = [
        (source, target)
        for source, target in graph.edges()
        if source not in graph.nodes or target not in graph.nodes
    ]
    if dangling:
        raise ValueError(f"dangling edges: {dangling[:5]}")

    grammar_nodes = [
        node_id
        for node_id, data in graph.nodes(data=True)
        if data.get("kind") == "grammatical"
    ]
    undirected = graph.to_undirected()
    roots = [
        node_id
        for node_id, data in graph.nodes(data=True)
        if data.get("kind") == "grammatical" and data.get("root")
    ]
    reachable = set()
    for root in roots:
        reachable.update(nx.node_connected_component(undirected, root))
    missing = sorted(set(grammar_nodes) - reachable)
    if missing:
        raise ValueError(f"grammar nodes not reachable from a root: {missing}")


def build_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    lexicon = load_json(DATA / "cefr_lexicon.json")
    grammar = load_json(DATA / "grammar_constructions.json")
    add_grammar_nodes_and_edges(graph, grammar)
    add_lexical_nodes(graph, lexicon)
    add_scenario_nodes_and_edges(graph)
    add_lexical_evokes(graph)
    add_semantic_related_edges(graph)
    validate_graph(graph)
    return graph


def node_link_payload(graph: nx.DiGraph) -> dict[str, Any]:
    """Serialize a DiGraph without relying on version-specific NX keywords."""

    return {
        "directed": graph.is_directed(),
        "multigraph": graph.is_multigraph(),
        "graph": dict(graph.graph),
        "nodes": [
            {**dict(data), "id": node_id}
            for node_id, data in graph.nodes(data=True)
        ],
        "links": [
            {**dict(data), "source": source, "target": target}
            for source, target, data in graph.edges(data=True)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DATA / "graph.json"))
    args = parser.parse_args()

    graph = build_graph()
    payload = node_link_payload(graph)
    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges")


if __name__ == "__main__":
    main()
