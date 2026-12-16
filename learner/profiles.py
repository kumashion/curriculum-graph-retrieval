"""Matched synthetic learner-state overlays for controlled experiments.

The profiles in this module are *inputs* to the retrieval system.  They are not
estimates inferred from real learner data.  P1/P4 and P2/P3 are matched on
their CEFR ceiling and differ only in node-level weaknesses, which makes
same-level counterfactual personalization tests possible.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = ROOT / "data" / "graph.json"
ORDER = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}

PROFILE_LABELS = {
    "P1": "A2_profile_alpha",
    "P4": "A2_profile_beta",
    "P2": "B1_profile_alpha",
    "P3": "B1_profile_beta",
}

TARGET = {
    "P1": "A2",
    "P4": "A2",
    "P2": "B1",
    "P3": "B1",
}

COUNTERFACTUAL_PAIR = {
    "P1": "P4",
    "P4": "P1",
    "P2": "P3",
    "P3": "P2",
}

# Each matched pair has disjoint declared weaknesses but the same CEFR ceiling.
# Lexical weaknesses span the five authored lesson domains in the graph.
WEAK_GRAMMAR = {
    "P1": {"gram:past_simple", "gram:comparative"},
    "P4": {"gram:present_continuous", "gram:future_going_to"},
    "P2": {"gram:passive", "gram:articles_definite_indefinite"},
    "P3": {"gram:relative_clause_subject", "gram:present_perfect"},
}

WEAK_LEXICAL = {
    "P1": {
        "lex:cafe.n",
        "lex:menu.n",
        "lex:customer.n",
        "lex:order.v",
        "lex:direction.n",
        "lex:hotel.n",
        "lex:interview.n",
        "lex:apartment.n",
        "lex:manager.n",
    },
    "P4": {
        "lex:coffee.n",
        "lex:receipt.n",
        "lex:serve.v",
        "lex:appointment.n",
        "lex:train.n",
        "lex:rent.v",
    },
    "P2": {
        "lex:cafe.n",
        "lex:menu.n",
        "lex:customer.n",
        "lex:order.v",
        "lex:reservation.n",
        "lex:service.n",
        "lex:request.v",
        "lex:direction.n",
        "lex:nearby.adv",
        "lex:interview.n",
        "lex:experience.n",
        "lex:apartment.n",
        "lex:manager.n",
    },
    "P3": {
        "lex:coffee.n",
        "lex:receipt.n",
        "lex:serve.v",
        "lex:hotel.n",
        "lex:available.adj",
        "lex:confirm.v",
        "lex:appointment.n",
        "lex:train.n",
        "lex:depart.v",
        "lex:recommend.v",
        "lex:rent.v",
    },
}

WEAK = {
    profile: WEAK_GRAMMAR[profile] | WEAK_LEXICAL[profile]
    for profile in PROFILE_LABELS
}


def _load_nodes() -> dict[str, dict[str, Any]]:
    payload = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    return {node["id"]: node for node in payload["nodes"]}


def _base_belief(target_cefr: str, node: dict[str, Any]) -> float:
    """Assign a common proficiency surface before profile-specific overrides."""

    level = node.get("cefr")
    if level is None:
        return 1.0
    if level not in ORDER:
        return 0.0
    if ORDER[level] < ORDER[target_cefr]:
        return 0.9
    if level == target_cefr:
        # Matched profiles treat the target-level curriculum as mastered except
        # for their declared weaknesses. This makes the counterfactual frontier
        # depend on learner state rather than on a shared pool of generic items.
        return 0.8
    return 0.05


def build_profiles() -> dict[str, dict[str, float]]:
    nodes = _load_nodes()
    profiles: dict[str, dict[str, float]] = {profile: {} for profile in PROFILE_LABELS}
    for profile in profiles:
        target_cefr = TARGET[profile]
        for node_id, node in nodes.items():
            belief = _base_belief(target_cefr, node)
            if node_id in WEAK[profile]:
                belief = 0.25
            profiles[profile][node_id] = belief
    return profiles


PROFILES = build_profiles()


def resolve_profile(profile: str) -> str:
    if profile in PROFILES:
        return profile
    for code, label in PROFILE_LABELS.items():
        if profile == label:
            return code
    raise KeyError(f"unknown profile: {profile}")


def paired_profile(profile: str) -> str:
    return COUNTERFACTUAL_PAIR[resolve_profile(profile)]


def get_profile(profile: str) -> tuple[dict[str, float], set[str], str]:
    code = resolve_profile(profile)
    return PROFILES[code], WEAK[code], TARGET[code]
