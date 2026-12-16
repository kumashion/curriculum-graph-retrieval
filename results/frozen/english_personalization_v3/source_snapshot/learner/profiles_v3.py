"""Matched synthetic learner-state overlays for the v3 robustness study.

These profiles are deliberately synthetic stress cases, not observations from
real learners.  Each matched pair shares one CEFR-specific base mastery
surface.  The overlays change only declared lexical/grammar weaknesses and,
for the two prerequisite-gap pairs, one encoded prerequisite belief.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = ROOT / "data" / "graph.json"
V3_SCENARIO_PATH = ROOT / "data" / "v3_scenarios.json"
ORDER = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}

V3_PROFILE_PAIRS = (
    ("V3_A2_OA", "V3_A2_OB"),
    ("V3_A2_SA", "V3_A2_SB"),
    ("V3_B1_OA", "V3_B1_OB"),
    ("V3_B1_SA", "V3_B1_SB"),
)

_PAIR_METADATA = {
    "V3_A2_OA": ("A2_ordinary", "alpha", "A2", "ordinary"),
    "V3_A2_OB": ("A2_ordinary", "beta", "A2", "ordinary"),
    "V3_A2_SA": ("A2_prerequisite_gap", "alpha", "A2", "prerequisite_gap"),
    "V3_A2_SB": ("A2_prerequisite_gap", "beta", "A2", "prerequisite_gap"),
    "V3_B1_OA": ("B1_ordinary", "alpha", "B1", "ordinary"),
    "V3_B1_OB": ("B1_ordinary", "beta", "B1", "ordinary"),
    "V3_B1_SA": ("B1_prerequisite_gap", "alpha", "B1", "prerequisite_gap"),
    "V3_B1_SB": ("B1_prerequisite_gap", "beta", "B1", "prerequisite_gap"),
}

V3_COUNTERFACTUAL_PAIR = {
    profile: counterpart
    for left, right in V3_PROFILE_PAIRS
    for profile, counterpart in ((left, right), (right, left))
}

V3_PROFILE_LABELS = {
    profile: f"{target_cefr}_synthetic_{pair_role}_{stratum}"
    for profile, (_, pair_role, target_cefr, stratum) in _PAIR_METADATA.items()
}


def _scenario_payload() -> dict[str, Any]:
    return json.loads(V3_SCENARIO_PATH.read_text(encoding="utf-8"))


V3_SCENARIOS = tuple(row["label"] for row in _scenario_payload()["scenarios"])

# Two globally disjoint lexical weakness roles give every profile exactly two
# eligible scenario-linked lexical targets.  The roles are reused across
# independent ordinary/stress pairs but never overlap within a matched pair.
_LEXICAL_BY_ROLE = {
    "alpha": {
        "lex:cafe.n",
        "lex:menu.n",
        "lex:direction.n",
        "lex:map.n",
        "lex:hotel.n",
        "lex:room.n",
        "lex:job.n",
        "lex:interview.n",
        "lex:apartment.n",
        "lex:rent.v",
        "lex:buy.v",
        "lex:item.n",
        "lex:doctor.n",
        "lex:medicine.n",
        "lex:bus.n",
        "lex:delay.n",
        "lex:weekend.n",
        "lex:plan.n",
        "lex:meeting.n",
        "lex:schedule.n",
    },
    "beta": {
        "lex:coffee.n",
        "lex:order.v",
        "lex:street.n",
        "lex:turn.v",
        "lex:key.n",
        "lex:guest.n",
        "lex:company.n",
        "lex:experience.n",
        "lex:bedroom.n",
        "lex:kitchen.n",
        "lex:return.v",
        "lex:price.n",
        "lex:appointment.n",
        "lex:health.n",
        "lex:train.n",
        "lex:ticket.n",
        "lex:friend.n",
        "lex:movie.n",
        "lex:office.n",
        "lex:email.n",
    },
}

_GRAMMAR_WEAKNESSES = {
    "V3_A2_OA": {"gram:past_simple"},
    "V3_A2_OB": {"gram:future_going_to"},
    "V3_A2_SA": {"gram:adverbs_of_frequency", "gram:comparative"},
    "V3_A2_SB": {"gram:future_going_to", "gram:past_simple"},
    "V3_B1_OA": {"gram:passive"},
    "V3_B1_OB": {"gram:relative_clause_subject"},
    "V3_B1_SA": {"gram:past_continuous", "gram:relative_clause_subject"},
    "V3_B1_SB": {"gram:passive", "gram:question_tag"},
}

# A gap is below the learnable target band, so it can block a dependent target
# without itself becoming an alternative frontier target.
_UNMASTERED_PREREQUISITES = {
    "V3_A2_OA": set(),
    "V3_A2_OB": set(),
    "V3_A2_SA": {"gram:present_simple"},
    "V3_A2_SB": {"gram:be_verb_predicative"},
    "V3_B1_OA": set(),
    "V3_B1_OB": set(),
    "V3_B1_SA": {"gram:past_simple"},
    "V3_B1_SB": {"gram:transitive_svo"},
}

_STRESS_TARGETS = {
    "V3_A2_SA": ("gram:adverbs_of_frequency", "gram:comparative"),
    "V3_A2_SB": ("gram:future_going_to", "gram:past_simple"),
    "V3_B1_SA": ("gram:past_continuous", "gram:relative_clause_subject"),
    "V3_B1_SB": ("gram:passive", "gram:question_tag"),
}


def _load_nodes() -> dict[str, dict[str, Any]]:
    payload = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    return {node["id"]: node for node in payload["nodes"]}


def _base_belief(target_cefr: str, node: dict[str, Any]) -> float:
    level = node.get("cefr")
    if level is None:
        return 1.0
    if level not in ORDER:
        return 0.0
    if ORDER[level] < ORDER[target_cefr]:
        return 0.9
    if level == target_cefr:
        return 0.8
    return 0.05


def _build_base_surfaces() -> dict[str, dict[str, float]]:
    nodes = _load_nodes()
    return {
        target_cefr: {
            node_id: _base_belief(target_cefr, node)
            for node_id, node in nodes.items()
        }
        for target_cefr in ("A2", "B1")
    }


V3_BASE_BELIEFS = _build_base_surfaces()


def _build_profiles() -> dict[str, dict[str, Any]]:
    nodes = _load_nodes()
    profiles: dict[str, dict[str, Any]] = {}
    for profile_id, (pair_id, pair_role, target_cefr, stratum) in _PAIR_METADATA.items():
        lexical = frozenset(_LEXICAL_BY_ROLE[pair_role])
        grammar = frozenset(_GRAMMAR_WEAKNESSES[profile_id])
        weak_nodes = lexical | grammar
        gaps = frozenset(_UNMASTERED_PREREQUISITES[profile_id])
        missing = sorted((weak_nodes | gaps) - nodes.keys())
        if missing:
            raise ValueError(f"v3 profile {profile_id} references unknown nodes: {missing}")
        if any(nodes[node_id].get("kind") != "lexical" for node_id in lexical):
            raise ValueError(f"v3 profile {profile_id} has a non-lexical lexical weakness")
        if any(nodes[node_id].get("kind") != "grammatical" for node_id in grammar | gaps):
            raise ValueError(f"v3 profile {profile_id} has a non-grammar grammar overlay")
        beliefs = dict(V3_BASE_BELIEFS[target_cefr])
        for node_id in weak_nodes:
            beliefs[node_id] = 0.25
        if profile_id in _STRESS_TARGETS:
            blocked_target, safe_alternative = _STRESS_TARGETS[profile_id]
            # The flat ranker reasonably prioritizes the larger observed gap;
            # the graph selector alone knows that this target is premature.
            beliefs[blocked_target] = 0.20
            beliefs[safe_alternative] = 0.30
        for node_id in gaps:
            beliefs[node_id] = 0.05
        profiles[profile_id] = {
            "id": profile_id,
            "label": V3_PROFILE_LABELS[profile_id],
            "pair_id": pair_id,
            "pair_role": pair_role,
            "target_cefr": target_cefr,
            "stratum": stratum,
            "base_surface_id": f"{target_cefr}_shared_mastery_surface_v3",
            "beliefs": beliefs,
            "weak_nodes": weak_nodes,
            "lexical_weaknesses": lexical,
            "grammar_weaknesses": grammar,
            "unmastered_prerequisites": gaps,
            "stress_blocked_target": (
                _STRESS_TARGETS[profile_id][0]
                if profile_id in _STRESS_TARGETS
                else None
            ),
            "stress_safe_alternative": (
                _STRESS_TARGETS[profile_id][1]
                if profile_id in _STRESS_TARGETS
                else None
            ),
            "stress_blocked_belief": 0.20 if profile_id in _STRESS_TARGETS else None,
            "stress_safe_belief": 0.30 if profile_id in _STRESS_TARGETS else None,
        }
    return profiles


V3_PROFILES = _build_profiles()
V3_TARGET = {
    profile_id: profile["target_cefr"]
    for profile_id, profile in V3_PROFILES.items()
}
V3_WEAK = {
    profile_id: profile["weak_nodes"]
    for profile_id, profile in V3_PROFILES.items()
}


def resolve_v3_profile(profile: str) -> str:
    if profile in V3_PROFILES:
        return profile
    for profile_id, label in V3_PROFILE_LABELS.items():
        if profile == label:
            return profile_id
    raise KeyError(f"unknown v3 profile: {profile}")


def paired_v3_profile(profile: str) -> str:
    return V3_COUNTERFACTUAL_PAIR[resolve_v3_profile(profile)]


def get_v3_profile(profile: str) -> dict[str, Any]:
    return V3_PROFILES[resolve_v3_profile(profile)]
