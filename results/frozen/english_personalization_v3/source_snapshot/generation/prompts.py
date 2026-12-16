"""Prompt templates for the controlled personalization ablation."""

from __future__ import annotations

from typing import Any


SCENARIOS = [
    "ordering at a cafe",
    "asking for directions",
    "checking into a hotel",
    "a job interview small-talk",
    "renting an apartment",
]

CONDITIONS = [
    "cefr_only",
    "profile_prompt",
    "target_list",
    "full_kg",
    "wrong_profile",
]

DIALOGUE_FORMAT = (
    "Write exactly 12 non-empty lines, one speaker turn per line. "
    "Line 1 must begin with 'A:', line 2 with 'B:', and the labels must "
    "alternate through line 12. Do not include blank lines, headings, "
    "numbering, bullets, Markdown, code fences, or any unlabeled text."
)

COMMON_SYSTEM = (
    "You generate short English dialogues for second-language practice. "
    "Follow the requested proficiency ceiling and output only the dialogue. "
    + DIALOGUE_FORMAT
)

BASE_USER = """Scenario: "{scenario}"
Target CEFR ceiling: {target_cefr}
Write a natural dialogue between speakers A and B. Keep the vocabulary and grammar appropriate
for a learner at or below {target_cefr}. Output only the dialogue.
""" + DIALOGUE_FORMAT

PROFILE_USER = """Scenario: "{scenario}"
Target CEFR ceiling: {target_cefr}
Learner profile: the learner's known weak vocabulary and grammar are: {weakness_summary}
Choose a small, scenario-appropriate subset of those weaknesses to practise naturally. Write a
dialogue between speakers A and B, staying at or below {target_cefr}. Output only the dialogue.
""" + DIALOGUE_FORMAT

TARGET_LIST_USER = """Scenario: "{scenario}"
Target CEFR ceiling: {target_cefr}
Use every pedagogical target below at least once, naturally and with the intended meaning or form.
TARGET VOCABULARY: {lex_targets_with_gloss}
TARGET GRAMMAR: {gram_targets_with_gloss}
Write a natural dialogue between speakers A and B, staying at or below {target_cefr}. Output only
the dialogue.
""" + DIALOGUE_FORMAT

GRAPH_CONTEXT_USER = """Scenario: "{scenario}"
Target CEFR ceiling: {target_cefr}
Use every pedagogical target below at least once, naturally and with the intended meaning or form.
TARGET VOCABULARY: {lex_targets_with_gloss}
TARGET GRAMMAR: {gram_targets_with_gloss}
CURRICULUM GRAPH CONTEXT (guidance, not additional mandatory targets): {support_summary}
Write a natural dialogue between speakers A and B, staying at or below {target_cefr}. Output only
the dialogue.
""" + DIALOGUE_FORMAT


def cefr_only_messages(scenario: str, target_cefr: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": COMMON_SYSTEM},
        {"role": "user", "content": BASE_USER.format(scenario=scenario, target_cefr=target_cefr)},
    ]


def profile_messages(
    scenario: str,
    target_cefr: str,
    weakness_summary: str,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": COMMON_SYSTEM},
        {
            "role": "user",
            "content": PROFILE_USER.format(
                scenario=scenario,
                target_cefr=target_cefr,
                weakness_summary=weakness_summary,
            ),
        },
    ]


def _format_nodes(nodes: list[dict[str, Any]], kind: str) -> str:
    rows = []
    for node in nodes:
        if node.get("kind") != kind:
            continue
        rows.append(f"{node['id']} - {node.get('label', node['id'])}: {node.get('gloss', '')}")
    return "; ".join(rows) if rows else "(none)"


def weakness_summary(nodes: list[dict[str, Any]]) -> str:
    return _format_nodes(nodes, "lexical") + " | " + _format_nodes(nodes, "grammatical")


def _support_summary(lesson: dict[str, Any]) -> str:
    supports = [
        f"{node['id']} - {node.get('label', node['id'])}: {node.get('gloss', '')}"
        for node in lesson.get("support", [])
        if node.get("kind") in {"lexical", "grammatical"}
    ]
    relations = [
        f"{edge['source']} -{edge['rel']}-> {edge['target']}"
        for edge in lesson.get("relations", [])
    ]
    parts = []
    if supports:
        parts.append("Support: " + "; ".join(supports[:12]))
    if relations:
        parts.append("Relations: " + "; ".join(relations[:20]))
    return " | ".join(parts) if parts else "(none)"


def target_list_messages(
    scenario: str,
    target_cefr: str,
    lesson: dict[str, Any],
) -> list[dict[str, str]]:
    targets = lesson.get("targets", [])
    return [
        {"role": "system", "content": COMMON_SYSTEM},
        {
            "role": "user",
            "content": TARGET_LIST_USER.format(
                scenario=scenario,
                target_cefr=target_cefr,
                lex_targets_with_gloss=_format_nodes(targets, "lexical"),
                gram_targets_with_gloss=_format_nodes(targets, "grammatical"),
            ),
        },
    ]


def graph_context_messages(
    scenario: str,
    target_cefr: str,
    lesson: dict[str, Any],
) -> list[dict[str, str]]:
    targets = lesson.get("targets", [])
    return [
        {"role": "system", "content": COMMON_SYSTEM},
        {
            "role": "user",
            "content": GRAPH_CONTEXT_USER.format(
                scenario=scenario,
                target_cefr=target_cefr,
                lex_targets_with_gloss=_format_nodes(targets, "lexical"),
                gram_targets_with_gloss=_format_nodes(targets, "grammatical"),
                support_summary=_support_summary(lesson),
            ),
        },
    ]


# Backward-compatible aliases for the original two-condition CLI.
plain_messages = cefr_only_messages
grounded_messages = graph_context_messages
