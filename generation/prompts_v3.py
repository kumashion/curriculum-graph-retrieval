"""Shared prompt and output contract for the v3 experiment.

Both experimental arms use exactly the same system, style, role, CEFR, and
format instructions.  The only condition-dependent prompt content is the
pedagogical-target block.
"""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any


V3_CONDITIONS = ("cefr_only", "graph_targets")

V3_OUTPUT_CONTRACT: dict[str, Any] = {
    "schema_version": 2,
    "nonempty_turn_count": 12,
    "speaker_labels": ["A", "B"],
    "first_speaker": "A",
    "alternate_speakers": True,
    "allow_blank_lines": False,
    "output_only_dialogue": True,
    "preserve_raw_model_text": True,
    "normalize_apostrophes_in_review_display": True,
}

V3_DIALOGUE_FORMAT = (
    "Write exactly 12 non-empty lines, with one speaker turn per line. "
    "Line 1 must begin with 'A:', line 2 with 'B:', and the labels must "
    "alternate through line 12. Every turn must contain text after its label. "
    "Do not include blank lines, headings, numbering, bullets, Markdown, code "
    "fences, or any unlabeled text. Use only the straight ASCII apostrophe (') "
    "and never use curly or typographic apostrophes."
)

V3_SYSTEM = (
    "You generate short English dialogues for second-language practice. "
    "Follow the requested proficiency ceiling, plan one coherent interaction, "
    "and keep each speaker's role consistent from beginning to end. Prefer "
    "idiomatic everyday English and output only the dialogue. "
    + V3_DIALOGUE_FORMAT
)

DEFAULT_ROLE_GUIDANCE = (
    "Choose exactly two participants whose roles fit the scenario. Keep each "
    "speaker in the same role and do not introduce speech from a third participant."
)

SCENARIO_ROLE_GUIDANCE = {
    "attending a medical appointment": (
        "Choose either a patient and receptionist for check-in only, or a patient "
        "and clinician for the consultation. A receptionist must not diagnose, "
        "prescribe, give clinical advice, or turn into the clinician."
    ),
    "handling a public-transport delay": (
        "Keep A and B as the same two participants throughout. If both are "
        "passengers, they may discuss signs, apps, and announcements, but neither "
        "speaker may voice or impersonate an off-stage staff member."
    ),
}

V3_USER = """Scenario: "{scenario}"
Target CEFR ceiling: {target_cefr}
ROLE GUIDANCE: {role_guidance}
TARGETS FOR ONE NATURAL USE: {target_block}
When targets are listed, target coverage is binary, not a drill. First plan the
scenario interaction, then fit each target only into a turn that the interaction already needs.
Use each vocabulary target in one natural place. Put one clear instance of the grammar target in
exactly one speaker turn. Once a target is covered, do not deliberately demonstrate it again;
repeat it only if the interaction itself makes repetition unavoidable. Never invent a detour,
prior event, prediction, comparison, description, unsupported assumption, or extra closing line
solely to make a target possible. A target-bearing turn must be a complete, idiomatic reply that
advances the current exchange. The other speaker must not echo or extend the grammar example.
After the one grammar instance, prefer an equally natural alternative form in later turns. Before
answering, silently check these one-use rules; do not output the check. When the target block is
none, write the same kind of dialogue without additional pedagogical targets.
Write a natural dialogue between speakers A and B, staying at or below {target_cefr}. Keep each
speaker's role stable throughout the interaction. Do not add a sentence only to demonstrate a
target or explain the exercise. Prefer idiomatic everyday English. Output only the dialogue.
""" + V3_DIALOGUE_FORMAT


def frozen_v3_output_contract() -> dict[str, Any]:
    """Return a defensive copy of the only accepted v3 output contract."""

    return deepcopy(V3_OUTPUT_CONTRACT)


def validate_v3_output_contract(value: Any) -> dict[str, Any]:
    """Reject any output-policy drift and return a defensive copy."""

    valid = (
        type(value) is dict
        and set(value) == set(V3_OUTPUT_CONTRACT)
        and type(value.get("schema_version")) is int
        and value.get("schema_version") == 2
        and type(value.get("nonempty_turn_count")) is int
        and value.get("nonempty_turn_count") == 12
        and type(value.get("speaker_labels")) is list
        and value.get("speaker_labels") == ["A", "B"]
        and all(type(item) is str for item in value.get("speaker_labels", []))
        and type(value.get("first_speaker")) is str
        and value.get("first_speaker") == "A"
        and all(
            type(value.get(field)) is bool
            and value.get(field) is V3_OUTPUT_CONTRACT[field]
            for field in (
                "alternate_speakers",
                "allow_blank_lines",
                "output_only_dialogue",
                "preserve_raw_model_text",
                "normalize_apostrophes_in_review_display",
            )
        )
    )
    if not valid:
        raise ValueError("v3 output_contract must exactly match the frozen contract")
    return frozen_v3_output_contract()


def validate_v3_dialogue_content(
    content: str,
    output_contract: dict[str, Any] | None = None,
) -> bool:
    """Validate raw dialogue structure without normalizing or rewriting it."""

    contract = validate_v3_output_contract(
        V3_OUTPUT_CONTRACT if output_contract is None else output_contract
    )
    return validate_v3_dialogue_structure(content, contract)


def validate_v3_dialogue_structure(
    content: str,
    output_contract: dict[str, Any] | None = None,
) -> bool:
    """Validate turn count/labels independently of the punctuation policy."""

    contract = validate_v3_output_contract(
        V3_OUTPUT_CONTRACT if output_contract is None else output_contract
    )
    if not isinstance(content, str) or not content.strip():
        return False
    lines = content.splitlines()
    if len(lines) != contract["nonempty_turn_count"]:
        return False
    if not contract["allow_blank_lines"] and any(not line.strip() for line in lines):
        return False
    labels = contract["speaker_labels"]
    first_index = labels.index(contract["first_speaker"])
    for index, line in enumerate(lines):
        expected = labels[(first_index + index) % len(labels)]
        # A turn must contain non-whitespace text after the exact speaker label.
        if re.fullmatch(rf"{re.escape(expected)}:\s*\S.*", line) is None:
            return False
    return True


def _ascii_apostrophes(value: Any) -> str:
    return (
        str(value)
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u02bc", "'")
        .replace("\uff07", "'")
    )


def _format_target(node: dict[str, Any]) -> str:
    node_id = node.get("id")
    label = node.get("label", node_id)
    gloss = node.get("gloss", "")
    if not isinstance(node_id, str) or not node_id:
        raise ValueError("v3 target must have a non-empty id")
    # Graph ids and lexical CEFR metadata remain in provenance but are excluded
    # from the model prompt. The grammar gloss states the intended construction.
    formatted_label = _ascii_apostrophes(label)
    if node.get("kind") == "lexical" or not gloss:
        return formatted_label
    formatted = f"{formatted_label}: {_ascii_apostrophes(gloss)}"
    if node_id == "gram:passive":
        formatted += (
            " One-use constraint: write only one passive clause; express any "
            "later information with active clauses."
        )
    return formatted


def validate_three_target_lesson(
    lesson: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return the two lexical and one grammar targets or reject the lesson."""

    if not isinstance(lesson, dict) or not isinstance(lesson.get("targets"), list):
        raise ValueError("v3 graph lesson must contain a targets list")
    targets = lesson["targets"]
    lexical = [node for node in targets if node.get("kind") == "lexical"]
    grammar = [node for node in targets if node.get("kind") == "grammatical"]
    if len(targets) != 3 or len(lexical) != 2 or len(grammar) != 1:
        raise ValueError("v3 graph lesson must contain exactly 2 lexical and 1 grammatical target")
    ids = [node.get("id") for node in targets]
    if any(not isinstance(node_id, str) or not node_id for node_id in ids):
        raise ValueError("v3 graph lesson target ids must be non-empty strings")
    if len(set(ids)) != 3:
        raise ValueError("v3 graph lesson targets must be unique")
    return lexical, grammar[0]


def _target_block(condition: str, lesson: dict[str, Any]) -> str:
    if condition == "cefr_only":
        return "none"
    if condition != "graph_targets":
        raise ValueError(f"unknown v3 condition: {condition}")
    lexical, grammar = validate_three_target_lesson(lesson)
    return "Vocabulary: " + "; ".join(
        _format_target(node) for node in lexical
    ) + ". Grammar: " + _format_target(grammar) + "."


def v3_condition_messages(
    condition: str,
    scenario: str,
    target_cefr: str,
    lesson: dict[str, Any],
) -> list[dict[str, str]]:
    content = V3_USER.format(
        scenario=scenario,
        target_cefr=target_cefr,
        role_guidance=SCENARIO_ROLE_GUIDANCE.get(
            scenario, DEFAULT_ROLE_GUIDANCE
        ),
        target_block=_target_block(condition, lesson),
    )
    return [
        {"role": "system", "content": V3_SYSTEM},
        {"role": "user", "content": content},
    ]


def graph_targets_messages(
    scenario: str,
    target_cefr: str,
    lesson: dict[str, Any],
) -> list[dict[str, str]]:
    return v3_condition_messages("graph_targets", scenario, target_cefr, lesson)


def v3_messages_for(
    condition: str,
    scenario: str,
    target_cefr: str,
    graph_lesson: dict[str, Any],
) -> tuple[list[dict[str, str]], dict[str, Any] | None]:
    messages = v3_condition_messages(condition, scenario, target_cefr, graph_lesson)
    visible = graph_lesson if condition == "graph_targets" else None
    return messages, visible
