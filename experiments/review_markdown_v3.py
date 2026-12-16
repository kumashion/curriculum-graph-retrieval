"""Canonical plain-Markdown instrument for the v3 dialogue review."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


PLAIN_REVIEW_FORMAT = "canonical_plain_markdown"
PLAIN_REVIEW_VERSION = "v3-dialogue-review-plain-1"
TARGET_JUDGMENT_FIELD = "human_target_indicator"
ORDINAL_LABELS = (
    ("Naturalness", "naturalness_rating_1to5"),
    ("Coherence", "coherence_rating_1to5"),
    ("Scenario fit", "scenario_fit_rating_1to5"),
    ("Level appropriateness", "level_appropriateness_rating_1to5"),
)

_ITEM_MARKER = re.compile(r"^<!-- ITEM: (V3A\d{4}) -->$", re.MULTILINE)
_ITEM_HEADING = re.compile(r"^## (\d+)\. (V3A\d{4})$", re.MULTILINE)
_TARGET_MARKER = re.compile(
    r"^<!-- TARGET: (V3A\d{4}T\d{2}) -->$", re.MULTILINE
)
_TARGET_HEADING = re.compile(
    r"^#### (V3A\d{4}T\d{2}) - (.+) \((lexical|grammatical)\)$",
    re.MULTILINE,
)
_REVIEWER_MARKER = re.compile(
    r"^<!-- FRONTIERRAG_V3_REVIEWER: (R[12]) -->$", re.MULTILINE
)
_ORDINAL_LINE = re.compile(
    r"^- (Naturalness|Coherence|Scenario fit|Level appropriateness) "
    r"\(1-5\): (TODO|\S+)$",
    re.MULTILINE,
)
_TARGET_LINE = re.compile(
    r"^- Correct and natural realization \(0/1\): (TODO|\S+)$",
    re.MULTILINE,
)
_NOTES_LINE = re.compile(r"^- Notes \(optional\):(.*)$", re.MULTILINE)


def _normal_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_text(path: Path) -> str:
    try:
        return _normal_newlines(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"invalid UTF-8 v3 review Markdown: {path}") from error


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def render_v3_review_markdown(packet: dict[str, Any]) -> str:
    reviewer_id = packet.get("reviewer_id")
    if reviewer_id not in {"R1", "R2"}:
        raise ValueError("v3 Markdown packet reviewer_id must be R1 or R2")
    lines = [
        f"# FrontierRAG v3 dialogue review - {reviewer_id}",
        "",
        f"<!-- FRONTIERRAG_V3_REVIEWER: {reviewer_id} -->",
        "",
        "Use a plain text or Markdown editor. Replace every unfinished rating placeholder below with an allowed integer; the editor Find command can locate the remaining placeholders.",
        "",
        "- Dialogue ratings use 1-5: 1 = clearly poor/unusable, 3 = usable with a noticeable problem, 5 = fully natural/coherent/fitting/level-appropriate.",
        "- Each target uses one binary judgment: 1 only when it is present, correct, and natural in context; otherwise 0.",
        "- Judge only the visible dialogue. Do not infer the hidden system condition or learner profile.",
        "- Work independently. No practice questions, calibration meeting, or discussion with the other reviewer is required.",
        "- Do not edit IDs, prompts, dialogue text, target descriptions, or HTML comments.",
        "",
    ]
    for number, item in enumerate(packet.get("items", []), start=1):
        annotation_id = item["annotation_id"]
        lines.extend(
            [
                f"<!-- ITEM: {annotation_id} -->",
                f"## {number}. {annotation_id}",
                "",
                f"**Scenario:** {item['scenario']}",
                "",
                f"**CEFR ceiling:** {item['evaluation_cefr']}",
                "",
                "```text",
                item["dialogue"],
                "```",
                "",
                "### Dialogue ratings",
                "",
                "- Naturalness (1-5): TODO",
                "- Coherence (1-5): TODO",
                "- Scenario fit (1-5): TODO",
                "- Level appropriateness (1-5): TODO",
                "- Notes (optional):",
                "",
                "### Target decisions",
                "",
            ]
        )
        for target in item["targets"]:
            target_id = target["target_annotation_id"]
            lines.extend(
                [
                    f"<!-- TARGET: {target_id} -->",
                    f"#### {target_id} - {target['target_label']} ({target['target_kind']})",
                    "",
                    f"**Gloss:** {target.get('target_gloss', '')}",
                    "",
                    "- Correct and natural realization (0/1): TODO",
                    "- Notes (optional):",
                    "",
                ]
            )
        lines.extend(["---", ""])
    return "\n".join(lines) + "\n"


def _mutable_skeleton(text: str) -> str:
    text = _ORDINAL_LINE.sub(
        lambda match: f"- {match.group(1)} (1-5): <RATING>", text
    )
    text = _TARGET_LINE.sub(
        "- Correct and natural realization (0/1): <RATING>", text
    )
    return _NOTES_LINE.sub("- Notes (optional): <NOTE>", text)


def _integer(value: str, lower: int, upper: int, label: str) -> int:
    if not re.fullmatch(r"\d+", value):
        raise ValueError(f"{label} must be an integer in {lower}..{upper}")
    parsed = int(value)
    if not lower <= parsed <= upper:
        raise ValueError(f"{label} must be an integer in {lower}..{upper}")
    return parsed


def _parse_completed_review(
    text: str,
    *,
    reviewer_id: str,
    expected_item_count: int,
    expected_target_count: int,
) -> dict[str, Any]:
    if _REVIEWER_MARKER.findall(text) != [reviewer_id]:
        raise ValueError(f"v3 Markdown reviewer marker is invalid: {reviewer_id}")
    if re.search(r"\bTODO\b", text):
        raise ValueError("completed v3 review Markdown still contains TODO")
    item_starts = list(_ITEM_MARKER.finditer(text))
    if len(item_starts) != expected_item_count:
        raise ValueError(
            f"completed v3 review must contain {expected_item_count} items"
        )
    outputs: dict[str, dict[str, Any]] = {}
    targets: dict[str, dict[str, Any]] = {}
    public_items: list[dict[str, Any]] = []
    for index, start in enumerate(item_starts):
        stop = item_starts[index + 1].start() if index + 1 < len(item_starts) else len(text)
        block = text[start.start() : stop]
        annotation_id = start.group(1)
        headings = _ITEM_HEADING.findall(block)
        if headings != [(str(index + 1), annotation_id)]:
            raise ValueError(f"v3 Markdown item heading is invalid: {annotation_id}")
        scenario_match = re.search(r"^\*\*Scenario:\*\* (.+)$", block, re.MULTILINE)
        cefr_match = re.search(r"^\*\*CEFR ceiling:\*\* (\S+)$", block, re.MULTILINE)
        dialogue_match = re.search(r"^```text\n(.*?)\n```$", block, re.MULTILINE | re.DOTALL)
        if not scenario_match or not cefr_match or not dialogue_match:
            raise ValueError(f"v3 Markdown item content is incomplete: {annotation_id}")
        target_heading = block.find("### Target decisions")
        if target_heading < 0:
            raise ValueError(f"v3 Markdown target section is missing: {annotation_id}")
        dialogue_section = block[:target_heading]
        ordinal = _ORDINAL_LINE.findall(dialogue_section)
        if [label for label, _ in ordinal] != [label for label, _ in ORDINAL_LABELS]:
            raise ValueError(f"v3 Markdown ordinal fields are invalid: {annotation_id}")
        output_notes = _NOTES_LINE.findall(dialogue_section)
        if len(output_notes) != 1:
            raise ValueError(f"v3 Markdown output notes field is invalid: {annotation_id}")
        output_row: dict[str, Any] = {
            "annotation_id": annotation_id,
            "reviewer_notes": output_notes[0].strip(),
        }
        field_by_label = dict(ORDINAL_LABELS)
        for label, value in ordinal:
            field = field_by_label[label]
            output_row[field] = _integer(value, 1, 5, f"{annotation_id}/{field}")
        if annotation_id in outputs:
            raise ValueError(f"duplicate v3 Markdown item id: {annotation_id}")
        outputs[annotation_id] = output_row

        target_starts = list(_TARGET_MARKER.finditer(block))
        public_targets: list[dict[str, Any]] = []
        for target_index, target_start in enumerate(target_starts):
            target_stop = (
                target_starts[target_index + 1].start()
                if target_index + 1 < len(target_starts)
                else len(block)
            )
            target_block = block[target_start.start() : target_stop]
            target_id = target_start.group(1)
            expected_target_id = f"{annotation_id}T{target_index + 1:02d}"
            if target_id != expected_target_id:
                raise ValueError(f"v3 Markdown target order is invalid: {target_id}")
            heading = _TARGET_HEADING.findall(target_block)
            gloss = re.findall(r"^\*\*Gloss:\*\* (.*)$", target_block, re.MULTILINE)
            values = _TARGET_LINE.findall(target_block)
            notes = _NOTES_LINE.findall(target_block)
            if (
                len(heading) != 1
                or heading[0][0] != target_id
                or len(gloss) != 1
                or len(values) != 1
                or len(notes) != 1
            ):
                raise ValueError(f"v3 Markdown target block is invalid: {target_id}")
            if target_id in targets:
                raise ValueError(f"duplicate v3 Markdown target id: {target_id}")
            targets[target_id] = {
                "target_annotation_id": target_id,
                TARGET_JUDGMENT_FIELD: _integer(
                    values[0], 0, 1, f"{target_id}/{TARGET_JUDGMENT_FIELD}"
                ),
                "reviewer_notes": notes[0].strip(),
            }
            public_targets.append(
                {
                    "target_annotation_id": target_id,
                    "target_label": heading[0][1],
                    "target_kind": heading[0][2],
                    "target_gloss": gloss[0],
                }
            )
        if len(target_starts) * expected_item_count != expected_target_count:
            raise ValueError(f"v3 Markdown target count per item is invalid: {annotation_id}")
        public_items.append(
            {
                "annotation_id": annotation_id,
                "scenario": scenario_match.group(1),
                "evaluation_cefr": cefr_match.group(1),
                "dialogue": dialogue_match.group(1),
                "targets": public_targets,
            }
        )
    if len(targets) != expected_target_count:
        raise ValueError(
            f"completed v3 review must contain {expected_target_count} targets"
        )
    return {"outputs": outputs, "targets": targets, "public_items": public_items}


def parse_completed_v3_markdown_against_template(
    path: Path,
    *,
    reviewer_id: str,
    template_path: Path,
    expected_item_count: int = 80,
    expected_target_count: int = 480,
) -> dict[str, Any]:
    """Strict low-level validation requiring no private packet."""

    template = _read_text(template_path)
    completed = _read_text(path)
    if _mutable_skeleton(template) != _mutable_skeleton(completed):
        raise ValueError(
            f"completed v3 review changed immutable template content: {path}"
        )
    parsed = _parse_completed_review(
        completed,
        reviewer_id=reviewer_id,
        expected_item_count=expected_item_count,
        expected_target_count=expected_target_count,
    )
    parsed.update(
        {
            "path": path,
            "template_path": template_path,
            "source_format": PLAIN_REVIEW_FORMAT,
            "source_version": PLAIN_REVIEW_VERSION,
        }
    )
    return parsed


def validate_completed_v3_markdown_review(
    path: Path,
    *,
    reviewer_id: str,
    template_path: Path,
    packet: dict[str, Any],
) -> dict[str, Any]:
    """Validate ratings against both the immutable template and private packet."""

    items = packet.get("items")
    if (
        packet.get("reviewer_id") != reviewer_id
        or not isinstance(items, list)
        or len(items) != 80
    ):
        raise ValueError(f"v3 Markdown packet is invalid for {reviewer_id}")
    if _read_text(template_path) != render_v3_review_markdown(packet):
        raise ValueError(f"v3 Markdown template is not canonical: {reviewer_id}")
    parsed = parse_completed_v3_markdown_against_template(
        path,
        reviewer_id=reviewer_id,
        template_path=template_path,
        expected_item_count=len(items),
        expected_target_count=sum(len(item.get("targets", [])) for item in items),
    )
    expected_public = [
        {
            "annotation_id": item["annotation_id"],
            "scenario": item["scenario"],
            "evaluation_cefr": item["evaluation_cefr"],
            "dialogue": item["dialogue"],
            "targets": [
                {
                    "target_annotation_id": target["target_annotation_id"],
                    "target_label": target["target_label"],
                    "target_kind": target["target_kind"],
                    "target_gloss": target.get("target_gloss", ""),
                }
                for target in item["targets"]
            ],
        }
        for item in items
    ]
    if parsed["public_items"] != expected_public:
        raise ValueError(f"v3 Markdown template is not bound to packet: {reviewer_id}")
    parsed["packet_sha256"] = packet.get("packet_sha256")
    return parsed


def adjudication_queue_sha256(queue: list[dict[str, Any]]) -> str:
    return _sha256_json(queue)


def render_v3_adjudication_markdown(
    queue: list[dict[str, Any]], experiment_id: str, queue_sha256: str | None = None
) -> str:
    # The hash remains machine-bound in review_manifest.json/human_summary.json;
    # the human-facing sheet contains only evidence and decisions.
    _ = queue_sha256
    lines = [
        "# FrontierRAG v3 dialogue adjudication",
        "",
        f"<!-- FRONTIERRAG_V3_ADJUDICATION: {experiment_id} -->",
        "- Adjudicator ID: TODO",
        "",
        "Replace each final value and reason. Do not edit IDs or evidence text.",
        "",
    ]
    for number, row in enumerate(queue, start=1):
        context = row["context"]
        lines.extend(
            [
                f"<!-- RESOLUTION: {row['queue_id']} -->",
                f"## {number}. {row['item_id']} - {row['metric']}",
                "",
                f"- R1: {row['r1_value']}",
                f"- R2: {row['r2_value']}",
                f"- Scenario: {context['scenario']}",
                "",
                "```text",
                context["dialogue"],
                "```",
                "",
            ]
        )
        if row["scope"] == "target":
            lines.extend(
                [
                    f"- Target: {context['target_label']}",
                    f"- Gloss: {context.get('target_gloss', '')}",
                    "",
                ]
            )
        lines.extend(
            [
                f"- Final value ({row['lower']}-{row['upper']}): TODO",
                "- Reason: TODO",
                "",
                "---",
                "",
            ]
        )
    return "\n".join(lines)


_ADJUDICATOR_LINE = re.compile(r"^- Adjudicator ID: (.+)$", re.MULTILINE)
_FINAL_LINE = re.compile(r"^- Final value \((\d+)-(\d+)\): (.+)$", re.MULTILINE)
_REASON_LINE = re.compile(r"^- Reason: (.*)$", re.MULTILINE)


def _adjudication_skeleton(text: str) -> str:
    text = _ADJUDICATOR_LINE.sub("- Adjudicator ID: <ADJUDICATOR>", text)
    text = _FINAL_LINE.sub(
        lambda match: f"- Final value ({match.group(1)}-{match.group(2)}): <VALUE>",
        text,
    )
    return _REASON_LINE.sub("- Reason: <REASON>", text)


def validate_v3_adjudication_markdown(
    path: Path, queue: list[dict[str, Any]], experiment_id: str
) -> dict[str, dict[str, Any]]:
    completed = _read_text(path)
    expected = render_v3_adjudication_markdown(queue, experiment_id)
    if _adjudication_skeleton(completed).rstrip("\n") != _adjudication_skeleton(
        expected
    ).rstrip("\n"):
        raise ValueError("completed v3 adjudication changed immutable Markdown content")
    if re.search(r"\bTODO\b", completed):
        raise ValueError("completed v3 adjudication Markdown still contains TODO")
    adjudicators = _ADJUDICATOR_LINE.findall(completed)
    if len(adjudicators) != 1 or not adjudicators[0].strip():
        raise ValueError("v3 adjudication needs one adjudicator id")
    markers = re.findall(r"^<!-- RESOLUTION: (.+) -->$", completed, re.MULTILINE)
    if markers != [row["queue_id"] for row in queue]:
        raise ValueError("v3 adjudication resolution IDs do not match the queue")
    values = _FINAL_LINE.findall(completed)
    reasons = _REASON_LINE.findall(completed)
    if len(values) != len(queue) or len(reasons) != len(queue):
        raise ValueError("v3 adjudication resolution count is invalid")
    resolutions: dict[str, dict[str, Any]] = {}
    for row, (lower, upper, value), reason in zip(queue, values, reasons):
        if (int(lower), int(upper)) != (row["lower"], row["upper"]):
            raise ValueError(f"{row['queue_id']} changed its adjudication range")
        if not reason.strip():
            raise ValueError(f"{row['queue_id']} needs an adjudication reason")
        resolutions[row["queue_id"]] = {
            "queue_id": row["queue_id"],
            "adjudicated_value": _integer(
                value,
                row["lower"],
                row["upper"],
                f"{row['queue_id']}/adjudicated_value",
            ),
            "adjudication_reason": reason.strip(),
            "adjudicator_id": adjudicators[0].strip(),
        }
    return resolutions
