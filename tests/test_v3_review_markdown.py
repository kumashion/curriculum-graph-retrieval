from __future__ import annotations

import re
from pathlib import Path

import pytest

from experiments.analyze_annotations_v3 import plain_review_repo_path_v3
from experiments.review_markdown_v3 import (
    PLAIN_REVIEW_FORMAT,
    PLAIN_REVIEW_VERSION,
    TARGET_JUDGMENT_FIELD,
    adjudication_queue_sha256,
    parse_completed_v3_markdown_against_template,
    render_v3_adjudication_markdown,
    render_v3_review_markdown,
    validate_completed_v3_markdown_review,
    validate_v3_adjudication_markdown,
)


def test_public_plain_review_path_is_repository_relative_posix() -> None:
    assert plain_review_repo_path_v3(
        {"results_raw": "results/v3-full/raw.csv"}
    ) == "results/v3-full/plain_dialogue_review"
    # Absolute on the platform running the tests: C:/... on Windows, /... elsewhere.
    absolute = (Path(Path.cwd().anchor) / "private" / "results" / "raw.csv").as_posix()
    with pytest.raises(ValueError, match="repository-relative"):
        plain_review_repo_path_v3({"results_raw": absolute})
    with pytest.raises(ValueError, match="repository-relative"):
        plain_review_repo_path_v3({"results_raw": "../private/raw.csv"})


def _packet(reviewer_id: str = "R1") -> dict:
    items = []
    for item_number in range(1, 81):
        annotation_id = f"V3A{item_number:04d}"
        items.append(
            {
                "annotation_id": annotation_id,
                "scenario": f"scenario {item_number}",
                "evaluation_cefr": "A2" if item_number <= 40 else "B1",
                "dialogue": "A: Hello.\nB: Hello there.",
                "targets": [
                    {
                        "target_annotation_id": f"{annotation_id}T{target_number:02d}",
                        "target_label": f"target {target_number}",
                        "target_kind": (
                            "grammatical" if target_number <= 2 else "lexical"
                        ),
                        "target_gloss": f"gloss {target_number}",
                    }
                    for target_number in range(1, 7)
                ],
            }
        )
    return {
        "schema_version": 3,
        "experiment_id": "v3-test",
        "reviewer_id": reviewer_id,
        "packet_sha256": "p" * 64,
        "items": items,
    }


def _completed(template: str) -> str:
    completed = re.sub(r"(\(1-5\): )TODO", r"\g<1>4", template)
    return re.sub(r"(\(0/1\): )TODO", r"\g<1>1", completed)


def test_canonical_markdown_round_trip_uses_one_combined_target_judgment(
    tmp_path: Path,
) -> None:
    packet = _packet()
    template_path = tmp_path / "review_R1.md"
    completed_path = tmp_path / "review_R1_completed.md"
    template_path.write_text(render_v3_review_markdown(packet), encoding="utf-8")
    completed_path.write_text(
        _completed(template_path.read_text(encoding="utf-8")), encoding="utf-8"
    )

    low_level = parse_completed_v3_markdown_against_template(
        completed_path, reviewer_id="R1", template_path=template_path
    )
    validated = validate_completed_v3_markdown_review(
        completed_path,
        reviewer_id="R1",
        template_path=template_path,
        packet=packet,
    )
    assert low_level["source_format"] == PLAIN_REVIEW_FORMAT
    assert low_level["source_version"] == PLAIN_REVIEW_VERSION
    assert len(validated["outputs"]) == 80
    assert len(validated["targets"]) == 480
    assert set(next(iter(validated["targets"].values()))) == {
        "target_annotation_id",
        TARGET_JUDGMENT_FIELD,
        "reviewer_notes",
    }
    assert {
        row[TARGET_JUDGMENT_FIELD] for row in validated["targets"].values()
    } == {1}


def test_completed_crlf_markdown_is_accepted(tmp_path: Path) -> None:
    packet = _packet()
    template = render_v3_review_markdown(packet)
    template_path = tmp_path / "review_R1.md"
    completed_path = tmp_path / "review_R1_completed.md"
    template_path.write_bytes(template.replace("\n", "\r\n").encode("utf-8"))
    completed_path.write_bytes(
        _completed(template).replace("\n", "\r\n").encode("utf-8")
    )
    parsed = validate_completed_v3_markdown_review(
        completed_path,
        reviewer_id="R1",
        template_path=template_path,
        packet=packet,
    )
    assert len(parsed["outputs"]) == 80
    assert len(parsed["targets"]) == 480


def test_reviewer_header_and_packet_exchange_is_rejected(tmp_path: Path) -> None:
    r1_packet = _packet("R1")
    r2_packet = _packet("R2")
    template_path = tmp_path / "review_R2.md"
    completed_path = tmp_path / "review_R2_completed.md"
    template = render_v3_review_markdown(r2_packet)
    template_path.write_text(template, encoding="utf-8")
    completed_path.write_text(_completed(template), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical|marker|packet"):
        validate_completed_v3_markdown_review(
            completed_path,
            reviewer_id="R1",
            template_path=template_path,
            packet=r1_packet,
        )
    with pytest.raises(ValueError, match="packet"):
        validate_completed_v3_markdown_review(
            completed_path,
            reviewer_id="R2",
            template_path=template_path,
            packet=r1_packet,
        )


@pytest.mark.parametrize(
    "change",
    [
        lambda text: text.replace("<!-- ITEM: V3A0001 -->\n", "", 1),
        lambda text: text.replace(
            "<!-- ITEM: V3A0002 -->",
            "<!-- ITEM: V3A0001 -->\n<!-- ITEM: V3A0002 -->",
            1,
        ),
        lambda text: text.replace(
            "<!-- ITEM: V3A0002 -->",
            "<!-- ITEM: V3A9999 -->\n<!-- ITEM: V3A0002 -->",
            1,
        ),
        lambda text: text.replace("<!-- TARGET: V3A0001T01 -->\n", "", 1),
        lambda text: text.replace(
            "<!-- TARGET: V3A0001T02 -->",
            "<!-- TARGET: V3A0001T01 -->\n<!-- TARGET: V3A0001T02 -->",
            1,
        ),
        lambda text: text.replace(
            "<!-- TARGET: V3A0001T02 -->",
            "<!-- TARGET: V3A9999T99 -->\n<!-- TARGET: V3A0001T02 -->",
            1,
        ),
        lambda text: text.replace(
            "<!-- TARGET: V3A0001T01 -->",
            "<!-- TARGET: V3A0001T02 -->",
            1,
        ),
    ],
)
def test_missing_duplicate_extra_or_reordered_markers_are_rejected(
    tmp_path: Path, change
) -> None:
    packet = _packet()
    template_path = tmp_path / "review_R1.md"
    completed_path = tmp_path / "review_R1_completed.md"
    template = render_v3_review_markdown(packet)
    template_path.write_text(template, encoding="utf-8")
    completed_path.write_text(change(_completed(template)), encoding="utf-8")
    with pytest.raises(ValueError, match="immutable|item|target"):
        validate_completed_v3_markdown_review(
            completed_path,
            reviewer_id="R1",
            template_path=template_path,
            packet=packet,
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda text: text.replace("A: Hello.", "A: Changed.", 1), "immutable"),
        (lambda text: text.replace("(1-5): 4", "(1-5): TODO", 1), "TODO"),
        (lambda text: text.replace("(1-5): 4", "(1-5): 6", 1), "1..5"),
        (lambda text: text.replace("(0/1): 1", "(0/1): 2", 1), "0..1"),
        (
            lambda text: text.replace("<!-- ITEM: V3A0001 -->", "<!-- ITEM: V3A9999 -->", 1),
            "immutable",
        ),
    ],
)
def test_canonical_markdown_rejects_tampering_and_invalid_ratings(
    tmp_path: Path, change, message: str
) -> None:
    packet = _packet()
    template_path = tmp_path / "review_R1.md"
    completed_path = tmp_path / "review_R1_completed.md"
    template = render_v3_review_markdown(packet)
    template_path.write_text(template, encoding="utf-8")
    completed_path.write_text(change(_completed(template)), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        validate_completed_v3_markdown_review(
            completed_path,
            reviewer_id="R1",
            template_path=template_path,
            packet=packet,
        )


def _queue() -> list[dict]:
    return [
        {
            "queue_id": "output::V3A0027::level_appropriateness_rating_1to5",
            "scope": "output",
            "item_id": "V3A0027",
            "metric": "level_appropriateness_rating_1to5",
            "r1_value": 3,
            "r2_value": 5,
            "lower": 1,
            "upper": 5,
            "context": {"scenario": "medical", "dialogue": "A: Hi.\nB: Hello."},
        },
        {
            "queue_id": "target::V3A0039T01::human_target_indicator",
            "scope": "target",
            "item_id": "V3A0039T01",
            "metric": "human_target_indicator",
            "r1_value": 0,
            "r2_value": 1,
            "lower": 0,
            "upper": 1,
            "context": {
                "scenario": "directions",
                "dialogue": "A: Hi.\nB: Hello.",
                "target_label": "comparative adjectives",
                "target_gloss": "Compare things.",
            },
        },
    ]


def test_markdown_adjudication_round_trip_and_internal_hash(tmp_path: Path) -> None:
    queue = _queue()
    rendered = render_v3_adjudication_markdown(queue, "v3-test")
    assert "Queue SHA-256" not in rendered
    assert adjudication_queue_sha256(queue) not in rendered
    completed = rendered.replace("Adjudicator ID: TODO", "Adjudicator ID: AUTHOR")
    completed = completed.replace("Final value (1-5): TODO", "Final value (1-5): 4")
    completed = completed.replace("Final value (0-1): TODO", "Final value (0-1): 0")
    completed = completed.replace("Reason: TODO", "Reason: midpoint", 1)
    completed = completed.replace("Reason: TODO", "Reason: not natural", 1)
    path = tmp_path / "adjudication_completed.md"
    path.write_text(completed, encoding="utf-8")
    resolutions = validate_v3_adjudication_markdown(path, queue, "v3-test")
    assert resolutions[
        "output::V3A0027::level_appropriateness_rating_1to5"
    ]["adjudicated_value"] == 4
    assert resolutions[
        "target::V3A0039T01::human_target_indicator"
    ]["adjudicated_value"] == 0
    assert {row["adjudicator_id"] for row in resolutions.values()} == {"AUTHOR"}

    path.write_text(completed.replace("A: Hi.", "A: Changed.", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="immutable"):
        validate_v3_adjudication_markdown(path, queue, "v3-test")
