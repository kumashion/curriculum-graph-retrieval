from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.freeze_v3 import (
    REQUIRED_HUMAN_FILES_V3,
    V3_PLAIN_ADJUDICATION_TEMPLATE,
    V3_PLAIN_REVIEW_LOCAL_ONLY_FILES,
    V3_PLAIN_REVIEW_PUBLIC_FILES,
    V3_REVIEW_MANIFEST_FILENAME,
    _v3_plain_review_freeze_files,
    validate_v3_public_review_manifest,
)
from experiments.review_markdown_v3 import (
    PLAIN_REVIEW_FORMAT,
    PLAIN_REVIEW_VERSION,
    TARGET_JUDGMENT_FIELD,
)
from experiments.run_v3 import file_sha256


def _write(path: Path, value: str = "fixture\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _write_json(path: Path, payload: object) -> None:
    _write(path, json.dumps(payload, indent=2) + "\n")


def _public_fixture(
    tmp_path: Path, *, with_adjudication: bool = False
) -> tuple[Path, Path, Path, dict]:
    target = tmp_path / "frozen" / "english_personalization_v3"
    review_dir = target / "results" / "plain_dialogue_review"
    human_dir = target / "results" / "human_results"
    config_path = target / "config.yaml"
    _write(config_path, "experiment_id: english_personalization_v3\n")
    for relative in V3_PLAIN_REVIEW_PUBLIC_FILES:
        _write(review_dir / relative)
    queue = [{"queue_id": "output::V3A0001::naturalness_rating_1to5"}]
    _write_json(
        human_dir / "adjudication_queue.json",
        queue if with_adjudication else [],
    )
    if with_adjudication:
        _write(review_dir / V3_PLAIN_ADJUDICATION_TEMPLATE, "instrument\n")
        _write(
            review_dir / "completed" / "adjudication_completed.md",
            "completed\n",
        )
    for name in REQUIRED_HUMAN_FILES_V3:
        if name not in {"adjudication_queue.json", "human_summary.json"}:
            _write(human_dir / name)

    source_hashes = {"experiments/review_markdown_v3.py": "a" * 64}
    queue_hash = "b" * 64
    manifest = {
        "schema_version": 1,
        "experiment_id": "english_personalization_v3",
        "instrument_format": PLAIN_REVIEW_FORMAT,
        "instrument_version": PLAIN_REVIEW_VERSION,
        "target_judgment": {
            "field": TARGET_JUDGMENT_FIELD,
            "type": "binary",
            "positive_definition": "present_correct_and_natural_in_context",
            "component_judgments_collected": False,
        },
        "reviewer_attestation_required": False,
        "reviewer_ids": ["R1", "R2"],
        "reviewed_item_count_per_reviewer": 80,
        "reviewed_target_count_per_reviewer": 480,
        "verification_scope": {
            "raw_review_to_condition_mapping_requires_private_key": True,
            "published_adjudicated_outcomes_include_unblinded_mapping": True,
            "aggregate_statistics_recomputable_from_published_outcomes": True,
        },
        "review_templates": {
            reviewer_id: file_sha256(review_dir / f"review_{reviewer_id}.md")
            for reviewer_id in ("R1", "R2")
        },
        "completed_reviews": {
            reviewer_id: file_sha256(
                review_dir / "completed" / f"review_{reviewer_id}_completed.md"
            )
            for reviewer_id in ("R1", "R2")
        },
        "adjudication": {
            "queue_count": len(queue) if with_adjudication else 0,
            "queue_sha256": queue_hash,
            "template_sha256": (
                file_sha256(review_dir / V3_PLAIN_ADJUDICATION_TEMPLATE)
                if with_adjudication
                else None
            ),
            "completed_sha256": (
                file_sha256(
                    review_dir / "completed" / "adjudication_completed.md"
                )
                if with_adjudication
                else None
            ),
        },
        "internal_provenance_binding": {
            "config_sha256": file_sha256(config_path),
            "annotation_manifest_sha256": "c" * 64,
            "annotation_key_sha256": "d" * 64,
            "review_packet_file_sha256": {"R1": "e" * 64, "R2": "f" * 64},
            "review_packet_payload_sha256": {"R1": "1" * 64, "R2": "2" * 64},
        },
        "source_git_revision": "fixture-revision",
        "source_sha256": source_hashes,
    }
    manifest_path = review_dir / V3_REVIEW_MANIFEST_FILENAME
    _write_json(manifest_path, manifest)
    human_artifacts = {
        name: file_sha256(human_dir / name)
        for name in REQUIRED_HUMAN_FILES_V3
        if name != "human_summary.json"
    }
    human_artifacts[V3_REVIEW_MANIFEST_FILENAME] = file_sha256(manifest_path)
    summary = {
        "schema_version": 4,
        "experiment_id": "english_personalization_v3",
        "review_source_format": PLAIN_REVIEW_FORMAT,
        "review_source_version": PLAIN_REVIEW_VERSION,
        "sampled_outputs": 80,
        "sampled_target_decisions": 480,
        "review_templates": manifest["review_templates"],
        "completed_reviews": manifest["completed_reviews"],
        "review_manifest_sha256": file_sha256(manifest_path),
        "adjudication_queue_sha256": queue_hash,
        "adjudication_sha256": manifest["adjudication"]["completed_sha256"],
        "analysis_git_revision": "fixture-revision",
        "analysis_source_sha256": source_hashes,
        "human_artifacts": human_artifacts,
    }
    _write_json(human_dir / "human_summary.json", summary)
    return target, review_dir, human_dir, manifest


def test_plain_review_freeze_whitelist_excludes_readme_and_rejects_extra(
    tmp_path: Path,
) -> None:
    review_dir = tmp_path / "plain"
    for relative in {
        *V3_PLAIN_REVIEW_PUBLIC_FILES,
        *V3_PLAIN_REVIEW_LOCAL_ONLY_FILES,
    }:
        _write(review_dir / relative)
    assert set(
        _v3_plain_review_freeze_files(review_dir, adjudication_queue_count=0)
    ) == set(V3_PLAIN_REVIEW_PUBLIC_FILES)
    _write(review_dir / "review_app.html", "must not freeze\n")
    with pytest.raises(ValueError, match="strict evidence set"):
        _v3_plain_review_freeze_files(review_dir, adjudication_queue_count=0)


def test_public_review_manifest_binds_plain_and_human_results(tmp_path: Path) -> None:
    target, review_dir, _, manifest = _public_fixture(tmp_path)
    assert validate_v3_public_review_manifest(target) == manifest
    assert not (target / "results" / "annotations").exists()
    assert not list(review_dir.rglob("*.html"))

    _write(review_dir / "completed" / "review_R1_completed.md", "tampered\n")
    with pytest.raises(ValueError, match="summary differs|manifest is inconsistent"):
        validate_v3_public_review_manifest(target)


def test_public_review_manifest_binds_adjudication_template_and_completion(
    tmp_path: Path,
) -> None:
    target, review_dir, _, manifest = _public_fixture(
        tmp_path, with_adjudication=True
    )
    assert validate_v3_public_review_manifest(target) == manifest
    _write(review_dir / V3_PLAIN_ADJUDICATION_TEMPLATE, "tampered\n")
    with pytest.raises(ValueError, match="manifest is inconsistent"):
        validate_v3_public_review_manifest(target)
