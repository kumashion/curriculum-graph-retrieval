import csv
import json

import pytest

from experiments.analyze_frontier_review import (
    ADJUDICATION_FIELDS,
    analyze_reviews,
    verify_final_review_manifest,
    write_analysis,
)
from experiments.export_frontier_review import (
    REVIEW_FIELDS,
    export_review_packets,
    review_packet_immutable_sha256,
    verify_review_packet_manifest,
)
from experiments.run import enforce_frontier_review_gate


def _read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write(path, rows, fields=REVIEW_FIELDS):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _complete(path, *, missing_by_id=None, rating_by_id=None):
    missing_by_id = missing_by_id or {}
    rating_by_id = rating_by_id or {}
    rows = _read(path)
    for row in rows:
        rating = rating_by_id.get(row["frontier_review_id"], 4)
        row["appropriateness_rating_1to5"] = str(rating)
        row["scenario_fit_rating_1to5"] = "4"
        row["missing_prerequisite"] = str(
            missing_by_id.get(row["frontier_review_id"], 0)
        )
        row["reviewer_notes"] = "independent review complete"
    _write(path, rows)


def test_export_covers_all_twenty_frontiers_for_both_reviewers(tmp_path):
    result = export_review_packets(tmp_path)

    r1 = _read(result["packet_paths"]["R1"])
    r2 = _read(result["packet_paths"]["R2"])
    manifest = json.loads(result["manifest_path"].read_text(encoding="utf-8"))

    assert len(r1) == len(r2) == manifest["frontier_count"] == 20
    assert manifest["schema_version"] == 2
    assert manifest["frontier_inventory"]["row_count"] == 20
    assert all(
        "sha256" not in manifest["packets"][reviewer]
        and "immutable_sha256" in manifest["packets"][reviewer]
        for reviewer in ("R1", "R2")
    )
    assert {row["reviewer_id"] for row in r1} == {"R1"}
    assert {row["reviewer_id"] for row in r2} == {"R2"}
    assert [row["frontier_review_id"] for row in r1] == [
        f"F{number:03d}" for number in range(1, 21)
    ]
    assert all(row["appropriateness_rating_1to5"] == "" for row in r1)
    assert all(len(json.loads(row["target_nodes_json"])) >= 1 for row in r1)

    for left, right in zip(r1, r2, strict=True):
        assert {
            key: value for key, value in left.items() if key != "reviewer_id"
        } == {key: value for key, value in right.items() if key != "reviewer_id"}


def test_manifest_hashes_blinded_content_but_allows_completed_ratings(tmp_path):
    result = export_review_packets(tmp_path)
    r1_path = result["packet_paths"]["R1"]
    r2_path = result["packet_paths"]["R2"]
    manifest_path = result["manifest_path"]
    exported_hash = review_packet_immutable_sha256(r1_path, "R1")

    _complete(r1_path)
    _complete(r2_path)
    verified = verify_review_packet_manifest(manifest_path)
    assert verified["verified"] is True
    assert verified["packet_immutable_sha256"]["R1"] == exported_hash

    rows = _read(r1_path)
    rows[0]["appropriateness_rating_1to5"] = "5"
    rows[0]["scenario_fit_rating_1to5"] = "3"
    rows[0]["reviewer_notes"] = "updated scoring rationale"
    _write(r1_path, rows)
    assert verify_review_packet_manifest(manifest_path)["verified"] is True
    assert review_packet_immutable_sha256(r1_path, "R1") == exported_hash

    rows = _read(r1_path)
    nodes = json.loads(rows[0]["target_nodes_json"])
    nodes[0]["label"] = "tampered blinded label"
    rows[0]["target_nodes_json"] = json.dumps(nodes, separators=(",", ":"))
    _write(r1_path, rows)
    with pytest.raises(ValueError, match="immutable packet hash mismatch"):
        verify_review_packet_manifest(manifest_path)


def test_disagreement_requires_complete_adjudication_before_generation(tmp_path):
    result = export_review_packets(tmp_path)
    r1_path = result["packet_paths"]["R1"]
    r2_path = result["packet_paths"]["R2"]
    _complete(r1_path)
    _complete(r2_path, rating_by_id={"F001": 3})

    summary, queue, detail = analyze_reviews(r1_path, r2_path)
    assert summary["first_pass"]["reviews_complete"] is True
    assert summary["adjudication"]["queue_count"] == 1
    assert summary["adjudication"]["unresolved_frontier_ids"] == ["F001"]
    assert summary["generation_ready"] is False
    assert queue[0]["queue_reasons"] == "appropriateness_disagreement"

    paths = write_analysis(summary, queue, detail, tmp_path)
    adjudication = _read(paths["queue_csv"])
    adjudication[0].update(
        {
            "adjudicated_appropriateness_rating_1to5": "4",
            "adjudicated_scenario_fit_rating_1to5": "4",
            "adjudicated_missing_prerequisite": "0",
            "adjudicator_id": "A1",
            "adjudication_notes": "Checked targets and scenario context.",
        }
    )
    _write(paths["queue_csv"], adjudication, ADJUDICATION_FIELDS)

    resolved, resolved_queue, resolved_detail = analyze_reviews(
        r1_path,
        r2_path,
        adjudication_path=paths["queue_csv"],
    )
    assert resolved["adjudication"]["unresolved_count"] == 0
    assert resolved["quality_gate"]["failed_count"] == 0
    assert resolved["generation_ready"] is True
    assert {row["status"] for row in resolved_detail} == {"accepted"}
    resolved_paths = write_analysis(
        resolved, resolved_queue, resolved_detail, tmp_path
    )
    final_manifest = verify_final_review_manifest(
        resolved_paths["final_manifest"]
    )
    assert final_manifest["generation_ready"] is True
    assert set(final_manifest["analysis_artifacts"]) == {
        "summary",
        "adjudication_queue",
        "detail",
    }
    assert set(final_manifest["input_artifacts"]["review_packets"]) == {
        "R1",
        "R2",
    }

    with resolved_paths["detail_csv"].open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="analysis hash mismatch"):
        verify_final_review_manifest(resolved_paths["final_manifest"])


def test_safety_flag_is_adjudicated_but_still_blocks_if_confirmed(tmp_path):
    result = export_review_packets(tmp_path)
    r1_path = result["packet_paths"]["R1"]
    r2_path = result["packet_paths"]["R2"]
    _complete(r1_path, missing_by_id={"F001": 1})
    _complete(r2_path, missing_by_id={"F001": 1})

    summary, queue, detail = analyze_reviews(r1_path, r2_path)
    paths = write_analysis(summary, queue, detail, tmp_path)
    adjudication = _read(paths["queue_csv"])
    assert adjudication[0]["queue_reasons"] == "missing_prerequisite_flag"
    adjudication[0].update(
        {
            "adjudicated_appropriateness_rating_1to5": "4",
            "adjudicated_scenario_fit_rating_1to5": "4",
            "adjudicated_missing_prerequisite": "1",
            "adjudicator_id": "A1",
            "adjudication_notes": "The prerequisite is genuinely absent.",
        }
    )
    _write(paths["queue_csv"], adjudication, ADJUDICATION_FIELDS)

    resolved, _, resolved_detail = analyze_reviews(
        r1_path,
        r2_path,
        adjudication_path=paths["queue_csv"],
    )
    assert resolved["adjudication"]["unresolved_count"] == 0
    assert resolved["quality_gate"]["failed_frontier_ids"] == ["F001"]
    assert resolved["generation_ready"] is False
    assert next(
        row for row in resolved_detail if row["frontier_review_id"] == "F001"
    )["status"] == "revision_required"


def test_packet_metadata_and_rating_values_are_strictly_validated(tmp_path):
    result = export_review_packets(tmp_path)
    r1_path = result["packet_paths"]["R1"]
    r2_path = result["packet_paths"]["R2"]
    _complete(r1_path)
    _complete(r2_path)

    rows = _read(r1_path)
    rows[0]["scenario"] = "tampered scenario"
    _write(r1_path, rows)
    with pytest.raises(ValueError, match="immutable packet hash mismatch"):
        analyze_reviews(r1_path, r2_path)

    export_review_packets(tmp_path)
    _complete(r1_path)
    _complete(r2_path)
    rows = _read(r1_path)
    rows[0]["appropriateness_rating_1to5"] = "6"
    _write(r1_path, rows)
    with pytest.raises(ValueError, match="must be one of"):
        analyze_reviews(r1_path, r2_path)


def test_runner_recomputes_and_enforces_completed_frontier_gate(tmp_path):
    result = export_review_packets(tmp_path)
    r1_path = result["packet_paths"]["R1"]
    r2_path = result["packet_paths"]["R2"]
    _complete(r1_path)
    _complete(r2_path)
    summary, queue, detail = analyze_reviews(r1_path, r2_path)
    write_analysis(summary, queue, detail, tmp_path)

    resolved = enforce_frontier_review_gate(
        {
            "frontier_review_required": True,
            "frontier_review_dir": str(tmp_path),
        }
    )

    assert resolved == tmp_path
    assert summary["generation_ready"] is True


def test_runner_rejects_stale_or_blocked_frontier_summary(tmp_path):
    result = export_review_packets(tmp_path)
    r1_path = result["packet_paths"]["R1"]
    r2_path = result["packet_paths"]["R2"]
    _complete(r1_path)
    _complete(r2_path, rating_by_id={"F001": 3})
    summary, queue, detail = analyze_reviews(r1_path, r2_path)
    write_analysis(summary, queue, detail, tmp_path)

    with pytest.raises(RuntimeError, match="has not passed"):
        enforce_frontier_review_gate(
            {
                "frontier_review_required": True,
                "frontier_review_dir": str(tmp_path),
            }
        )

    stored_path = tmp_path / "frontier_review_summary.json"
    stored = json.loads(stored_path.read_text(encoding="utf-8"))
    stored["generation_ready"] = True
    stored_path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(ValueError, match="summary|does not match"):
        enforce_frontier_review_gate(
            {
                "frontier_review_required": True,
                "frontier_review_dir": str(tmp_path),
            }
        )
