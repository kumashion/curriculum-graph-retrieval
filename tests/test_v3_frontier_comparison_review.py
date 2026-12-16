import json
from pathlib import Path

import pytest

from experiments.analyze_v3_frontier_comparison import (
    analyze_v3_frontier_comparison,
    verify_v3_frontier_final_manifest,
    write_v3_frontier_analysis,
)
from experiments.audit_v3_selectors import build_v3_selector_audit
from experiments.export_v3_frontier_comparison import (
    export_v3_frontier_comparison,
    file_sha256,
    select_balanced_comparisons,
)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def selector_audit():
    return build_v3_selector_audit()


def _export(tmp_path, selector_audit):
    return export_v3_frontier_comparison(
        tmp_path / "export", selector_audit=selector_audit
    )


def _completed_review(
    export,
    reviewer_id,
    output_path,
    *,
    score_override=None,
    graph_minus_flat=0,
):
    packet = _read(export["packet_paths"][reviewer_id]["json"])
    key = _read(export["private_key_path"])["reviewers"][reviewer_id]
    key_by_id = {row["comparison_review_id"]: row for row in key["items"]}
    score_override = score_override or {}
    responses = []
    for item in packet["items"]:
        item_id = item["comparison_review_id"]
        mapping = key_by_id[item_id]
        base = 3 + ((int(item_id[-3:]) - 1) % 3)
        canonical = {
            "graph_appropriateness": max(1, min(5, base + graph_minus_flat)),
            "flat_appropriateness": base,
            "graph_scenario_fit": max(1, min(5, base + graph_minus_flat)),
            "flat_scenario_fit": base,
            "graph_missing_prerequisite": 0,
            "flat_missing_prerequisite": int(mapping["stratum"] == "prerequisite_gap"),
            "preference": "graph" if graph_minus_flat >= 0 else "flat",
        }
        canonical.update(score_override.get(item_id, {}))
        response = {"comparison_review_id": item_id, "reviewer_notes": "complete"}
        for selector in ("graph", "flat"):
            letter = "a" if mapping["a_selector"] == selector else "b"
            response[f"{letter}_appropriateness_rating_1to5"] = canonical[
                f"{selector}_appropriateness"
            ]
            response[f"{letter}_scenario_fit_rating_1to5"] = canonical[
                f"{selector}_scenario_fit"
            ]
            response[f"{letter}_missing_prerequisite"] = canonical[
                f"{selector}_missing_prerequisite"
            ]
        preferred = canonical["preference"]
        response["preference"] = (
            "tie"
            if preferred == "tie"
            else ("A" if mapping["a_selector"] == preferred else "B")
        )
        responses.append(response)
    payload = {
        "schema_version": 1,
        "review_type": packet["review_type"],
        "reviewer_id": reviewer_id,
        "packet_immutable_sha256": packet["immutable_sha256"],
        "status": "complete",
        "responses": responses,
    }
    _write(output_path, payload)
    return output_path


def _completion_paths(export, tmp_path, **kwargs):
    return {
        reviewer: _completed_review(
            export,
            reviewer,
            tmp_path / f"{reviewer}_completed.json",
            **kwargs.get(reviewer, {}),
        )
        for reviewer in ("R1", "R2")
    }


def test_balanced_selection_and_blind_html_export(tmp_path, selector_audit):
    selected, balance = select_balanced_comparisons(selector_audit)
    assert len(selected) == 40
    assert balance["globally_balanced"] is True
    assert all(sorted(counts.values()) == [5, 5] for counts in balance["pair_role_counts"].values())

    export = _export(tmp_path, selector_audit)
    manifest = _read(export["manifest_path"])
    private_key = _read(export["private_key_path"])
    assert manifest["comparison_count"] == 40
    assert manifest["selector_audit_sha256"] == private_key[
        "selector_audit_sha256"
    ]
    assert manifest["private_key_distributed_to_reviewers"] is False
    assert file_sha256(export["private_key_path"]) == manifest["private_key_sha256"]
    assert Path(export["private_key_path"]).parent.name == "export-private"
    assert Path(export["private_key_path"]).parent != export["manifest_path"].parent
    completed_readme = export["manifest_path"].parent / "completed" / "README.txt"
    assert completed_readme.is_file()
    assert "R1_complete.json" in completed_readme.read_text(encoding="ascii")

    for reviewer_id in ("R1", "R2"):
        packet = _read(export["packet_paths"][reviewer_id]["json"])
        html = export["packet_paths"][reviewer_id]["html"].read_text(encoding="utf-8")
        serialized = json.dumps(packet)
        assert len(packet["items"]) == 40
        assert "profile" not in serialized
        assert "pair_role" not in serialized
        assert "prerequisite_gap" not in serialized
        assert "a_selector" not in serialized
        assert "stress_blocked_target" not in serialized
        assert "Export draft JSON" in html
        assert "Validate and export completed JSON" in html
        assert 'rel="icon" href="data:,"' in html
        assert "learnerStateNode" in html
        assert "JSON.stringify(item.learner_state" not in html
        assert "https://" not in html
        assert "\u2019" not in html
        mapping = private_key["reviewers"][reviewer_id]["items"]
        assert sum(row["a_selector"] == "graph" for row in mapping) == 20

    with pytest.raises(FileExistsError, match="refusing to replace"):
        export_v3_frontier_comparison(
            export["manifest_path"].parent,
            selector_audit=selector_audit,
            private_dir=Path(export["private_key_path"]).parent,
        )


def test_export_is_deterministic_for_fixed_seed(tmp_path, selector_audit):
    first = export_v3_frontier_comparison(tmp_path / "first", selector_audit=selector_audit)
    second = export_v3_frontier_comparison(tmp_path / "second", selector_audit=selector_audit)
    assert _read(first["manifest_path"])["selector_inventory_sha256"] == _read(second["manifest_path"])["selector_inventory_sha256"]
    for reviewer in ("R1", "R2"):
        assert _read(first["packet_paths"][reviewer]["json"])["immutable_sha256"] == _read(second["packet_paths"][reviewer]["json"])["immutable_sha256"]
    with pytest.raises(ValueError, match="seed"):
        export_v3_frontier_comparison(
            tmp_path / "bad-seed", selector_audit=selector_audit, seed=7
        )


def test_complete_reviews_pass_agreement_noninferiority_and_freeze(tmp_path, selector_audit):
    export = _export(tmp_path, selector_audit)
    completed = _completion_paths(export, tmp_path)
    summary, queue, detail = analyze_v3_frontier_comparison(
        export["manifest_path"],
        export["private_key_path"],
        completed,
        bootstrap_iterations=300,
    )
    assert summary["analysis_complete"] is True
    assert summary["seed"] == 20260710
    assert summary["agreement_gate_passed"] is True
    assert summary["appropriateness_noninferiority_pass"] is True
    assert summary["scenario_fit_noninferiority_pass"] is True
    for result in summary["noninferiority"].values():
        assert result["pair_cluster_count"] == 4
        assert result["scenario_cluster_count"] == 10
        assert result["bootstrap_design"] == (
            "crossed_pair_and_scenario_cluster_resampling"
        )
    assert summary["graph_missing_prerequisite_count"] == 0
    assert summary["preference_counts"] == {"graph": 40, "flat": 0, "tie": 0}
    assert summary["freeze_ready"] is True
    assert queue["queue_count"] == 0
    assert len(detail) == 40

    with pytest.raises(ValueError, match="seed"):
        analyze_v3_frontier_comparison(
            export["manifest_path"],
            export["private_key_path"],
            completed,
            seed=7,
        )

    paths = write_v3_frontier_analysis(summary, queue, detail, tmp_path / "analysis")
    assert _read(paths["final_manifest"])["seed"] == 20260710
    manifest = verify_v3_frontier_final_manifest(paths["final_manifest"])
    assert manifest["freeze_ready"] is True
    assert manifest["summary_sha256"] == file_sha256(paths["summary"])
    with paths["detail"].open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_v3_frontier_final_manifest(paths["final_manifest"])


def test_disagreement_requires_adjudication_and_keeps_original_ratings(tmp_path, selector_audit):
    export = _export(tmp_path, selector_audit)
    base = _completion_paths(export, tmp_path)
    first_item = _read(export["packet_paths"]["R2"]["json"])["items"][0]["comparison_review_id"]
    base["R2"] = _completed_review(
        export,
        "R2",
        tmp_path / "R2_changed.json",
        score_override={
            first_item: {
                "graph_appropriateness": 1,
                "graph_missing_prerequisite": 1,
                "preference": "flat",
            }
        },
    )
    pending, queue, detail = analyze_v3_frontier_comparison(
        export["manifest_path"], export["private_key_path"], base, bootstrap_iterations=200
    )
    assert pending["analysis_complete"] is False
    assert pending["unresolved_adjudication_count"] == 1
    assert pending["freeze_ready"] is False
    assert queue["items"][0]["comparison_review_id"] == first_item
    assert "graph_missing_prerequisite_flag" in queue["items"][0]["queue_reasons"]
    row = next(item for item in detail if item["comparison_review_id"] == first_item)
    assert row["first_pass"]["R2"]["graph_appropriateness"] == 1
    assert row["final"] is None

    adjudication_path = tmp_path / "adjudication.json"
    responses = []
    for item in queue["items"]:
        responses.append(
            {
                "comparison_review_id": item["comparison_review_id"],
                "graph_appropriateness": 4,
                "flat_appropriateness": 4,
                "graph_scenario_fit": 4,
                "flat_scenario_fit": 4,
                "graph_missing_prerequisite": 0,
                "flat_missing_prerequisite": 1,
                "preference": "graph",
                "adjudication_notes": "Reviewed the learner state and both target sets.",
            }
        )
    _write(
        adjudication_path,
        {
            "schema_version": 1,
            "review_type": queue["review_type"],
            "queue_immutable_sha256": queue["immutable_sha256"],
            "status": "complete",
            "adjudicator_id": "A1",
            "responses": responses,
        },
    )
    resolved, _, resolved_detail = analyze_v3_frontier_comparison(
        export["manifest_path"],
        export["private_key_path"],
        base,
        adjudication_path=adjudication_path,
        bootstrap_iterations=200,
    )
    assert resolved["unresolved_adjudication_count"] == 0
    resolved_row = next(item for item in resolved_detail if item["comparison_review_id"] == first_item)
    assert resolved_row["first_pass"]["R2"]["graph_missing_prerequisite"] == 1
    assert resolved_row["final"]["graph_missing_prerequisite"] == 0
    assert resolved_row["final"]["adjudicator_id"] == "A1"


def test_noninferiority_failure_is_a_freeze_blocker(tmp_path, selector_audit):
    export = _export(tmp_path, selector_audit)
    completed = _completion_paths(
        export,
        tmp_path,
        R1={"graph_minus_flat": -2},
        R2={"graph_minus_flat": -2},
    )
    summary, queue, _ = analyze_v3_frontier_comparison(
        export["manifest_path"], export["private_key_path"], completed, bootstrap_iterations=200
    )
    assert queue["queue_count"] == 0
    assert summary["analysis_complete"] is True
    assert summary["appropriateness_noninferiority_pass"] is False
    assert summary["scenario_fit_noninferiority_pass"] is False
    assert "appropriateness_noninferiority_failed" in summary["freeze_ready_blockers"]


def test_rejects_draft_duplicate_reviewer_file_and_tampered_private_key(tmp_path, selector_audit):
    export = _export(tmp_path, selector_audit)
    completed = _completion_paths(export, tmp_path)
    draft = _read(completed["R1"])
    draft["status"] = "draft"
    _write(completed["R1"], draft)
    with pytest.raises(ValueError, match="draft"):
        analyze_v3_frontier_comparison(
            export["manifest_path"], export["private_key_path"], completed
        )

    completed = _completion_paths(export, tmp_path)
    with pytest.raises(ValueError, match="distinct completed files"):
        analyze_v3_frontier_comparison(
            export["manifest_path"],
            export["private_key_path"],
            {"R1": completed["R1"], "R2": completed["R1"]},
        )

    key = _read(export["private_key_path"])
    key["reviewers"]["R1"]["items"][0]["pair_role"] += "_tampered"
    _write(export["private_key_path"], key)
    with pytest.raises(ValueError, match="private selector key hash"):
        analyze_v3_frontier_comparison(
            export["manifest_path"], export["private_key_path"], completed
        )


def test_rejects_public_private_seed_mismatch(tmp_path, selector_audit):
    export = _export(tmp_path, selector_audit)
    completed = _completion_paths(export, tmp_path)
    private_key = _read(export["private_key_path"])
    private_key["seed"] = 7
    _write(export["private_key_path"], private_key)
    manifest = _read(export["manifest_path"])
    manifest["private_key_sha256"] = file_sha256(export["private_key_path"])
    _write(export["manifest_path"], manifest)

    with pytest.raises(ValueError, match="private selector key"):
        analyze_v3_frontier_comparison(
            export["manifest_path"], export["private_key_path"], completed
        )
