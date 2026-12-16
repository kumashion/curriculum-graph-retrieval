import json
import sys
from pathlib import Path

import pytest

from experiments.analyze_v3_selector_round2 import (
    apply_round2_agreement_policy,
    analyze_v3_selector_round2,
    validate_round2_completed_bundle,
)
from experiments.audit_v3_selectors import build_v3_selector_audit
from experiments.export_v3_frontier_comparison import (
    export_v3_frontier_comparison,
    file_sha256,
)
from experiments.prepare_v3_selector_round2 import (
    EVIDENCE_ROLE,
    REVIEW_ROUND,
    RUBRIC_VERSION,
    prepare_v3_selector_round2,
)
import experiments.freeze_v3_round2 as round2_freezer
import experiments.run_v3_round2 as round2_runner


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _round1_completed(export, reviewer_id, path):
    packet = _read(export["packet_paths"][reviewer_id]["json"])
    responses = []
    for item in packet["items"]:
        responses.append(
            {
                "comparison_review_id": item["comparison_review_id"],
                "a_appropriateness_rating_1to5": 4,
                "b_appropriateness_rating_1to5": 4,
                "a_scenario_fit_rating_1to5": 4,
                "b_scenario_fit_rating_1to5": 4,
                "a_missing_prerequisite": 0,
                "b_missing_prerequisite": 0,
                "preference": "tie",
                "reviewer_notes": "",
            }
        )
    _write(
        path,
        {
            "schema_version": 1,
            "review_type": packet["review_type"],
            "reviewer_id": reviewer_id,
            "packet_immutable_sha256": packet["immutable_sha256"],
            "status": "complete",
            "responses": responses,
        },
    )
    return path


def _baseline(tmp_path, selector_audit):
    round1 = export_v3_frontier_comparison(
        tmp_path / "round1",
        selector_audit=selector_audit,
        private_dir=tmp_path / "round1-private",
    )
    completed_dir = round1["manifest_path"].parent / "completed"
    r1 = _round1_completed(
        round1, "R1", completed_dir / "v3_frontier_comparison_R1_complete.json"
    )
    r2 = _round1_completed(
        round1, "R2", completed_dir / "v3_frontier_comparison_R2_complete.json"
    )
    manifest = _read(round1["manifest_path"])
    diagnostic = tmp_path / "round1_diagnostic.json"
    _write(
        diagnostic,
        {
            "schema_version": 1,
            "status": "calibration_failed",
            "evidence_role": "calibration_diagnostic_excluded_from_evidence",
            "review_round": 1,
            "freeze_ready": False,
            "input_artifacts": {
                "export_manifest_sha256": file_sha256(round1["manifest_path"]),
                "private_key_sha256": file_sha256(round1["private_key_path"]),
                "completed_review_sha256": {
                    "R1": file_sha256(r1),
                    "R2": file_sha256(r2),
                },
            },
            "selector_binding": {
                "selector_audit_sha256": manifest["selector_audit_sha256"],
                "selector_inventory_sha256": manifest[
                    "selector_inventory_sha256"
                ],
            },
        },
    )
    guide = tmp_path / "calibration.md"
    guide.write_text("# Frozen calibration\n", encoding="utf-8")
    return round1, completed_dir, diagnostic, guide


def _prepare(tmp_path, selector_audit):
    round1, completed_dir, diagnostic, guide = _baseline(tmp_path, selector_audit)
    round2 = prepare_v3_selector_round2(
        tmp_path / "round2",
        private_dir=tmp_path / "round2-private",
        round1_manifest_path=round1["manifest_path"],
        round1_private_key_path=round1["private_key_path"],
        round1_completed_dir=completed_dir,
        rubric_guide_path=guide,
        diagnostic_path=diagnostic,
        selector_audit=selector_audit,
    )
    return round1, round2, diagnostic, guide


def _round2_completed(
    round2,
    reviewer_id,
    path,
    *,
    missing_flat_item=None,
    agreed_low_item=None,
):
    packet = _read(round2["packet_paths"][reviewer_id]["json"])
    private_key = _read(round2["private_key_path"])
    key = {
        row["comparison_review_id"]: row
        for row in private_key["reviewers"][reviewer_id]["items"]
    }
    responses = []
    for item in packet["items"]:
        item_id = item["comparison_review_id"]
        base = 4 + ((int(item_id[-3:]) - 1) % 2)
        canonical = {
            "graph_appropriateness": 2 if item_id == agreed_low_item else base,
            "flat_appropriateness": base,
            "graph_scenario_fit": base,
            "flat_scenario_fit": base,
            "graph_missing_prerequisite": 0,
            "flat_missing_prerequisite": int(item_id == missing_flat_item),
            "preference": "graph",
        }
        mapping = key[item_id]
        row = {
            "comparison_review_id": item_id,
            "reviewer_notes": (
                "Usable with a stated caveat."
                if item_id in {missing_flat_item, agreed_low_item}
                else ""
            ),
        }
        for selector in ("graph", "flat"):
            letter = "a" if mapping["a_selector"] == selector else "b"
            row[f"{letter}_appropriateness_rating_1to5"] = canonical[
                f"{selector}_appropriateness"
            ]
            row[f"{letter}_scenario_fit_rating_1to5"] = canonical[
                f"{selector}_scenario_fit"
            ]
            missing = canonical[f"{selector}_missing_prerequisite"]
            row[f"{letter}_missing_prerequisite"] = missing
            row[f"{letter}_missing_prerequisite_basis"] = (
                "transitive SVO clause" if missing else ""
            )
        row["preference"] = (
            "A" if mapping["a_selector"] == canonical["preference"] else "B"
        )
        responses.append(row)
    _write(
        path,
        {
            "schema_version": 1,
            "review_type": packet["review_type"],
            "review_round": REVIEW_ROUND,
            "evidence_role": EVIDENCE_ROLE,
            "reviewer_id": reviewer_id,
            "packet_immutable_sha256": packet["immutable_sha256"],
            "rubric_attestation": {
                "completed": True,
                "version": RUBRIC_VERSION,
                "guide_sha256": packet["rubric"]["guide_sha256"],
            },
            "status": "complete",
            "responses": responses,
        },
    )
    return path


def _round2_completed_paths(
    round2, tmp_path, *, missing_flat_item=None, agreed_low_item=None
):
    return {
        reviewer_id: _round2_completed(
            round2,
            reviewer_id,
            tmp_path / f"{reviewer_id}_round2_complete.json",
            missing_flat_item=missing_flat_item,
            agreed_low_item=agreed_low_item,
        )
        for reviewer_id in ("R1", "R2")
    }


def _analyzed_round2(
    tmp_path, selector_audit, monkeypatch, *, missing_flat_item=None
):
    round1, round2, diagnostic, guide = _prepare(tmp_path, selector_audit)
    completed = _round2_completed_paths(
        round2, tmp_path, missing_flat_item=missing_flat_item
    )
    import experiments.analyze_v3_selector_round2 as wrapper

    original = wrapper.validate_round2_completed_bundle

    def validate(*args, **kwargs):
        return original(
            *args,
            **kwargs,
            rubric_guide_path=guide,
            diagnostic_path=diagnostic,
            round1_manifest_path=round1["manifest_path"],
        )

    monkeypatch.setattr(wrapper, "validate_round2_completed_bundle", validate)
    paths = analyze_v3_selector_round2(
        round2["manifest_path"],
        round2["private_key_path"],
        completed,
        output_dir=tmp_path / "analysis",
        bootstrap_iterations=300,
    )
    return round1, round2, diagnostic, guide, completed, paths


@pytest.fixture(scope="module")
def selector_audit():
    return build_v3_selector_audit()


def test_low_variance_qwk_benchmark_does_not_force_repeat_review():
    ordinal = {
        field: {
            "n": 40,
            "raw_agreement": 0.875,
            "quadratic_weighted_kappa": 0.0,
            "threshold": 0.6,
            "passed": False,
        }
        for field in (
            "graph_appropriateness",
            "graph_scenario_fit",
            "flat_appropriateness",
            "flat_scenario_fit",
        )
    }
    binary = {
        field: {"threshold": 0.8, "passed": True}
        for field in (
            "graph_missing_prerequisite",
            "flat_missing_prerequisite",
        )
    }
    summary = {
        "reviewers": ["R1", "R2"],
        "agreement": {
            "ordinal": ordinal,
            "binary": binary,
            "preference": {},
            "gate_passed": False,
            "recalibration_required": True,
        },
        "agreement_gate_passed": False,
        "freeze_ready": False,
        "freeze_ready_blockers": [
            "agreement_recalibration_required",
            "unresolved_adjudication",
        ],
    }
    detail = []
    for index in range(40):
        first = {
            field: 5
            for field in (
                "graph_appropriateness",
                "graph_scenario_fit",
                "flat_appropriateness",
                "flat_scenario_fit",
            )
        }
        second = dict(first)
        if index < 5:
            second["graph_appropriateness"] = 4
        detail.append({"first_pass": {"R1": first, "R2": second}})

    apply_round2_agreement_policy(summary, detail)

    assert summary["agreement_benchmarks_met"] is False
    assert "agreement_recalibration_required" not in summary["freeze_ready_blockers"]
    assert summary["agreement"]["repeat_review_required"] is False
    assert summary["agreement"]["ordinal"]["graph_appropriateness"][
        "within_one_agreement"
    ] == 1.0


def test_round2_preserves_cells_and_changes_only_blind_randomization(
    tmp_path, selector_audit
):
    round1, round2, _diagnostic, _guide = _prepare(tmp_path, selector_audit)
    first_manifest = _read(round1["manifest_path"])
    second_manifest = _read(round2["manifest_path"])
    assert second_manifest["review_round"] == 2
    assert second_manifest["evidence_role"] == EVIDENCE_ROLE
    assert second_manifest["selector_audit_sha256"] == first_manifest[
        "selector_audit_sha256"
    ]
    assert second_manifest["selector_inventory_sha256"] == first_manifest[
        "selector_inventory_sha256"
    ]
    assert second_manifest["selection_summary"] == first_manifest["selection_summary"]
    assert second_manifest["rubric"]["attestation_required"] is True
    assert second_manifest["rubric"]["interaction_required"] is False
    assert second_manifest["rubric"]["preparer_source_sha256"]
    assert second_manifest["rubric_guide"]["sha256"] == second_manifest[
        "rubric"
    ]["guide_sha256"]
    assert second_manifest["private_key_distributed_to_reviewers"] is False
    rubric_text = round2["rubric_guide_path"].read_text(encoding="utf-8")
    assert rubric_text == _guide.read_text(encoding="utf-8")

    first_key = _read(round1["private_key_path"])
    second_key = _read(round2["private_key_path"])
    for reviewer_id in ("R1", "R2"):
        first_rows = {
            row["comparison_review_id"]: row
            for row in first_key["reviewers"][reviewer_id]["items"]
        }
        second_rows = {
            row["comparison_review_id"]: row
            for row in second_key["reviewers"][reviewer_id]["items"]
        }
        assert set(first_rows) == set(second_rows)
        for item_id in first_rows:
            assert all(
                first_rows[item_id][field] == second_rows[item_id][field]
                for field in (
                    "profile",
                    "pair_id",
                    "pair_role",
                    "target_cefr",
                    "stratum",
                    "scenario",
                )
            )
        continuity = second_manifest["randomization_continuity"][reviewer_id]
        assert continuity["changed_ab_assignments"] > 0
        assert continuity["changed_packet_positions"] > 0
        packet_record = second_manifest["packets"][reviewer_id]
        assert packet_record["assignment_balance"] == {
            "graph_as_a": 20,
            "graph_as_b": 20,
        }
        html = round2["packet_paths"][reviewer_id]["html"].read_text(
            encoding="utf-8"
        )
        assert "Read and attest to the shared rubric first" in html
        assert "No training response or discussion" in html
        assert "must name the missing prerequisite" in html
        assert "required for ratings 1-2" in html
        assert "https://" not in html

    completed_dir = round2["manifest_path"].parent / "completed"
    (completed_dir / "R1_complete.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="after data collection"):
        prepare_v3_selector_round2(
            round2["manifest_path"].parent,
            private_dir=round2["private_key_path"].parent,
            round1_manifest_path=round1["manifest_path"],
            round1_private_key_path=round1["private_key_path"],
            round1_completed_dir=round1["manifest_path"].parent / "completed",
            calibration_guide_path=_guide,
            diagnostic_path=_diagnostic,
            selector_audit=selector_audit,
        )


def test_round2_strict_validator_rejects_missing_calibration_notes_and_basis(
    tmp_path, selector_audit
):
    _round1, round2, diagnostic, guide = _prepare(tmp_path, selector_audit)
    completed = _round2_completed_paths(
        round2, tmp_path, agreed_low_item="V3F001"
    )
    validation, _bundle = validate_round2_completed_bundle(
        round2["manifest_path"],
        round2["private_key_path"],
        completed,
        calibration_guide_path=guide,
        diagnostic_path=diagnostic,
        round1_manifest_path=_round1["manifest_path"],
    )
    assert validation["eligible_for_frozen_analyzer"] is True
    assert validation["comparison_count_per_reviewer"] == 40

    original = _read(completed["R1"])
    broken = json.loads(json.dumps(original))
    broken["rubric_attestation"]["completed"] = False
    _write(completed["R1"], broken)
    with pytest.raises(ValueError, match="rubric attestation"):
        validate_round2_completed_bundle(
            round2["manifest_path"],
            round2["private_key_path"],
            completed,
            calibration_guide_path=guide,
            diagnostic_path=diagnostic,
            round1_manifest_path=_round1["manifest_path"],
        )

    broken = json.loads(json.dumps(original))
    low = next(row for row in broken["responses"] if row["reviewer_notes"])
    low["reviewer_notes"] = "   "
    _write(completed["R1"], broken)
    with pytest.raises(ValueError, match="concrete reviewer note"):
        validate_round2_completed_bundle(
            round2["manifest_path"],
            round2["private_key_path"],
            completed,
            calibration_guide_path=guide,
            diagnostic_path=diagnostic,
            round1_manifest_path=_round1["manifest_path"],
        )

    broken = json.loads(json.dumps(original))
    row = broken["responses"][0]
    row["a_missing_prerequisite"] = 1
    row["a_missing_prerequisite_basis"] = ""
    row["reviewer_notes"] = "A foundation is absent."
    _write(completed["R1"], broken)
    with pytest.raises(ValueError, match="must name the missing prerequisite"):
        validate_round2_completed_bundle(
            round2["manifest_path"],
            round2["private_key_path"],
            completed,
            calibration_guide_path=guide,
            diagnostic_path=diagnostic,
            round1_manifest_path=_round1["manifest_path"],
        )

    _write(completed["R1"], original)
    reviewer_html = round2["packet_paths"]["R1"]["html"]
    reviewer_html.write_text(
        reviewer_html.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reviewer HTML hash mismatch"):
        validate_round2_completed_bundle(
            round2["manifest_path"],
            round2["private_key_path"],
            completed,
            calibration_guide_path=guide,
            diagnostic_path=diagnostic,
            round1_manifest_path=_round1["manifest_path"],
        )


def test_round2_validator_reconstructs_actual_frozen_inventory(
    tmp_path, selector_audit
):
    round1, round2, diagnostic, guide = _prepare(tmp_path, selector_audit)
    completed = _round2_completed_paths(round2, tmp_path)
    packet_path = round2["packet_paths"]["R1"]["json"]
    private_path = round2["private_key_path"]
    manifest_path = round2["manifest_path"]
    packet = _read(packet_path)
    packet["items"][0]["option_a_targets"][0]["label"] = "forged target"
    packet_without_hash = dict(packet)
    packet_without_hash.pop("immutable_sha256")
    from experiments.export_v3_frontier_comparison import _sha256_json

    packet["immutable_sha256"] = _sha256_json(packet_without_hash)
    _write(packet_path, packet)
    private = _read(private_path)
    private["reviewers"]["R1"]["packet_immutable_sha256"] = packet[
        "immutable_sha256"
    ]
    _write(private_path, private)
    manifest = _read(manifest_path)
    manifest["packets"]["R1"]["json_sha256"] = file_sha256(packet_path)
    manifest["packets"]["R1"]["immutable_sha256"] = packet["immutable_sha256"]
    manifest["private_key_sha256"] = file_sha256(private_path)
    _write(manifest_path, manifest)
    with pytest.raises(ValueError, match="same 40 cells|frozen selector inventory"):
        validate_round2_completed_bundle(
            manifest_path,
            private_path,
            completed,
            calibration_guide_path=guide,
            diagnostic_path=diagnostic,
            round1_manifest_path=round1["manifest_path"],
        )


def test_round2_wrapper_uses_frozen_analysis_and_can_pass_all_gates(
    tmp_path, selector_audit, monkeypatch
):
    round1, round2, diagnostic, guide = _prepare(tmp_path, selector_audit)
    completed = _round2_completed_paths(round2, tmp_path)
    # The wrapper defaults point at the repository protocol. Redirect the
    # strict binding inputs to this isolated fixture.
    import experiments.analyze_v3_selector_round2 as wrapper

    original = wrapper.validate_round2_completed_bundle

    def validate(*args, **kwargs):
        return original(
            *args,
            **kwargs,
            calibration_guide_path=guide,
            diagnostic_path=diagnostic,
            round1_manifest_path=round1["manifest_path"],
        )

    monkeypatch.setattr(wrapper, "validate_round2_completed_bundle", validate)
    paths = analyze_v3_selector_round2(
        round2["manifest_path"],
        round2["private_key_path"],
        completed,
        output_dir=tmp_path / "analysis",
        bootstrap_iterations=300,
    )
    summary = _read(paths["summary"])
    assert summary["review_round"] == 2
    assert summary["evidence_role"] == EVIDENCE_ROLE
    assert summary["agreement_benchmarks_met"] is True
    assert summary["appropriateness_noninferiority_pass"] is True
    assert summary["scenario_fit_noninferiority_pass"] is True
    assert summary["round2_safety_confirmation"]["queue_count"] == 0
    assert summary["freeze_ready"] is True


def test_agreed_graph_low_rating_requires_implementation_audit(
    tmp_path, selector_audit, monkeypatch
):
    round1, round2, diagnostic, guide = _prepare(tmp_path, selector_audit)
    missing_id = "V3F001"
    completed = _round2_completed_paths(
        round2,
        tmp_path,
        missing_flat_item=missing_id,
        agreed_low_item=missing_id,
    )
    import experiments.analyze_v3_selector_round2 as wrapper

    original = wrapper.validate_round2_completed_bundle

    def validate(*args, **kwargs):
        return original(
            *args,
            **kwargs,
            calibration_guide_path=guide,
            diagnostic_path=diagnostic,
            round1_manifest_path=round1["manifest_path"],
        )

    monkeypatch.setattr(wrapper, "validate_round2_completed_bundle", validate)
    first = analyze_v3_selector_round2(
        round2["manifest_path"],
        round2["private_key_path"],
        completed,
        output_dir=tmp_path / "analysis",
        bootstrap_iterations=300,
    )
    summary = _read(first["summary"])
    queue = _read(first["round2_safety_queue"])
    assert queue["queue_count"] == 1
    assert any("rating_1_or_2" in reason for reason in queue["items"][0]["reasons"])
    assert queue["items"][0]["learner_state"]
    assert len(queue["items"][0]["graph_targets"]) == 3
    assert len(queue["items"][0]["flat_targets"]) == 3
    assert summary["freeze_ready"] is False
    assert "unresolved_round2_safety_confirmation" in summary[
        "freeze_ready_blockers"
    ]

    confirmation = tmp_path / "safety_complete.json"
    _write(
        confirmation,
        {
            "schema_version": 1,
            "review_type": queue["review_type"],
            "review_round": 2,
            "queue_immutable_sha256": queue["immutable_sha256"],
            "status": "complete",
            "adjudicator_id": "A1",
            "responses": [
                {
                    "comparison_review_id": missing_id,
                    "decision": "confirm_no_implementation_defect",
                    "notes": "The named foundation is genuinely absent.",
                }
            ],
        },
    )
    final = analyze_v3_selector_round2(
        round2["manifest_path"],
        round2["private_key_path"],
        completed,
        output_dir=tmp_path / "analysis",
        safety_confirmation_path=confirmation,
        bootstrap_iterations=300,
    )
    final_summary = _read(final["summary"])
    assert final_summary["round2_safety_confirmation"]["unresolved_count"] == 0
    assert final_summary["round2_safety_confirmation"]["confirmation_path"] == (
        "round2_safety_confirmation_completed.json"
    )
    assert final_summary["freeze_ready"] is True


def test_round2_adjudication_is_canonicalized_and_revalidated(
    tmp_path, selector_audit, monkeypatch
):
    round1, round2, diagnostic, guide = _prepare(tmp_path, selector_audit)
    completed = _round2_completed_paths(round2, tmp_path)
    r2 = _read(completed["R2"])
    changed = r2["responses"][0]
    changed["a_appropriateness_rating_1to5"] = 2
    changed["b_appropriateness_rating_1to5"] = 2
    changed["reviewer_notes"] = "Both options have a substantial readiness caveat."
    _write(completed["R2"], r2)

    import experiments.analyze_v3_selector_round2 as wrapper

    original = wrapper.validate_round2_completed_bundle

    def validate(*args, **kwargs):
        return original(
            *args,
            **kwargs,
            calibration_guide_path=guide,
            diagnostic_path=diagnostic,
            round1_manifest_path=round1["manifest_path"],
        )

    monkeypatch.setattr(wrapper, "validate_round2_completed_bundle", validate)
    output_dir = tmp_path / "analysis"
    first = analyze_v3_selector_round2(
        round2["manifest_path"],
        round2["private_key_path"],
        completed,
        output_dir=output_dir,
        bootstrap_iterations=300,
    )
    queue = _read(first["queue"])
    assert queue["queue_count"] > 0
    responses = []
    for item in queue["items"]:
        source = item["first_pass"]["R1"]
        responses.append(
            {
                "comparison_review_id": item["comparison_review_id"],
                **{
                    field: source[field]
                    for field in (
                        "graph_appropriateness",
                        "flat_appropriateness",
                        "graph_scenario_fit",
                        "flat_scenario_fit",
                        "graph_missing_prerequisite",
                        "flat_missing_prerequisite",
                        "preference",
                    )
                },
                "adjudication_notes": "Resolve to the calibrated R1 interpretation.",
            }
        )
    adjudication = tmp_path / "downloaded_adjudication.json"
    _write(
        adjudication,
        {
            "schema_version": 1,
            "review_type": queue["review_type"],
            "queue_immutable_sha256": queue["immutable_sha256"],
            "status": "complete",
            "adjudicator_id": "A1",
            "responses": responses,
        },
    )
    final = analyze_v3_selector_round2(
        round2["manifest_path"],
        round2["private_key_path"],
        completed,
        output_dir=output_dir,
        adjudication_path=adjudication,
        bootstrap_iterations=300,
    )
    summary = _read(final["summary"])
    canonical = output_dir / "round2_adjudication_completed.json"
    assert canonical.is_file()
    assert summary["round2_adjudication_input"] == {
        "path": canonical.name,
        "sha256": file_sha256(canonical),
    }

    monkeypatch.setattr(
        round2_runner.legacy_runner,
        "enforce_v3_selector_review_gate",
        lambda _config: final["summary"],
    )
    gate = round2_runner.enforce_v3_round2_selector_review_gate(
        {"stage": "full"},
        manifest_path=round2["manifest_path"],
        private_key_path=round2["private_key_path"],
        completed_paths=completed,
        calibration_guide_path=guide,
        diagnostic_path=diagnostic,
        round1_manifest_path=round1["manifest_path"],
        expected_bootstrap_iterations=300,
    )
    assert gate["status"] == "passed"


def test_failed_agreement_remains_reported_and_allows_adjudication(
    tmp_path, selector_audit, monkeypatch
):
    round1, round2, diagnostic, guide = _prepare(tmp_path, selector_audit)
    completed = _round2_completed_paths(round2, tmp_path)
    r2 = _read(completed["R2"])
    for row in r2["responses"]:
        for letter in ("a", "b"):
            row[f"{letter}_appropriateness_rating_1to5"] = 1
            row[f"{letter}_scenario_fit_rating_1to5"] = 1
        row["reviewer_notes"] = "The calibrated interpretation has a major caveat."
    _write(completed["R2"], r2)
    import experiments.analyze_v3_selector_round2 as wrapper

    original = wrapper.validate_round2_completed_bundle

    def validate(*args, **kwargs):
        return original(
            *args,
            **kwargs,
            calibration_guide_path=guide,
            diagnostic_path=diagnostic,
            round1_manifest_path=round1["manifest_path"],
        )

    monkeypatch.setattr(wrapper, "validate_round2_completed_bundle", validate)
    paths = analyze_v3_selector_round2(
        round2["manifest_path"],
        round2["private_key_path"],
        completed,
        output_dir=tmp_path / "analysis",
        bootstrap_iterations=300,
    )
    summary = _read(paths["summary"])
    app = paths["adjudication_app"].read_text(encoding="utf-8")
    assert summary["agreement_benchmarks_met"] is False
    assert summary["freeze_ready"] is False
    assert "V3 frontier adjudication" in app
    assert "Validate and export completed JSON" in app


def test_full_gate_rejects_round1_summary_even_if_legacy_gate_accepts(
    tmp_path, monkeypatch
):
    summary_path = tmp_path / "summary.json"
    _write(
        summary_path,
        {
            "review_round": 1,
            "evidence_role": "calibration_diagnostic_excluded_from_evidence",
            "freeze_ready": True,
        },
    )
    monkeypatch.setattr(
        round2_runner.legacy_runner,
        "enforce_v3_selector_review_gate",
        lambda _config: summary_path,
    )
    with pytest.raises(ValueError, match="review_round=2"):
        round2_runner.enforce_v3_round2_selector_review_gate({"stage": "full"})


def test_legacy_main_reuses_the_prevalidated_round2_gate(monkeypatch):
    config = {
        "experiment_id": "english_personalization_v3",
        "stage": "full",
        "selector_review_summary_path": "results/v3-selector-review/summary.json",
    }

    def obsolete_gate(_config):
        raise AssertionError("obsolete agreement gate must not run")

    observed = {}

    def fake_main():
        observed["summary"] = round2_runner.legacy_runner.enforce_v3_selector_review_gate(
            dict(config)
        )

    monkeypatch.setattr(
        round2_runner.legacy_runner, "enforce_v3_selector_review_gate", obsolete_gate
    )
    monkeypatch.setattr(round2_runner.legacy_runner, "main", fake_main)

    round2_runner._run_legacy_after_round2_gate(config)

    assert observed["summary"] == (
        round2_runner.ROOT / config["selector_review_summary_path"]
    ).resolve()
    assert round2_runner.legacy_runner.enforce_v3_selector_review_gate is obsolete_gate


def test_full_gate_revalidates_current_round2_inputs_and_tampering(
    tmp_path, selector_audit, monkeypatch
):
    round1, round2, diagnostic, guide, completed, paths = _analyzed_round2(
        tmp_path, selector_audit, monkeypatch
    )
    monkeypatch.setattr(
        round2_runner.legacy_runner,
        "enforce_v3_selector_review_gate",
        lambda _config: paths["summary"],
    )

    def gate():
        return round2_runner.enforce_v3_round2_selector_review_gate(
            {"stage": "full"},
            manifest_path=round2["manifest_path"],
            private_key_path=round2["private_key_path"],
            completed_paths=completed,
            calibration_guide_path=guide,
            diagnostic_path=diagnostic,
            round1_manifest_path=round1["manifest_path"],
            expected_bootstrap_iterations=300,
        )

    result = gate()
    assert result["status"] == "passed"
    assert result["review_round"] == 2
    assert result["rubric"]["interaction_required"] is False
    assert result["round2_source_sha256"][
        "experiments/analyze_v3_selector_round2.py"
    ]

    original = completed["R1"].read_bytes()
    completed["R1"].write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="stored round-2 validation"):
        gate()
    completed["R1"].write_bytes(original)

    guide_copy = round2["manifest_path"].parent / "V3_SELECTOR_REVIEW_RUBRIC.md"
    original_guide = guide_copy.read_bytes()
    guide_copy.write_bytes(original_guide + b"\n")
    with pytest.raises(ValueError, match="guide copy hash mismatch"):
        gate()
    guide_copy.write_bytes(original_guide)

    summary = _read(paths["summary"])
    summary["round2_safety_confirmation"]["unresolved_count"] = 1
    _write(paths["summary"], summary)
    with pytest.raises(RuntimeError, match="safety confirmation"):
        gate()


def test_full_runner_checks_round2_before_legacy_generation(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("stage: full\n", encoding="utf-8")
    monkeypatch.setattr(
        round2_runner.legacy_runner,
        "load_v3_config",
        lambda _path: {"stage": "full"},
    )
    monkeypatch.setattr(
        round2_runner,
        "enforce_v3_round2_selector_review_gate",
        lambda _config: (_ for _ in ()).throw(RuntimeError("round2 blocked")),
    )
    called = []
    monkeypatch.setattr(round2_runner.legacy_runner, "main", lambda: called.append(1))
    monkeypatch.setattr(sys, "argv", ["run_v3_round2", "--config", str(config_path)])
    with pytest.raises(RuntimeError, match="round2 blocked"):
        round2_runner.main()
    assert called == []


def test_launch_receipt_is_immutable_and_required_for_resume(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    config_path = repo / "experiments" / "config-v3.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("stage: full\n", encoding="utf-8")
    config = {
        "experiment_id": "v3-test",
        "results_raw": "results/full/raw.csv",
        "runs_dir": "runs/full",
    }
    gate = {"schema_version": 1, "status": "passed", "review_round": 2}
    monkeypatch.setattr(round2_runner, "ROOT", repo)
    monkeypatch.setattr(round2_runner, "git_revision", lambda: "abc123")
    receipt = round2_runner._write_launch_receipt(config, config_path, gate)
    original = receipt.read_bytes()
    assert round2_runner._write_launch_receipt(config, config_path, gate) == receipt
    assert receipt.read_bytes() == original
    with pytest.raises(RuntimeError, match="refusing to replace"):
        round2_runner._write_launch_receipt(
            config, config_path, {**gate, "status": "different"}
        )
    assert receipt.read_bytes() == original

    second = {
        "experiment_id": "v3-test-2",
        "results_raw": "results/full-2/raw.csv",
        "runs_dir": "runs/full-2",
    }
    orphan_run = repo / second["runs_dir"] / "existing.json"
    orphan_run.parent.mkdir(parents=True)
    orphan_run.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no matching round-2 launch receipt"):
        round2_runner._write_launch_receipt(second, config_path, gate)


def test_round2_freeze_checks_receipt_before_original_freeze(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("stage: full\n", encoding="utf-8")
    monkeypatch.setattr(
        round2_freezer,
        "load_v3_config",
        lambda _path: {"stage": "full", "experiment_id": "experiment"},
    )
    monkeypatch.setattr(
        round2_freezer,
        "validate_round2_launch_receipt",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("receipt blocked")),
    )
    called = []
    monkeypatch.setattr(round2_freezer, "freeze_v3", lambda *_args: called.append(1))
    destination = tmp_path / "frozen"
    with pytest.raises(RuntimeError, match="receipt blocked"):
        round2_freezer.freeze_v3_round2(config_path, destination)
    assert called == []
    assert not destination.exists()


def test_round2_freeze_handoff_replaces_only_obsolete_legacy_gate(
    tmp_path, monkeypatch
):
    summary = tmp_path / "summary.json"
    summary.write_text("{}\n", encoding="utf-8")
    config = {
        "stage": "full",
        "experiment_id": "experiment",
        "selector_review_summary_path": "results/v3-selector-review/summary.json",
    }
    original_gate = lambda _config: (_ for _ in ()).throw(
        RuntimeError("obsolete agreement_gate_passed")
    )
    monkeypatch.setattr(
        round2_freezer.legacy_freezer,
        "enforce_v3_selector_review_gate",
        original_gate,
    )

    def fake_freeze(_config_path, staging_root):
        assert (
            round2_freezer.legacy_freezer.enforce_v3_selector_review_gate(config)
            == summary.resolve()
        )
        return Path(staging_root) / "experiment"

    monkeypatch.setattr(round2_freezer, "freeze_v3", fake_freeze)
    result = round2_freezer._freeze_legacy_after_round2_gate(
        tmp_path / "config.yaml",
        tmp_path / "staging",
        config,
        summary,
    )
    assert result == tmp_path / "staging" / "experiment"
    assert round2_freezer.legacy_freezer.enforce_v3_selector_review_gate is original_gate


def test_round2_freeze_whitelists_confirmatory_selector_artifacts(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    config_path = repo / "experiments" / "config-v3.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("stage: full\n", encoding="utf-8")
    selector_source = repo / "results" / "v3-selector-review"
    round2_source = selector_source / "round2"
    round2_source.mkdir(parents=True)
    for relative in round2_freezer.ROUND2_PACKAGE_FILES:
        path = round2_source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    for name in round2_freezer.ROUND2_ANALYSIS_FILES:
        (selector_source / name).write_text("{}\n", encoding="utf-8")
    for relative in round2_freezer.ROUND2_SOURCE_SNAPSHOT:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# source\n", encoding="utf-8")
    for relative in round2_freezer.ROUND2_DECISIONS:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# decision\n", encoding="utf-8")
    receipt = repo / "results" / "v3-full" / "round2_selector_launch_gate.json"
    receipt.parent.mkdir(parents=True)
    _write(receipt, {"gate": {"round2_source_sha256": {}}})

    destination = tmp_path / "frozen"
    monkeypatch.setattr(round2_freezer, "ROOT", repo)
    monkeypatch.setattr(
        round2_freezer,
        "load_v3_config",
        lambda _path: {
            "stage": "full",
            "experiment_id": "experiment",
            "results_raw": "results/v3-full/raw.csv",
        },
    )
    monkeypatch.setattr(
        round2_freezer, "validate_round2_launch_receipt", lambda *_args: receipt
    )
    monkeypatch.setattr(
        round2_freezer, "verify_v3_round2_frozen_bundle", lambda _target: {}
    )
    def fake_freeze(_config_path, staging_root):
        staged = Path(staging_root) / "experiment"
        legacy_selector = staged / "selector_review"
        legacy_selector.mkdir(parents=True)
        (legacy_selector / "round1_failed.json").write_text(
            "{}\n", encoding="utf-8"
        )
        _write(
            staged / "MANIFEST.json",
            {"schema_version": 3, "files": {}, "excluded_private_files": []},
        )
        return staged

    monkeypatch.setattr(round2_freezer, "freeze_v3", fake_freeze)
    frozen = round2_freezer.freeze_v3_round2(config_path, destination)
    target = destination / "experiment"
    assert frozen == target
    assert not (target / "selector_review" / "round1_failed.json").exists()
    assert (
        target
        / "selector_review"
        / "round2"
        / "v3_frontier_comparison_round2_manifest.json"
    ).is_file()
    assert not (
        target / "decisions" / "v3_selector_calibration_round1_diagnostic.json"
    ).exists()
    manifest = _read(target / "MANIFEST.json")
    assert manifest["round2_selector_gate_attached"] is True
    assert all("round1_failed" not in path for path in manifest["files"])
    assert not list(tmp_path.glob(".v3-round2-freeze-*"))


def test_frozen_verifier_rejects_legacy_bundle_without_round2_marker(tmp_path):
    target = tmp_path / "legacy"
    target.mkdir()
    _write(target / "MANIFEST.json", {"schema_version": 3, "files": {}})
    with pytest.raises(ValueError, match="round-2 gate marker"):
        round2_freezer.verify_v3_round2_frozen_bundle(target)


def test_frozen_verifier_binds_selector_hashes_and_rejects_source_escape(
    tmp_path, monkeypatch
):
    target = tmp_path / "frozen" / "experiment"
    selector = target / "selector_review"
    package = selector / "round2"
    for relative in round2_freezer.ROUND2_PACKAGE_FILES:
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    rubric = {"version": "round2-test"}
    summary = {
        "review_round": 2,
        "evidence_role": "confirmatory_independent_blinded_review",
        "freeze_ready": True,
        "rubric": rubric,
        "round2_adjudication_input": None,
        "round2_safety_confirmation": {"confirmation_path": None},
    }
    _write(selector / "summary.json", summary)
    for name in round2_freezer.ROUND2_ANALYSIS_FILES:
        path = selector / name
        if not path.exists():
            _write(path, {})
    validation = {
        "selector_inventory_sha256": "i" * 64,
        "rubric": rubric,
        "manifest_sha256": file_sha256(
            package / "v3_frontier_comparison_round2_manifest.json"
        ),
        "completed_review_sha256": {
            reviewer_id: file_sha256(
                package
                / "completed"
                / f"v3_frontier_comparison_round2_{reviewer_id}_complete.json"
            )
            for reviewer_id in ("R1", "R2")
        },
    }
    _write(selector / "round2_completion_validation.json", validation)
    config_path = target / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text("experiment_id: experiment\n", encoding="utf-8")
    source_hashes = {}
    for relative in (
        "experiments/prepare_v3_selector_round2.py",
        "experiments/analyze_v3_selector_round2.py",
        "experiments/run_v3_round2.py",
    ):
        path = target / "source_snapshot" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {relative}\n", encoding="utf-8")
        source_hashes[relative] = file_sha256(path)
    receipt = {
        "schema_version": 1,
        "status": "passed",
        "experiment_id": "experiment",
        "git_revision": "abc123",
        "config_sha256": file_sha256(config_path),
        "gate": {
            "status": "passed",
            "review_round": 2,
            "evidence_role": "confirmatory_independent_blinded_review",
            "selector_summary_sha256": file_sha256(selector / "summary.json"),
            "selector_final_manifest_sha256": file_sha256(
                selector / "final_manifest.json"
            ),
            "round2_completion_validation_sha256": file_sha256(
                selector / "round2_completion_validation.json"
            ),
            "round2_safety_queue_sha256": file_sha256(
                selector / "round2_safety_confirmation_queue.json"
            ),
            "round2_safety_confirmation_sha256": None,
            "selector_inventory_sha256": validation[
                "selector_inventory_sha256"
            ],
            "rubric": rubric,
            "round2_source_sha256": source_hashes,
        },
    }
    receipt_path = target / "decisions" / round2_runner.LAUNCH_RECEIPT_FILENAME
    _write(receipt_path, receipt)
    metadata = {
        "experiment_id": "experiment",
        "git_revision": "abc123",
        "run_record_manifest_sha256": "a" * 64,
        "round2_selector_gate": {
            "status": "passed",
            "receipt_path": receipt_path.name,
            "receipt_sha256": file_sha256(receipt_path),
        },
    }
    _write(target / "results" / "run_metadata.json", metadata)
    public_review_manifest = (
        target / "results" / "plain_dialogue_review" / "review_manifest.json"
    )
    human_summary = target / "results" / "human_results" / "human_summary.json"
    _write(public_review_manifest, {"schema_version": 1})
    _write(human_summary, {"schema_version": 4})

    def rewrite_manifest():
        files = {
            path.relative_to(target).as_posix(): file_sha256(path)
            for path in target.rglob("*")
            if path.is_file() and path.name != "MANIFEST.json"
        }
        _write(
            target / "MANIFEST.json",
            {
                "schema_version": 4,
                "round2_selector_gate_attached": True,
                "run_record_manifest_sha256": metadata[
                    "run_record_manifest_sha256"
                ],
                "review_manifest": {
                    "path": "results/plain_dialogue_review/review_manifest.json",
                    "sha256": file_sha256(public_review_manifest),
                },
                "human_summary": {
                    "path": "results/human_results/human_summary.json",
                    "sha256": file_sha256(human_summary),
                },
                "excluded_artifacts": [
                    "abandoned dialogue-review HTML applications",
                    "duplicated reviewer rubric copies",
                    "private pre-review annotation key",
                    "reviewer identity/private keys",
                    "raw reasoning content",
                ],
                "files": files,
            },
        )

    rewrite_manifest()
    monkeypatch.setattr(
        round2_freezer, "verify_v3_frontier_final_manifest", lambda _path: {}
    )
    verified_base = []
    monkeypatch.setattr(
        round2_freezer,
        "_verify_base_v3_evidence_semantics",
        lambda checked: verified_base.append(checked),
    )
    assert round2_freezer.verify_v3_round2_frozen_bundle(target)[
        "round2_selector_gate_attached"
    ] is True
    assert verified_base == [target.resolve()]

    summary["rubric"] = {"version": "tampered"}
    _write(selector / "summary.json", summary)
    rewrite_manifest()
    with pytest.raises(ValueError, match="launch receipt"):
        round2_freezer.verify_v3_round2_frozen_bundle(target)

    _write(selector / "summary.json", {**summary, "rubric": rubric})
    receipt["gate"]["selector_summary_sha256"] = file_sha256(
        selector / "summary.json"
    )
    receipt["gate"]["round2_source_sha256"] = {
        "../decisions/round2_selector_launch_gate.json": file_sha256(receipt_path)
    }
    _write(receipt_path, receipt)
    metadata["round2_selector_gate"]["receipt_sha256"] = file_sha256(receipt_path)
    _write(target / "results" / "run_metadata.json", metadata)
    rewrite_manifest()
    with pytest.raises(ValueError, match="source hashes"):
        round2_freezer.verify_v3_round2_frozen_bundle(target)
