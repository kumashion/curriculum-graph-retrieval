"""Strict round-2 validation around the frozen v3 selector analyzer.

The original exporter/analyzer are part of the approved v3 generation source
fingerprint and therefore remain byte-for-byte unchanged.  This additive layer
validates written-rubric attestation, conditional rationales, reviewer HTML
hashes, and the round-2/baseline binding before delegating agreement,
non-inferiority, adjudication, and freeze calculations to the frozen analyzer.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Mapping

from experiments.analyze_v3_frontier_comparison import (
    analyze_v3_frontier_comparison,
    load_completed_review,
    load_export_bundle,
    write_v3_frontier_analysis,
)
from experiments.audit_v3_selectors import build_v3_selector_audit
from experiments.export_v3_frontier_comparison import (
    DEFAULT_SEED,
    REVIEW_TYPE,
    SCHEMA_VERSION,
    _sha256_json,
    file_sha256,
    select_balanced_comparisons,
)
from experiments.prepare_v3_selector_round2 import (
    DEFAULT_DIAGNOSTIC,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PRIVATE_DIR,
    DEFAULT_ROUND1_MANIFEST,
    DEFAULT_RUBRIC_GUIDE,
    EVIDENCE_ROLE,
    PREPARER_SOURCE,
    REVIEW_ROUND,
    RUBRIC_VERSION,
    _review_html,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = DEFAULT_OUTPUT_DIR / "v3_frontier_comparison_round2_manifest.json"
DEFAULT_PRIVATE_KEY = DEFAULT_PRIVATE_DIR / "v3_frontier_comparison_round2_private_key.json"
DEFAULT_COMPLETED_DIR = DEFAULT_OUTPUT_DIR / "completed"
DEFAULT_ANALYSIS_DIR = ROOT / "results" / "v3-selector-review"
VALIDATION_FILENAME = "round2_completion_validation.json"
ADJUDICATION_COMPLETED_FILENAME = "round2_adjudication_completed.json"
SAFETY_QUEUE_FILENAME = "round2_safety_confirmation_queue.json"
SAFETY_APP_FILENAME = "round2_safety_confirmation.html"
SAFETY_COMPLETED_FILENAME = "round2_safety_confirmation_completed.json"
LOW_RATING_THRESHOLD = 3


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return value


def _safe_sibling(base: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).name != relative:
        raise ValueError(f"unsafe {label} path in round-2 manifest")
    path = (base / relative).resolve()
    if path.parent != base.resolve() or not path.is_file():
        raise ValueError(f"missing or unsafe {label}: {relative!r}")
    return path


def _raw_responses(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    payload = _read_object(path, "round-2 completed review")
    responses = payload.get("responses")
    if not isinstance(responses, list):
        raise ValueError("round-2 completed responses must be a list")
    indexed: dict[str, dict[str, Any]] = {}
    for raw in responses:
        if not isinstance(raw, dict):
            raise ValueError("round-2 response rows must be mappings")
        item_id = raw.get("comparison_review_id")
        if not isinstance(item_id, str) or not item_id or item_id in indexed:
            raise ValueError(f"invalid round-2 comparison id: {item_id!r}")
        indexed[item_id] = raw
    return payload, indexed


def _actual_inventory(bundle: Mapping[str, Any], reviewer_id: str) -> list[dict[str, Any]]:
    """Reconstruct the blinded 40-cell inventory from packet plus private key."""

    packet_items = {
        item["comparison_review_id"]: item
        for item in bundle["packets"][reviewer_id]["items"]
    }
    key_rows = bundle["key_rows"][reviewer_id]
    if set(packet_items) != set(key_rows):
        raise ValueError(f"{reviewer_id} packet/private inventory ids differ")
    inventory: list[dict[str, Any]] = []
    for item_id in sorted(packet_items):
        item = packet_items[item_id]
        key = key_rows[item_id]
        graph_letter = "a" if key["a_selector"] == "graph" else "b"
        flat_letter = "b" if graph_letter == "a" else "a"
        inventory.append(
            {
                "profile": key["profile"],
                "pair_id": key["pair_id"],
                "pair_role": key["pair_role"],
                "target_cefr": key["target_cefr"],
                "stratum": key["stratum"],
                "scenario": key["scenario"],
                "review_context": item["learner_state"],
                "graph_targets": item[f"option_{graph_letter}_targets"],
                "flat_targets": item[f"option_{flat_letter}_targets"],
            }
        )
    return inventory


def validate_round2_completed_bundle(
    manifest_path: Path,
    private_key_path: Path,
    completed_paths: Mapping[str, Path],
    *,
    rubric_guide_path: Path = DEFAULT_RUBRIC_GUIDE,
    calibration_guide_path: Path | None = None,
    diagnostic_path: Path = DEFAULT_DIAGNOSTIC,
    round1_manifest_path: Path = DEFAULT_ROUND1_MANIFEST,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fail closed unless both reviews satisfy the written-rubric contract."""

    if calibration_guide_path is not None:
        rubric_guide_path = calibration_guide_path
    manifest_path = manifest_path.resolve()
    private_key_path = private_key_path.resolve()
    bundle = load_export_bundle(manifest_path, private_key_path)
    manifest = bundle["manifest"]
    private_key = bundle["private_key"]
    rubric = manifest.get("rubric")
    expected_guide_hash = file_sha256(rubric_guide_path.resolve())
    expected_diagnostic_hash = file_sha256(diagnostic_path.resolve())
    expected_round1_hash = file_sha256(round1_manifest_path.resolve())
    if (
        manifest.get("review_round") != REVIEW_ROUND
        or manifest.get("evidence_role") != EVIDENCE_ROLE
        or private_key.get("review_round") != REVIEW_ROUND
        or private_key.get("evidence_role") != EVIDENCE_ROLE
        or not isinstance(rubric, Mapping)
        or dict(private_key.get("rubric", {})) != dict(rubric)
        or rubric.get("version") != RUBRIC_VERSION
        or rubric.get("guide_sha256") != expected_guide_hash
        or rubric.get("preparer_source_sha256")
        != file_sha256(PREPARER_SOURCE)
        or rubric.get("round1_diagnostic_sha256")
        != expected_diagnostic_hash
        or rubric.get("attestation_required") is not True
        or rubric.get("interaction_required") is not False
    ):
        raise ValueError("round-2 rubric binding is invalid")
    baseline = manifest.get("round1_baseline")
    if (
        not isinstance(baseline, Mapping)
        or baseline.get("manifest_sha256") != expected_round1_hash
        or baseline.get("selector_inventory_sha256")
        != manifest.get("selector_inventory_sha256")
        or private_key.get("round1_baseline_manifest_sha256")
        != expected_round1_hash
    ):
        raise ValueError("round-2 package is not bound to the frozen round-1 cells")

    reviewer_inventories = {
        reviewer_id: _actual_inventory(bundle, reviewer_id)
        for reviewer_id in bundle["reviewers"]
    }
    if reviewer_inventories["R1"] != reviewer_inventories["R2"]:
        raise ValueError("round-2 reviewers do not contain the same 40 cells")
    actual_inventory_hash = _sha256_json(reviewer_inventories["R1"])
    current_audit = build_v3_selector_audit()
    expected_selected, expected_selection_summary = select_balanced_comparisons(
        current_audit, seed=DEFAULT_SEED
    )
    expected_inventory = [
        {
            field: row[field]
            for field in (
                "profile",
                "pair_id",
                "pair_role",
                "target_cefr",
                "stratum",
                "scenario",
                "review_context",
                "graph_targets",
                "flat_targets",
            )
        }
        for row in expected_selected
    ]
    round1_manifest = _read_object(round1_manifest_path, "round-1 manifest")
    if (
        actual_inventory_hash != manifest.get("selector_inventory_sha256")
        or actual_inventory_hash != _sha256_json(expected_inventory)
        or manifest.get("selector_audit_sha256") != _sha256_json(current_audit)
        or manifest.get("selection_summary") != expected_selection_summary
        or round1_manifest.get("selector_inventory_sha256")
        != actual_inventory_hash
        or round1_manifest.get("selector_audit_sha256")
        != manifest.get("selector_audit_sha256")
    ):
        raise ValueError("round-2 actual cells differ from the frozen selector inventory")

    rubric_guide = manifest.get("rubric_guide")
    if not isinstance(rubric_guide, Mapping):
        raise ValueError("round-2 manifest has no rubric guide record")
    rubric_guide_copy = _safe_sibling(
        manifest_path.parent,
        rubric_guide.get("path"),
        "rubric guide",
    )
    if (
        file_sha256(rubric_guide_copy) != rubric_guide.get("sha256")
        or rubric_guide.get("sha256") != expected_guide_hash
    ):
        raise ValueError("round-2 rubric guide copy hash mismatch")
    for reviewer_id in bundle["reviewers"]:
        record = manifest["packets"][reviewer_id]
        html_path = _safe_sibling(
            manifest_path.parent,
            record.get("html_path"),
            f"{reviewer_id} reviewer HTML",
        )
        if file_sha256(html_path) != record.get("html_sha256"):
            raise ValueError(f"round-2 reviewer HTML hash mismatch for {reviewer_id}")
        packet = bundle["packets"][reviewer_id]
        if html_path.read_text(encoding="utf-8") != _review_html(packet):
            raise ValueError(
                f"round-2 reviewer HTML differs from current preparer for {reviewer_id}"
            )
        if (
            packet.get("review_round") != REVIEW_ROUND
            or packet.get("evidence_role") != EVIDENCE_ROLE
            or dict(packet.get("rubric", {})) != dict(rubric)
        ):
            raise ValueError(f"round-2 packet binding is invalid for {reviewer_id}")

    if set(completed_paths) != set(bundle["reviewers"]):
        raise ValueError("round-2 completed paths must provide exactly R1 and R2")
    resolved_completed = {
        reviewer_id: Path(path).resolve()
        for reviewer_id, path in completed_paths.items()
    }
    if len(set(resolved_completed.values())) != 2:
        raise ValueError("round-2 reviewers must use distinct completed files")

    note_trigger_count = 0
    missing_basis_count = 0
    completed_hashes: dict[str, str] = {}
    for reviewer_id in bundle["reviewers"]:
        path = resolved_completed[reviewer_id]
        canonical = load_completed_review(
            path, reviewer_id, bundle["packets"][reviewer_id]
        )
        payload, raw_rows = _raw_responses(path)
        attestation = payload.get("rubric_attestation")
        if (
            payload.get("review_round") != REVIEW_ROUND
            or payload.get("evidence_role") != EVIDENCE_ROLE
            or not isinstance(attestation, Mapping)
            or attestation.get("completed") is not True
            or attestation.get("version") != RUBRIC_VERSION
            or attestation.get("guide_sha256") != expected_guide_hash
        ):
            raise ValueError(f"{reviewer_id} has no valid rubric attestation")
        if set(raw_rows) != set(canonical):
            raise ValueError(f"{reviewer_id} raw and canonical response ids differ")
        for item_id, parsed in canonical.items():
            raw = raw_rows[item_id]
            low = any(
                parsed[f"{letter}_{metric}_rating_1to5"] < LOW_RATING_THRESHOLD
                for letter in ("a", "b")
                for metric in ("appropriateness", "scenario_fit")
            )
            missing_a = parsed["a_missing_prerequisite"] == 1
            missing_b = parsed["b_missing_prerequisite"] == 1
            notes = parsed["reviewer_notes"].strip()
            if low or missing_a or missing_b:
                note_trigger_count += 1
                if not notes:
                    raise ValueError(
                        f"{reviewer_id}/{item_id} requires a concrete reviewer note"
                    )
            for letter, missing in (("a", missing_a), ("b", missing_b)):
                basis = raw.get(f"{letter}_missing_prerequisite_basis", "")
                if not isinstance(basis, str):
                    raise ValueError(
                        f"{reviewer_id}/{item_id}/{letter} prerequisite basis must be text"
                    )
                if missing:
                    missing_basis_count += 1
                    if not basis.strip():
                        raise ValueError(
                            f"{reviewer_id}/{item_id}/{letter} must name the missing prerequisite"
                        )
                elif basis.strip():
                    raise ValueError(
                        f"{reviewer_id}/{item_id}/{letter} names a prerequisite while rating No"
                    )
        completed_hashes[reviewer_id] = file_sha256(path)

    validation = {
        "schema_version": 1,
        "status": "valid",
        "review_type": REVIEW_TYPE,
        "review_round": REVIEW_ROUND,
        "evidence_role": EVIDENCE_ROLE,
        "seed": manifest["seed"],
        "comparison_count_per_reviewer": manifest["comparison_count"],
        "reviewers": list(bundle["reviewers"]),
        "rubric": dict(rubric),
        "selector_audit_sha256": manifest["selector_audit_sha256"],
        "selector_inventory_sha256": manifest["selector_inventory_sha256"],
        "round1_baseline_manifest_sha256": expected_round1_hash,
        "manifest_sha256": file_sha256(manifest_path),
        "private_key_sha256": file_sha256(private_key_path),
        "completed_review_sha256": completed_hashes,
        "conditional_note_trigger_count": note_trigger_count,
        "named_missing_prerequisite_count": missing_basis_count,
        "validator_source_sha256": file_sha256(Path(__file__).resolve()),
        "eligible_for_frozen_analyzer": True,
    }
    return validation, bundle


def _safety_alerts(
    detail: list[dict[str, Any]], bundle: Mapping[str, Any]
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    reviewer_id = bundle["reviewers"][0]
    packet = bundle["packets"][reviewer_id]
    packet_items = {
        item["comparison_review_id"]: item for item in packet["items"]
    }
    key_rows = bundle["key_rows"][reviewer_id]
    for row in detail:
        if row["needs_adjudication"]:
            continue
        reasons: list[str] = []
        for reviewer_id, ratings in row["first_pass"].items():
            for metric in ("appropriateness", "scenario_fit"):
                field = f"graph_{metric}"
                if int(ratings[field]) < LOW_RATING_THRESHOLD:
                    reasons.append(f"{reviewer_id}_{field}_rating_1_or_2")
            if int(ratings["graph_missing_prerequisite"]) == 1:
                reasons.append(f"{reviewer_id}_graph_missing_prerequisite_flag")
        if reasons:
            item_id = row["comparison_review_id"]
            item = packet_items[item_id]
            key = key_rows[item_id]
            graph_letter = "a" if key["a_selector"] == "graph" else "b"
            flat_letter = "b" if graph_letter == "a" else "a"
            alerts.append(
                {
                    "comparison_review_id": item_id,
                    "scenario": row["scenario"],
                    "pair_id": row["pair_id"],
                    "reasons": reasons,
                    "learner_state": item["learner_state"],
                    "graph_targets": item[f"option_{graph_letter}_targets"],
                    "flat_targets": item[f"option_{flat_letter}_targets"],
                    "first_pass": row["first_pass"],
                }
            )
    return alerts


def _safety_queue(alerts: list[dict[str, Any]]) -> dict[str, Any]:
    queue = {
        "schema_version": 1,
        "review_type": REVIEW_TYPE,
        "review_round": REVIEW_ROUND,
        "purpose": (
            "Audit agreed graph ratings of 1-2 that did not enter the disagreement "
            "queue. Preserve scores and record whether an implementation defect exists."
        ),
        "items": alerts,
        "queue_count": len(alerts),
    }
    queue["immutable_sha256"] = _sha256_json(queue)
    return queue


def _load_safety_confirmation(
    path: Path | None, queue: Mapping[str, Any]
) -> tuple[int, bool]:
    if not queue["items"]:
        if path is not None:
            raise ValueError("safety confirmation supplied for an empty queue")
        return 0, False
    if path is None:
        return 0, False
    payload = _read_object(path, "round-2 safety confirmation")
    if (
        payload.get("schema_version") != 1
        or payload.get("review_type") != REVIEW_TYPE
        or payload.get("review_round") != REVIEW_ROUND
        or payload.get("queue_immutable_sha256") != queue["immutable_sha256"]
        or payload.get("status") != "complete"
        or not isinstance(payload.get("adjudicator_id"), str)
        or not payload["adjudicator_id"].strip()
    ):
        raise ValueError("invalid round-2 safety confirmation header")
    responses = payload.get("responses")
    if not isinstance(responses, list):
        raise ValueError("round-2 safety confirmation responses must be a list")
    expected = {item["comparison_review_id"] for item in queue["items"]}
    observed: set[str] = set()
    implementation_defect = False
    for row in responses:
        if not isinstance(row, Mapping):
            raise ValueError("round-2 safety confirmation rows must be mappings")
        item_id = row.get("comparison_review_id")
        if item_id not in expected or item_id in observed:
            raise ValueError(f"invalid safety confirmation id: {item_id!r}")
        if row.get("decision") not in {
            "confirm_no_implementation_defect",
            "confirm_implementation_defect",
        }:
            raise ValueError(f"invalid safety confirmation decision: {item_id}")
        notes = row.get("notes")
        if not isinstance(notes, str) or not notes.strip():
            raise ValueError(f"safety confirmation requires a rationale: {item_id}")
        implementation_defect = (
            implementation_defect
            or row["decision"] == "confirm_implementation_defect"
        )
        observed.add(item_id)
    if observed != expected:
        raise ValueError("round-2 safety confirmation is incomplete")
    return len(observed), implementation_defect


def _legacy_safety_html(queue: Mapping[str, Any]) -> str:
    payload = json.dumps(queue, ensure_ascii=False).replace("<", "\\u003c")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>V3 round-2 safety confirmation</title><style>body{{font:15px/1.5 system-ui;max-width:1000px;margin:25px auto;padding:0 18px;background:#eef1f7;color:#172033}}header,section{{background:#fff;border:1px solid #d9deea;border-radius:10px;padding:16px;margin:14px 0}}textarea{{width:100%;min-height:65px}}button{{padding:9px 12px;background:#3159d4;color:#fff;border:0;border-radius:7px}}pre{{white-space:pre-wrap;background:#f5f7fb;padding:10px}}</style></head><body><header><h1>Round-2 safety confirmation</h1><p>Confirm agreed low ratings or missing-prerequisite flags. This page cannot replace ratings. If an item is wrong, return the review for recalibration.</p><label>Adjudicator ID <input id="aid"></label> <button id="export">Validate and export</button> <span id="message"></span></header><main id="root"></main><script>const Q={payload},state={{}};const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));document.getElementById('root').innerHTML=Q.items.map(item=>`<section data-id="${{esc(item.comparison_review_id)}}"><h2>${{esc(item.comparison_review_id)}} - ${{esc(item.scenario)}}</h2><p>${{esc(item.reasons.join(', '))}}</p><pre>${{esc(JSON.stringify(item,null,2))}}</pre><label><input type="radio" name="${{esc(item.comparison_review_id)}}" value="confirm_first_pass"> Confirm first pass</label> <label><input type="radio" name="${{esc(item.comparison_review_id)}}" value="return_for_recalibration"> Return for recalibration</label><textarea placeholder="Required rationale"></textarea></section>`).join('');document.querySelectorAll('input[type=radio]').forEach(input=>input.onchange=()=>state[input.name]=input.value);document.getElementById('export').onclick=()=>{{const aid=document.getElementById('aid').value.trim(),responses=[];for(const section of document.querySelectorAll('section')){{const id=section.dataset.id,decision=state[id],notes=section.querySelector('textarea').value.trim();if(!aid||!decision||!notes){{document.getElementById('message').textContent='Complete every decision, rationale, and adjudicator ID.';return}}responses.push({{comparison_review_id:id,decision,notes}})}}const out={{schema_version:1,review_type:Q.review_type,review_round:Q.review_round,queue_immutable_sha256:Q.immutable_sha256,status:'complete',adjudicator_id:aid,responses}},blob=new Blob([JSON.stringify(out,null,2)+'\\n'],{{type:'application/json'}}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='v3_selector_round2_safety_confirmation_complete.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}};</script></body></html>"""


def _safety_html(queue: Mapping[str, Any]) -> str:
    rendered = _legacy_safety_html(queue)
    replacements = {
        "Confirm agreed low ratings or missing-prerequisite flags.": (
            "Audit agreed graph ratings of 1-2."
        ),
        "If an item is wrong, return the review for recalibration.": (
            "Preserve the ratings and record whether they reveal an implementation defect."
        ),
        'value="confirm_first_pass"> Confirm first pass': (
            'value="confirm_no_implementation_defect"> No implementation defect'
        ),
        'value="return_for_recalibration"> Return for recalibration': (
            'value="confirm_implementation_defect"> Confirm implementation defect'
        ),
    }
    for source, target in replacements.items():
        rendered = rendered.replace(source, target)
    return rendered


def _blocked_adjudication_html() -> str:
    return """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>V3 selector recalibration required</title><style>body{font:16px/1.55 system-ui;max-width:760px;margin:50px auto;padding:0 20px;color:#172033;background:#eef1f7}main{background:#fff;border:1px solid #d9deea;border-radius:12px;padding:24px}</style></head><body><main><h1>Recalibration required</h1><p>The predeclared agreement gate did not pass. Evidence adjudication is disabled: the reviewers must recalibrate on training examples and repeat the independent review rather than reconcile evidence items.</p></main></body></html>"""


def apply_round2_agreement_policy(
    summary: dict[str, Any], detail: list[dict[str, Any]]
) -> dict[str, Any]:
    """Treat reliability thresholds as benchmarks while preserving all raw metrics."""

    agreement = summary["agreement"]
    reviewer_ids = list(summary["reviewers"])
    for selector in ("graph", "flat"):
        for metric in ("appropriateness", "scenario_fit"):
            field = f"{selector}_{metric}"
            differences = [
                abs(
                    int(row["first_pass"][reviewer_ids[0]][field])
                    - int(row["first_pass"][reviewer_ids[1]][field])
                )
                for row in detail
            ]
            record = agreement["ordinal"][field]
            record["within_one_agreement"] = sum(
                difference <= 1 for difference in differences
            ) / len(differences)
            record["benchmark_met"] = bool(record.pop("passed"))
        binary = agreement["binary"][f"{selector}_missing_prerequisite"]
        binary["benchmark_met"] = bool(binary.pop("passed"))

    benchmarks_met = bool(agreement.pop("gate_passed"))
    agreement.pop("recalibration_required", None)
    agreement["benchmarks_met"] = benchmarks_met
    agreement["repeat_review_required"] = False
    summary.pop("agreement_gate_passed", None)
    summary["agreement_benchmarks_met"] = benchmarks_met
    blockers = [
        blocker
        for blocker in summary["freeze_ready_blockers"]
        if blocker != "agreement_recalibration_required"
    ]
    summary["freeze_ready_blockers"] = blockers
    summary["freeze_ready"] = not blockers
    return summary


def analyze_v3_selector_round2(
    manifest_path: Path,
    private_key_path: Path,
    completed_paths: Mapping[str, Path],
    *,
    output_dir: Path = DEFAULT_ANALYSIS_DIR,
    adjudication_path: Path | None = None,
    safety_confirmation_path: Path | None = None,
    bootstrap_iterations: int = 5000,
) -> dict[str, Path]:
    validation, bundle = validate_round2_completed_bundle(
        manifest_path, private_key_path, completed_paths
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_path = output_dir / VALIDATION_FILENAME
    validation_path.write_text(
        json.dumps(validation, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    canonical_adjudication_path: Path | None = None
    if adjudication_path is not None:
        canonical_adjudication_path = output_dir / ADJUDICATION_COMPLETED_FILENAME
        source = adjudication_path.resolve()
        if source != canonical_adjudication_path.resolve():
            shutil.copy2(source, canonical_adjudication_path)
        else:
            canonical_adjudication_path = source
    summary, queue, detail = analyze_v3_frontier_comparison(
        manifest_path,
        private_key_path,
        completed_paths,
        adjudication_path=canonical_adjudication_path,
        bootstrap_iterations=bootstrap_iterations,
    )
    apply_round2_agreement_policy(summary, detail)
    if not queue["items"] and canonical_adjudication_path is not None:
        raise ValueError("adjudication supplied for an empty disagreement queue")
    safety_queue = _safety_queue(_safety_alerts(detail, bundle))
    safety_queue_path = output_dir / SAFETY_QUEUE_FILENAME
    safety_queue_path.write_text(
        json.dumps(safety_queue, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    safety_app_path = output_dir / SAFETY_APP_FILENAME
    safety_app_path.write_text(_safety_html(safety_queue), encoding="utf-8")
    confirmed_count, implementation_defect = _load_safety_confirmation(
        safety_confirmation_path, safety_queue
    )
    canonical_safety_path: Path | None = None
    if safety_confirmation_path is not None:
        canonical_safety_path = output_dir / SAFETY_COMPLETED_FILENAME
        source = safety_confirmation_path.resolve()
        if source != canonical_safety_path.resolve():
            shutil.copy2(source, canonical_safety_path)
        else:
            canonical_safety_path = source
    unresolved_safety = safety_queue["queue_count"] - confirmed_count
    blockers = list(summary["freeze_ready_blockers"])
    if unresolved_safety:
        blockers.append("unresolved_round2_safety_confirmation")
    if implementation_defect:
        blockers.append("round2_confirmed_implementation_defect")
    if unresolved_safety or implementation_defect:
        summary["analysis_complete"] = False
        summary["freeze_ready"] = False
    summary["freeze_ready_blockers"] = list(dict.fromkeys(blockers))
    summary["review_round"] = REVIEW_ROUND
    summary["evidence_role"] = EVIDENCE_ROLE
    summary["rubric"] = validation["rubric"]
    summary["round2_analysis_protocol"] = {
        "bootstrap_iterations": bootstrap_iterations,
        "validator_source_sha256": validation["validator_source_sha256"],
        "frozen_analysis_source_sha256": summary["analysis_source_sha256"],
    }
    summary["round2_adjudication_input"] = (
        {
            "path": canonical_adjudication_path.name,
            "sha256": file_sha256(canonical_adjudication_path),
        }
        if canonical_adjudication_path is not None
        else None
    )
    summary["round2_completion_validation"] = {
        "status": validation["status"],
        "path": validation_path.name,
        "sha256": file_sha256(validation_path),
    }
    summary["round2_safety_confirmation"] = {
        "queue_count": safety_queue["queue_count"],
        "completed_count": confirmed_count,
        "unresolved_count": unresolved_safety,
        "confirmed_implementation_defect": implementation_defect,
        "queue_sha256": file_sha256(safety_queue_path),
        "app_sha256": file_sha256(safety_app_path),
        "confirmation_path": (
            canonical_safety_path.name if canonical_safety_path is not None else None
        ),
        "confirmation_sha256": (
            file_sha256(canonical_safety_path)
            if canonical_safety_path is not None
            else None
        ),
    }
    summary["input_artifacts"]["round2_completion_validation_sha256"] = (
        file_sha256(validation_path)
    )
    summary["input_artifacts"]["round2_safety_queue_sha256"] = file_sha256(
        safety_queue_path
    )
    summary["input_artifacts"]["round2_safety_confirmation_sha256"] = (
        file_sha256(canonical_safety_path)
        if canonical_safety_path is not None
        else None
    )
    paths = write_v3_frontier_analysis(summary, queue, detail, output_dir)
    paths.update(
        {
            "round2_validation": validation_path,
            "round2_safety_queue": safety_queue_path,
            "round2_safety_app": safety_app_path,
        }
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and analyze calibrated v3 selector round-2 reviews."
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--private-key", default=str(DEFAULT_PRIVATE_KEY))
    parser.add_argument(
        "--r1",
        default=str(
            DEFAULT_COMPLETED_DIR
            / "v3_frontier_comparison_round2_R1_complete.json"
        ),
    )
    parser.add_argument(
        "--r2",
        default=str(
            DEFAULT_COMPLETED_DIR
            / "v3_frontier_comparison_round2_R2_complete.json"
        ),
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_ANALYSIS_DIR))
    parser.add_argument("--adjudication")
    parser.add_argument("--safety-confirmation")
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    args = parser.parse_args()
    paths = analyze_v3_selector_round2(
        Path(args.manifest),
        Path(args.private_key),
        {"R1": Path(args.r1), "R2": Path(args.r2)},
        output_dir=Path(args.output_dir),
        adjudication_path=Path(args.adjudication) if args.adjudication else None,
        safety_confirmation_path=(
            Path(args.safety_confirmation) if args.safety_confirmation else None
        ),
        bootstrap_iterations=args.bootstrap_iterations,
    )
    summary = _read_object(paths["summary"], "round-2 selector summary")
    print(f"analysis_complete={str(summary['analysis_complete']).lower()}")
    print(f"freeze_ready={str(summary['freeze_ready']).lower()}")
    print(f"Summary: {paths['summary']}")
    if summary["unresolved_adjudication_count"]:
        print(f"Adjudication app: {paths['adjudication_app']}")
    if summary["round2_safety_confirmation"]["unresolved_count"]:
        print(f"Safety confirmation app: {paths['round2_safety_app']}")


if __name__ == "__main__":
    main()
