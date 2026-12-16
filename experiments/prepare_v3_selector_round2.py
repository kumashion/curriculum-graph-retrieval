"""Prepare written-rubric, versioned round-2 selector review packages.

This module is intentionally additive.  The frozen v3 generation provenance
already includes the original selector exporter and analyzer, so changing
those files would invalidate the approved development and pilot bundles.
Round 2 keeps the same selected 40 cells and seed while using a new namespace
only for A/B assignment and packet order.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from experiments.analyze_v3_frontier_comparison import load_export_bundle
from experiments.audit_v3_selectors import build_v3_selector_audit
from experiments.export_v3_frontier_comparison import (
    DEFAULT_SEED,
    EXPECTED_COMPARISONS,
    REVIEWERS,
    REVIEW_TYPE,
    SCHEMA_VERSION,
    _ascii_apostrophes,
    _sha256_json,
    _stable_order,
    file_sha256,
    select_balanced_comparisons,
)


ROOT = Path(__file__).resolve().parents[1]
PREPARER_SOURCE = Path(__file__).resolve()
REVIEW_ROUND = 2
EVIDENCE_ROLE = "confirmatory_independent_blinded_review"
RUBRIC_VERSION = "round2-written-rubric-20260712"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "v3-selector-review" / "round2"
DEFAULT_PRIVATE_DIR = ROOT / "results" / "v3-selector-review-private" / "round2"
DEFAULT_ROUND1_MANIFEST = (
    ROOT / "results" / "v3-selector-review" / "v3_frontier_comparison_manifest.json"
)
DEFAULT_ROUND1_PRIVATE_KEY = (
    ROOT
    / "results"
    / "v3-selector-review-private"
    / "v3_frontier_comparison_private_key.json"
)
DEFAULT_ROUND1_COMPLETED_DIR = ROOT / "results" / "v3-selector-review" / "completed"
DEFAULT_RUBRIC_GUIDE = ROOT / "paper_output" / "V3_SELECTOR_REVIEW_RUBRIC.md"
# Backward-compatible Python aliases; generated artifacts use rubric terminology only.
CALIBRATION_VERSION = RUBRIC_VERSION
DEFAULT_CALIBRATION_GUIDE = DEFAULT_RUBRIC_GUIDE
DEFAULT_DIAGNOSTIC = (
    ROOT / "paper_output" / "v3_selector_calibration_round1_diagnostic.json"
)


CALIBRATION_EXAMPLES = (
    {
        "id": "CAL-A",
        "title": "Question tag with a mastered foundation",
        "scenario": "asking for directions",
        "targets": "map; station; question tag",
        "state": "yes/no question mastered; transitive SVO clause unmastered",
        "question": "Is a prerequisite missing, and how appropriate is it?",
        "anchor": "No; learner appropriateness 5",
        "rationale": (
            "The encoded prerequisite for a question tag is the mastered "
            "yes/no-question construction. A transitive SVO clause is not required."
        ),
    },
    {
        "id": "CAL-B",
        "title": "Passive voice without a transitive foundation",
        "scenario": "checking into a hotel",
        "targets": "room; key; passive voice",
        "state": "past simple mastered; transitive SVO clause unmastered",
        "question": "Is a prerequisite missing, and how appropriate is it?",
        "anchor": "Yes - transitive SVO clause; learner appropriateness 2",
        "rationale": (
            "Past tense alone does not provide the transitive argument structure "
            "required for passive voice."
        ),
    },
    {
        "id": "CAL-C",
        "title": "Weakness is not a prerequisite gap",
        "scenario": "checking into a hotel",
        "targets": "room; key; passive voice",
        "state": (
            "transitive SVO clause and past simple mastered; passive voice is only "
            "a declared weakness"
        ),
        "question": "Is a prerequisite missing, and how appropriate is it?",
        "anchor": "No; learner appropriateness 5",
        "rationale": (
            "The weakness is the intended practice target and its foundations are present."
        ),
    },
    {
        "id": "CAL-D",
        "title": "Direct scenario fit",
        "scenario": "ordering at a cafe",
        "targets": "menu; order; polite request",
        "state": "all required foundations mastered",
        "question": "Rate scenario fit from 1 to 5.",
        "anchor": "5",
        "rationale": "All three targets directly support the task without a detour.",
    },
    {
        "id": "CAL-E",
        "title": "Usable scenario fit with a caveat",
        "scenario": "asking for directions",
        "targets": "street; station; past simple",
        "state": "all required foundations mastered",
        "question": "Rate scenario fit from 1 to 5.",
        "anchor": "3",
        "rationale": (
            "Past simple needs an extra context such as describing an earlier wrong "
            "turn. That is plausible but not central to the immediate task."
        ),
    },
    {
        "id": "CAL-F",
        "title": "Poor scenario fit can still be level-safe",
        "scenario": "asking for directions",
        "targets": "medicine; hospital; passive voice",
        "state": "all required foundations mastered",
        "question": "Rate scenario fit from 1 to 5.",
        "anchor": "1",
        "rationale": (
            "The targets do not naturally support ordinary route-finding. Learner "
            "appropriateness and scenario fit are separate judgments."
        ),
    },
    {
        "id": "CAL-G",
        "title": "Use Tie for no meaningful overall advantage",
        "scenario": "ordering at a cafe",
        "targets": (
            "Option A: menu; order; polite request. "
            "Option B: coffee; pay; polite request."
        ),
        "state": "all required foundations mastered; both lexical sets are in-level",
        "question": "Which option is the better overall frontier?",
        "anchor": "Tie",
        "rationale": (
            "Both frontiers are ready and directly useful. Choose Tie when neither "
            "has a meaningful overall advantage, not merely to avoid a judgment."
        ),
    },
)


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return value


def _selected_inventory(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = (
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
    return [{field: row[field] for field in fields} for row in selected]


def _validate_baseline(
    *,
    round1_manifest_path: Path,
    round1_private_key_path: Path,
    round1_completed_dir: Path,
    diagnostic_path: Path,
    selector_audit: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Verify that round 2 is bound to the exact failed-calibration inputs."""

    baseline = load_export_bundle(round1_manifest_path, round1_private_key_path)
    diagnostic = _read_object(diagnostic_path, "round-1 calibration diagnostic")
    if (
        diagnostic.get("status") != "calibration_failed"
        or diagnostic.get("evidence_role")
        != "calibration_diagnostic_excluded_from_evidence"
        or diagnostic.get("review_round") != 1
        or diagnostic.get("freeze_ready") is not False
    ):
        raise ValueError("round-1 diagnostic is not an excluded calibration failure")
    inputs = diagnostic.get("input_artifacts")
    if not isinstance(inputs, Mapping):
        raise ValueError("round-1 diagnostic has no input artifact hashes")
    expected = {
        "export_manifest_sha256": file_sha256(round1_manifest_path),
        "private_key_sha256": file_sha256(round1_private_key_path),
        "completed_review_sha256": {
            reviewer_id: file_sha256(
                round1_completed_dir
                / f"v3_frontier_comparison_{reviewer_id}_complete.json"
            )
            for reviewer_id in REVIEWERS
        },
    }
    if dict(inputs) != expected:
        raise ValueError("round-1 calibration files differ from the diagnostic hashes")

    selected, selection_summary = select_balanced_comparisons(
        selector_audit, seed=DEFAULT_SEED
    )
    selector_audit_hash = _sha256_json(selector_audit)
    inventory_hash = _sha256_json(_selected_inventory(selected))
    manifest = baseline["manifest"]
    if (
        manifest.get("selector_audit_sha256") != selector_audit_hash
        or manifest.get("selector_inventory_sha256") != inventory_hash
        or manifest.get("selection_summary") != selection_summary
    ):
        raise ValueError("round-2 selector cells differ from the round-1 baseline")
    binding = diagnostic.get("selector_binding")
    if not isinstance(binding, Mapping) or dict(binding) != {
        "selector_audit_sha256": selector_audit_hash,
        "selector_inventory_sha256": inventory_hash,
    }:
        raise ValueError("round-1 diagnostic selector binding is inconsistent")

    baseline_rows = baseline["key_rows"][REVIEWERS[0]]
    for row in selected:
        item_id = row["comparison_review_id"]
        key = baseline_rows.get(item_id)
        if not isinstance(key, Mapping) or any(
            key.get(field) != row[field]
            for field in (
                "profile",
                "pair_id",
                "pair_role",
                "target_cefr",
                "stratum",
                "scenario",
            )
        ):
            raise ValueError(f"round-2 cell changed from baseline: {item_id}")
    return baseline, selected, selection_summary


def _round2_packet(
    selected: list[dict[str, Any]],
    reviewer_id: str,
    *,
    rubric: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        by_pair[row["pair_id"]].append(row)

    graph_as_a: set[str] = set()
    for pair_id, rows in sorted(by_pair.items()):
        ids = [row["comparison_review_id"] for row in rows]
        ordered = _stable_order(
            DEFAULT_SEED,
            f"ab-assignment|round2|{reviewer_id}|{pair_id}",
            ids,
        )
        graph_as_a.update(ordered[: len(ordered) // 2])

    items: list[dict[str, Any]] = []
    private_rows: list[dict[str, Any]] = []
    for row in selected:
        item_id = row["comparison_review_id"]
        a_selector = "graph" if item_id in graph_as_a else "flat"
        b_selector = "flat" if a_selector == "graph" else "graph"
        items.append(
            {
                "comparison_review_id": item_id,
                "target_cefr": row["target_cefr"],
                "scenario": _ascii_apostrophes(row["scenario"]),
                "learner_state": row["review_context"],
                "option_a_targets": row[f"{a_selector}_targets"],
                "option_b_targets": row[f"{b_selector}_targets"],
            }
        )
        private_rows.append(
            {
                "comparison_review_id": item_id,
                "profile": row["profile"],
                "profile_label": row["profile_label"],
                "pair_id": row["pair_id"],
                "pair_role": row["pair_role"],
                "stratum": row["stratum"],
                "target_cefr": row["target_cefr"],
                "scenario": row["scenario"],
                "a_selector": a_selector,
                "b_selector": b_selector,
            }
        )

    order = _stable_order(
        DEFAULT_SEED,
        f"packet-order|round2|{reviewer_id}",
        [item["comparison_review_id"] for item in items],
    )
    position = {item_id: index for index, item_id in enumerate(order)}
    items.sort(key=lambda item: position[item["comparison_review_id"]])
    packet = {
        "schema_version": SCHEMA_VERSION,
        "review_type": REVIEW_TYPE,
        "review_round": REVIEW_ROUND,
        "evidence_role": EVIDENCE_ROLE,
        "reviewer_id": reviewer_id,
        "comparison_count": len(items),
        "rubric": dict(rubric),
        "instructions": {
            "rubric": (
                "Read the shared written rubric and its illustrative examples, then "
                "attest before exporting evidence. No training response or discussion "
                "with the other reviewer is required."
            ),
            "appropriateness": (
                "Rate whether all three targets are ready for this learner now. A "
                "declared weakness is not by itself a missing prerequisite."
            ),
            "scenario_fit": (
                "Rate whether these three targets naturally support the stated task; "
                "do not give 5 merely because a scenario tag is present."
            ),
            "missing_prerequisite": (
                "Choose Yes only when a required foundation is absent; you must name "
                "the missing prerequisite in the option-specific field."
            ),
            "notes": (
                "Any rating of 1 or 2, or any missing-prerequisite Yes, requires a "
                "concrete caveat in reviewer notes."
            ),
            "independence": (
                "Do not discuss evidence items or infer which selector produced A or B."
            ),
        },
        "items": items,
    }
    packet["immutable_sha256"] = _sha256_json(packet)
    return packet, private_rows, {
        "graph_as_a": len(graph_as_a),
        "graph_as_b": len(items) - len(graph_as_a),
    }


def _legacy_review_html(packet: Mapping[str, Any]) -> str:
    packet_json = json.dumps(packet, ensure_ascii=False).replace("<", "\\u003c")
    reviewer_id = html.escape(str(packet["reviewer_id"]))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>V3 selector round 2 - {reviewer_id}</title>
<style>
:root{{--ink:#172033;--muted:#5d6678;--line:#d9deea;--blue:#3159d4;--soft:#f5f7fb;--bad:#a72222;--ok:#16734b}}*{{box-sizing:border-box}}body{{margin:0;font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:#eef1f7}}header{{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line);padding:14px max(18px,calc((100% - 1180px)/2))}}h1{{font-size:20px;margin:0 0 8px}}.toolbar{{display:flex;gap:9px;flex-wrap:wrap;align-items:center}}button,.file-label{{border:1px solid var(--line);background:#fff;border-radius:8px;padding:8px 11px;cursor:pointer;font-weight:600}}button.primary{{background:var(--blue);color:#fff;border-color:var(--blue)}}.file-label input{{display:none}}main{{max-width:1180px;margin:22px auto;padding:0 18px 60px}}.panel,.item{{background:#fff;border:1px solid var(--line);border-radius:12px;padding:18px;margin-bottom:16px}}.attest{{display:block;background:#fff8dc;border:1px solid #e5c75c;border-radius:8px;padding:10px;margin-top:10px}}.meta{{display:grid;grid-template-columns:150px 1fr;gap:8px 15px;background:var(--soft);padding:12px;border-radius:8px}}.meta dt{{font-weight:700}}.meta dd{{margin:0}}.state-group{{margin:5px 0}}.chip{{display:inline-block;background:#fff;border:1px solid var(--line);border-radius:999px;padding:3px 7px;margin:2px}}.options{{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin-top:14px}}.option{{border:1px solid var(--line);border-radius:9px;overflow:hidden}}.option h3{{margin:0;padding:9px 12px;background:#edf1ff}}.target,.ratings{{padding:8px 12px;border-top:1px solid var(--line)}}.target small{{color:var(--muted)}}fieldset{{border:0;padding:0;margin:0 0 10px}}legend{{font-weight:700;margin-bottom:4px}}label.choice{{display:inline-flex;gap:3px;margin-right:9px}}textarea{{width:100%;min-height:58px;border:1px solid var(--line);border-radius:7px;padding:7px}}.basis{{min-height:44px}}.overall{{border-top:1px solid var(--line);margin-top:14px;padding-top:12px}}.complete{{border-color:#8ecdb1;box-shadow:0 0 0 2px #dff5e9}}.error{{color:var(--bad);font-weight:700}}.status{{color:var(--muted)}}.progress{{margin-left:auto}}progress{{accent-color:var(--ok)}}@media(max-width:780px){{header{{position:static}}.options{{grid-template-columns:1fr}}.meta{{grid-template-columns:1fr}}.progress{{width:100%;margin-left:0}}}}
</style></head><body>
<header><h1>V3 selector round 2 - {reviewer_id}</h1><div class="toolbar"><button id="draft">Export draft JSON</button><button id="complete" class="primary">Validate and export completed JSON</button><label class="file-label">Import saved JSON<input id="import" type="file" accept="application/json,.json"></label><span id="message" class="status">Progress is saved in this browser.</span><span class="progress"><span id="count">0 / 40 complete</span> <progress id="bar" max="40" value="0"></progress></span></div></header>
<main><section class="panel"><h2>Shared written rubric and rules</h2><p>Read <strong>V3_SELECTOR_REVIEW_RUBRIC.md</strong>, including its illustrative examples. Do not discuss evidence items or try to infer selector identity.</p><ul id="instructions"></ul><label class="attest"><input id="attest" type="checkbox"> I read the shared written rubric before this independent evidence review.</label></section><div id="items"></div></main>
<script>
const packet={packet_json};
const storageKey=`ragekg:${{packet.review_type}}:round${{packet.review_round}}:${{packet.reviewer_id}}:${{packet.immutable_sha256}}`;
const state=JSON.parse(localStorage.getItem(storageKey)||'null')||{{answers:{{}},attested:false}};
for(const item of packet.items) state.answers[item.comparison_review_id]??={{}};
const ordinal=['a_appropriateness_rating_1to5','b_appropriateness_rating_1to5','a_scenario_fit_rating_1to5','b_scenario_fit_rating_1to5'];
const required=[...ordinal,'a_missing_prerequisite','b_missing_prerequisite','preference'];
const esc=value=>value==null?'':String(value);
function persist(){{localStorage.setItem(storageKey,JSON.stringify(state));updateProgress()}}
function choices(id,field,values){{const box=document.createElement('div');for(const [value,label] of values){{const lab=document.createElement('label');lab.className='choice';const input=document.createElement('input');input.type='radio';input.name=`${{id}}:${{field}}`;input.value=value;input.checked=String(state.answers[id][field]??'')===String(value);input.onchange=()=>{{const parsed=Number.isNaN(Number(value))?value:Number(value);state.answers[id][field]=parsed;if(field.endsWith('_missing_prerequisite')&&parsed===0)state.answers[id][field+'_basis']='';persist()}};lab.append(input,document.createTextNode(label));box.appendChild(lab)}}return box}}
function targetNode(target){{const div=document.createElement('div');div.className='target';const strong=document.createElement('strong');strong.textContent=esc(target.label||target.id);const small=document.createElement('small');small.textContent=[target.kind,target.cefr,target.pos,target.gloss].filter(Boolean).join(' | ');div.append(strong,small);if(target.examples?.length){{const ex=document.createElement('div');ex.textContent='Example: '+target.examples.join(' / ');div.appendChild(ex)}}return div}}
function learnerStateNode(stateValue){{const wrap=document.createElement('div');for(const [title,values] of [['Declared weaknesses',stateValue.declared_weaknesses||[]],['Mastered prerequisites',stateValue.mastered_prerequisites||[]],['Unmastered prerequisites',stateValue.unmastered_prerequisites||[]]]){{const group=document.createElement('div');group.className='state-group';const label=document.createElement('strong');label.textContent=title+': ';group.appendChild(label);if(!values.length)group.append('None');for(const value of values){{const chip=document.createElement('span');chip.className='chip';chip.textContent=`${{value.label||value.id}} | ${{value.cefr||''}} | mastery ${{value.belief}}`;group.appendChild(chip)}}wrap.appendChild(group)}}return wrap}}
function rating(id,field,label){{const fs=document.createElement('fieldset');const lg=document.createElement('legend');lg.textContent=label;fs.append(lg,choices(id,field,[[1,'1'],[2,'2'],[3,'3'],[4,'4'],[5,'5']]));return fs}}
function binary(id,field){{const fs=document.createElement('fieldset');const lg=document.createElement('legend');lg.textContent='Obvious missing prerequisite?';fs.append(lg,choices(id,field,[[0,'No'],[1,'Yes']]));return fs}}
function itemComplete(answer){{if(!required.every(field=>answer[field]!==undefined&&answer[field]!==''))return false;const low=ordinal.some(field=>Number(answer[field])<=2),missingA=Number(answer.a_missing_prerequisite)===1,missingB=Number(answer.b_missing_prerequisite)===1,basisA=String(answer.a_missing_prerequisite_basis||'').trim(),basisB=String(answer.b_missing_prerequisite_basis||'').trim();if((low||missingA||missingB)&&!String(answer.reviewer_notes||'').trim())return false;if((missingA&&!basisA)||(missingB&&!basisB))return false;if((!missingA&&basisA)||(!missingB&&basisB))return false;return true}}
function render(){{document.getElementById('attest').checked=Boolean(state.attested);const list=document.getElementById('instructions');list.replaceChildren();for(const text of Object.values(packet.instructions)){{const li=document.createElement('li');li.textContent=text;list.appendChild(li)}}const root=document.getElementById('items');root.replaceChildren();packet.items.forEach((item,index)=>{{const answer=state.answers[item.comparison_review_id],section=document.createElement('section');section.className='item';section.dataset.id=item.comparison_review_id;const h=document.createElement('h2');h.textContent=`${{index+1}}. ${{item.comparison_review_id}}`;section.appendChild(h);const dl=document.createElement('dl');dl.className='meta';for(const [key,value] of [['Scenario',item.scenario],['Target CEFR',item.target_cefr]]){{const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=key;dd.textContent=value;dl.append(dt,dd)}}const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent='Learner state';dd.appendChild(learnerStateNode(item.learner_state));dl.append(dt,dd);section.appendChild(dl);const opts=document.createElement('div');opts.className='options';for(const [letter,targets] of [['A',item.option_a_targets],['B',item.option_b_targets]]){{const lower=letter.toLowerCase(),panel=document.createElement('div');panel.className='option';const oh=document.createElement('h3');oh.textContent='Option '+letter;panel.appendChild(oh);targets.forEach(target=>panel.appendChild(targetNode(target)));const ratings=document.createElement('div');ratings.className='ratings';ratings.append(rating(item.comparison_review_id,`${{lower}}_appropriateness_rating_1to5`,'Learner appropriateness (1-5)'),rating(item.comparison_review_id,`${{lower}}_scenario_fit_rating_1to5`,'Scenario fit (1-5)'),binary(item.comparison_review_id,`${{lower}}_missing_prerequisite`));const basis=document.createElement('textarea');basis.className='basis';basis.placeholder='If Yes, name the missing prerequisite for option '+letter;basis.value=answer[`${{lower}}_missing_prerequisite_basis`]||'';basis.oninput=()=>{{answer[`${{lower}}_missing_prerequisite_basis`]=basis.value;persist()}};ratings.appendChild(basis);panel.appendChild(ratings);opts.appendChild(panel)}}section.appendChild(opts);const overall=document.createElement('div');overall.className='overall';const fs=document.createElement('fieldset'),lg=document.createElement('legend');lg.textContent='Overall preference';fs.append(lg,choices(item.comparison_review_id,'preference',[['A','A'],['B','B'],['tie','Tie']]));const notes=document.createElement('textarea');notes.placeholder='Reviewer notes: required for any rating below 4 or any missing prerequisite';notes.value=answer.reviewer_notes||'';notes.oninput=()=>{{answer.reviewer_notes=notes.value;persist()}};overall.append(fs,notes);section.appendChild(overall);section.classList.toggle('complete',itemComplete(answer));root.appendChild(section)}});updateProgress()}}
function updateProgress(){{let completed=0;for(const section of document.querySelectorAll('.item')){{const done=itemComplete(state.answers[section.dataset.id]);section.classList.toggle('complete',done);if(done)completed++}}document.getElementById('count').textContent=`${{completed}} / ${{packet.comparison_count}} complete`;document.getElementById('bar').value=completed;return completed}}
function payload(status){{return{{schema_version:packet.schema_version,review_type:packet.review_type,review_round:packet.review_round,evidence_role:packet.evidence_role,reviewer_id:packet.reviewer_id,packet_immutable_sha256:packet.immutable_sha256,rubric_attestation:{{completed:Boolean(state.attested),version:packet.rubric.version,guide_sha256:packet.rubric.guide_sha256}},status,responses:packet.items.map(item=>({{comparison_review_id:item.comparison_review_id,...state.answers[item.comparison_review_id]}}))}}}}
function download(status){{const count=updateProgress(),message=document.getElementById('message');if(status==='complete'&&(!state.attested||count!==packet.comparison_count)){{message.textContent=!state.attested?'Complete and attest to calibration first.':'Complete all items, required caveats, and prerequisite names.';message.className='error';return}}const blob=new Blob([JSON.stringify(payload(status),null,2)+'\\n'],{{type:'application/json'}}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`v3_frontier_comparison_round2_${{packet.reviewer_id}}_${{status}}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);message.textContent=status==='complete'?'Completed round-2 review exported.':'Draft exported.';message.className='status'}}
document.getElementById('attest').onchange=event=>{{state.attested=event.target.checked;persist()}};document.getElementById('draft').onclick=()=>download('draft');document.getElementById('complete').onclick=()=>download('complete');document.getElementById('import').onchange=async event=>{{try{{const saved=JSON.parse(await event.target.files[0].text());if(saved.review_type!==packet.review_type||saved.review_round!==packet.review_round||saved.reviewer_id!==packet.reviewer_id||saved.packet_immutable_sha256!==packet.immutable_sha256)throw new Error('This file belongs to a different review packet.');state.answers=Object.fromEntries(packet.items.map(item=>[item.comparison_review_id,{{}}]));for(const response of saved.responses||[])if(state.answers[response.comparison_review_id])state.answers[response.comparison_review_id]={{...response}};state.attested=Boolean(saved.calibration_attestation?.completed);persist();render();document.getElementById('message').textContent='Saved round-2 review imported.'}}catch(error){{document.getElementById('message').textContent=error.message;document.getElementById('message').className='error'}}}};render();
</script></body></html>"""


def _calibration_html(guide_sha256: str) -> str:
    cards = []
    for example in CALIBRATION_EXAMPLES:
        cards.append(
            "<section><h2>{id}: {title}</h2><dl>"
            "<dt>Scenario</dt><dd>{scenario}</dd><dt>Targets</dt><dd>{targets}</dd>"
            "<dt>Learner state</dt><dd>{state}</dd></dl><p><strong>{question}</strong></p>"
            "<textarea placeholder=\"Write your independent answer before revealing the anchor.\"></textarea>"
            "<details><summary>Reveal calibration anchor</summary><p><strong>{anchor}</strong></p>"
            "<p>{rationale}</p></details></section>".format(
                **{key: html.escape(str(value)) for key, value in example.items()}
            )
        )
    return """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>V3 selector round-2 calibration</title><style>body{font:16px/1.5 system-ui;max-width:900px;margin:30px auto;padding:0 20px;color:#172033;background:#eef1f7}header,section{background:#fff;border:1px solid #d9deea;border-radius:10px;padding:18px;margin:15px 0}dt{font-weight:700;float:left;clear:left;width:125px}dd{margin-left:135px}textarea{width:100%;min-height:70px;padding:8px}details{margin-top:10px;background:#f5f7fb;padding:10px;border-radius:7px}code{word-break:break-all}</style></head><body><header><h1>V3 selector round-2 calibration</h1><p>Training only; excluded from confirmatory evidence. Each reviewer should answer all """ + str(len(CALIBRATION_EXAMPLES)) + """ cards independently before revealing the anchors. Discuss only these examples, then open the separate R1 or R2 evidence page.</p><p>Calibration guide SHA-256: <code>""" + html.escape(guide_sha256) + "</code></p></header>" + "".join(cards) + """<script>document.querySelectorAll('details').forEach(details=>details.addEventListener('toggle',()=>{if(details.open&&!details.previousElementSibling.value.trim()){details.open=false;details.previousElementSibling.focus();alert('Write an independent answer before revealing the anchor.')}}));</script></body></html>"""


def _review_html(packet: Mapping[str, Any]) -> str:
    """Render the independent app without a scored or discussed calibration step."""

    rendered = _legacy_review_html(packet)
    replacements = {
        "Complete and attest to calibration first.": (
            "Read and attest to the shared rubric first."
        ),
        "saved.calibration_attestation?.completed": (
            "saved.rubric_attestation?.completed"
        ),
        "required for any rating below 4 or any missing prerequisite": (
            "required for ratings 1-2 or any missing prerequisite"
        ),
    }
    for source, target in replacements.items():
        rendered = rendered.replace(source, target)
    return rendered


def prepare_v3_selector_round2(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    private_dir: Path = DEFAULT_PRIVATE_DIR,
    round1_manifest_path: Path = DEFAULT_ROUND1_MANIFEST,
    round1_private_key_path: Path = DEFAULT_ROUND1_PRIVATE_KEY,
    round1_completed_dir: Path = DEFAULT_ROUND1_COMPLETED_DIR,
    rubric_guide_path: Path = DEFAULT_RUBRIC_GUIDE,
    calibration_guide_path: Path | None = None,
    diagnostic_path: Path = DEFAULT_DIAGNOSTIC,
    selector_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create round-2 packets, replacing only a packet with no completed reviews."""

    if calibration_guide_path is not None:
        rubric_guide_path = calibration_guide_path
    output_dir = output_dir.resolve()
    private_dir = private_dir.resolve()
    if private_dir == output_dir or output_dir in private_dir.parents:
        raise ValueError("private round-2 key must remain outside the public directory")
    completed_dir = output_dir / "completed"
    if completed_dir.exists() and any(
        path.is_file() and path.name != "README.txt"
        for path in completed_dir.iterdir()
    ):
        raise FileExistsError(
            f"refusing to replace round-2 review after data collection: {output_dir}"
        )
    if output_dir.exists():
        shutil.rmtree(output_dir)
    if private_dir.exists():
        shutil.rmtree(private_dir)
    if selector_audit is None:
        selector_audit = build_v3_selector_audit()
    baseline, selected, selection_summary = _validate_baseline(
        round1_manifest_path=round1_manifest_path.resolve(),
        round1_private_key_path=round1_private_key_path.resolve(),
        round1_completed_dir=round1_completed_dir.resolve(),
        diagnostic_path=diagnostic_path.resolve(),
        selector_audit=selector_audit,
    )
    guide_sha256 = file_sha256(rubric_guide_path.resolve())
    diagnostic_sha256 = file_sha256(diagnostic_path.resolve())
    rubric = {
        "version": RUBRIC_VERSION,
        "guide_sha256": guide_sha256,
        "preparer_source_sha256": file_sha256(PREPARER_SOURCE),
        "round1_diagnostic_sha256": diagnostic_sha256,
        "attestation_required": True,
        "interaction_required": False,
    }
    selector_audit_hash = _sha256_json(selector_audit)
    inventory_hash = _sha256_json(_selected_inventory(selected))

    output_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    rubric_guide_copy = output_dir / "V3_SELECTOR_REVIEW_RUBRIC.md"
    shutil.copy2(rubric_guide_path, rubric_guide_copy)

    packet_records: dict[str, Any] = {}
    private_reviewers: dict[str, Any] = {}
    continuity: dict[str, Any] = {}
    for reviewer_id in REVIEWERS:
        packet, private_rows, balance = _round2_packet(
            selected, reviewer_id, rubric=rubric
        )
        json_path = output_dir / f"v3_frontier_comparison_round2_{reviewer_id}.json"
        html_path = output_dir / f"v3_frontier_comparison_round2_{reviewer_id}.html"
        json_path.write_text(
            json.dumps(packet, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        html_path.write_text(_review_html(packet), encoding="utf-8")
        baseline_mapping = baseline["key_rows"][reviewer_id]
        new_mapping = {row["comparison_review_id"]: row for row in private_rows}
        changed_assignments = sum(
            baseline_mapping[item_id]["a_selector"]
            != new_mapping[item_id]["a_selector"]
            for item_id in new_mapping
        )
        baseline_order = [
            item["comparison_review_id"] for item in baseline["packets"][reviewer_id]["items"]
        ]
        new_order = [item["comparison_review_id"] for item in packet["items"]]
        changed_positions = sum(
            left != right for left, right in zip(baseline_order, new_order)
        )
        if changed_assignments == 0 or changed_positions == 0:
            raise ValueError(f"round-2 randomization did not change for {reviewer_id}")
        continuity[reviewer_id] = {
            "changed_ab_assignments": changed_assignments,
            "changed_packet_positions": changed_positions,
        }
        packet_records[reviewer_id] = {
            "json_path": json_path.name,
            "json_sha256": file_sha256(json_path),
            "html_path": html_path.name,
            "html_sha256": file_sha256(html_path),
            "immutable_sha256": packet["immutable_sha256"],
            "comparison_count": EXPECTED_COMPARISONS,
            "assignment_balance": balance,
        }
        private_reviewers[reviewer_id] = {
            "packet_immutable_sha256": packet["immutable_sha256"],
            "items": private_rows,
        }

    baseline_manifest_hash = file_sha256(round1_manifest_path.resolve())
    private_key = {
        "schema_version": SCHEMA_VERSION,
        "review_type": REVIEW_TYPE,
        "review_round": REVIEW_ROUND,
        "evidence_role": EVIDENCE_ROLE,
        "seed": DEFAULT_SEED,
        "selector_audit_sha256": selector_audit_hash,
        "selector_inventory_sha256": inventory_hash,
        "selection_summary": selection_summary,
        "rubric": rubric,
        "round1_baseline_manifest_sha256": baseline_manifest_hash,
        "reviewers": private_reviewers,
    }
    private_key_path = private_dir / "v3_frontier_comparison_round2_private_key.json"
    private_key_path.write_text(
        json.dumps(private_key, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "review_type": REVIEW_TYPE,
        "review_round": REVIEW_ROUND,
        "evidence_role": EVIDENCE_ROLE,
        "hash_algorithm": "sha256",
        "seed": DEFAULT_SEED,
        "reviewers": list(REVIEWERS),
        "comparison_count": EXPECTED_COMPARISONS,
        "selector_audit_sha256": selector_audit_hash,
        "selector_inventory_sha256": inventory_hash,
        "selection_summary": selection_summary,
        "rubric": rubric,
        "protocol_revision": {
            "current_status": "active",
            "prior_packet_status": "superseded_before_data_collection",
            "superseded_role": "confirmatory_after_calibration",
            "reason": "replace interactive calibration with a shared written rubric",
        },
        "round1_baseline": {
            "manifest_sha256": baseline_manifest_hash,
            "private_key_sha256": file_sha256(round1_private_key_path.resolve()),
            "selector_inventory_sha256": baseline["manifest"][
                "selector_inventory_sha256"
            ],
        },
        "randomization_continuity": continuity,
        "rubric_guide": {
            "path": rubric_guide_copy.name,
            "sha256": file_sha256(rubric_guide_copy),
        },
        "packets": packet_records,
        "private_key_sha256": file_sha256(private_key_path),
        "private_key_distributed_to_reviewers": False,
    }
    manifest_path = output_dir / "v3_frontier_comparison_round2_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    completed_dir.mkdir()
    (completed_dir / "README.txt").write_text(
        "Place v3_frontier_comparison_round2_R1_complete.json and "
        "v3_frontier_comparison_round2_R2_complete.json here without editing.\n",
        encoding="ascii",
    )
    return {
        "manifest_path": manifest_path,
        "private_key_path": private_key_path,
        "rubric_guide_path": rubric_guide_copy,
        "packet_paths": {
            reviewer_id: {
                "json": output_dir
                / f"v3_frontier_comparison_round2_{reviewer_id}.json",
                "html": output_dir
                / f"v3_frontier_comparison_round2_{reviewer_id}.html",
            }
            for reviewer_id in REVIEWERS
        },
        "comparison_count": EXPECTED_COMPARISONS,
        "selector_inventory_sha256": inventory_hash,
        "randomization_continuity": continuity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare written-rubric v3 selector round-2 review packages."
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--private-dir", default=str(DEFAULT_PRIVATE_DIR))
    parser.add_argument("--round1-manifest", default=str(DEFAULT_ROUND1_MANIFEST))
    parser.add_argument(
        "--round1-private-key", default=str(DEFAULT_ROUND1_PRIVATE_KEY)
    )
    parser.add_argument(
        "--round1-completed-dir", default=str(DEFAULT_ROUND1_COMPLETED_DIR)
    )
    parser.add_argument("--rubric-guide", default=str(DEFAULT_RUBRIC_GUIDE))
    parser.add_argument("--diagnostic", default=str(DEFAULT_DIAGNOSTIC))
    args = parser.parse_args()
    result = prepare_v3_selector_round2(
        Path(args.output_dir),
        private_dir=Path(args.private_dir),
        round1_manifest_path=Path(args.round1_manifest),
        round1_private_key_path=Path(args.round1_private_key),
        round1_completed_dir=Path(args.round1_completed_dir),
        rubric_guide_path=Path(args.rubric_guide),
        diagnostic_path=Path(args.diagnostic),
    )
    print(f"Prepared {result['comparison_count']} frozen cells per reviewer.")
    print(f"Shared rubric: {result['rubric_guide_path']}")
    for reviewer_id, paths in result["packet_paths"].items():
        print(f"{reviewer_id} app: {paths['html']}")
    print(f"Private key (do not distribute): {result['private_key_path']}")
    print(f"Manifest: {result['manifest_path']}")


if __name__ == "__main__":
    main()
