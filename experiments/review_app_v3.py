"""Build a self-contained local HTML app for v3 dialogue review."""

from __future__ import annotations

import html
import json
from typing import Any


def render_v3_review_app(packet: dict[str, Any]) -> str:
    """Embed a blinded packet in a no-server review application."""

    rubric = packet.get("rubric")
    if (
        not isinstance(rubric, dict)
        or not isinstance(rubric.get("version"), str)
        or not isinstance(rubric.get("guide_file"), str)
        or not isinstance(rubric.get("guide_sha256"), str)
    ):
        raise ValueError("v3 review packet is missing frozen rubric metadata")

    # A generated dialogue is untrusted text. Escaping ``<`` prevents a
    # literal ``</script>`` in model output from terminating this script block.
    payload = json.dumps(
        packet, ensure_ascii=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    title = html.escape(f"FrontierRAG v3 review - {packet['reviewer_id']}")
    rubric_version = html.escape(rubric["version"])
    rubric_hash = html.escape(rubric["guide_sha256"])
    rubric_href = html.escape(rubric["guide_file"], quote=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>{title}</title>
<style>
:root{{--ink:#172033;--muted:#5f6b7a;--line:#d8dee9;--paper:#fff;--bg:#eef2f7;--accent:#2457d6;--ok:#177245;--bad:#b42318}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}
header{{position:sticky;top:0;z-index:2;background:#101828;color:white;padding:14px 20px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}}
header h1{{font-size:18px;margin:0}} .progress{{flex:1;min-width:220px}} progress{{width:100%;height:14px}}
main{{max-width:980px;margin:24px auto;padding:0 18px 80px}} .card{{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:22px;box-shadow:0 6px 20px #10182812}}
.meta{{color:var(--muted);font-size:14px}} pre{{white-space:pre-wrap;background:#f8fafc;border:1px solid var(--line);border-radius:10px;padding:16px;font:16px/1.65 ui-monospace,SFMono-Regular,Consolas,monospace}}
fieldset{{border:1px solid var(--line);border-radius:10px;margin:15px 0;padding:14px}} legend{{font-weight:650}} .scale{{display:flex;gap:8px;flex-wrap:wrap}} label.choice{{border:1px solid var(--line);border-radius:8px;padding:7px 10px;cursor:pointer}} label.choice:has(input:checked){{border-color:var(--accent);background:#eef4ff}}
.target{{border-left:4px solid #98a2b3;padding-left:14px;margin:20px 0}} .target h3{{margin-bottom:4px}} textarea{{width:100%;min-height:70px;border:1px solid var(--line);border-radius:8px;padding:9px}}
.controls{{position:fixed;bottom:0;left:0;right:0;background:white;border-top:1px solid var(--line);padding:12px;display:flex;justify-content:center;gap:10px;flex-wrap:wrap}}
button{{border:1px solid var(--line);background:white;border-radius:8px;padding:9px 14px;font-weight:650;cursor:pointer}} button.primary{{background:var(--accent);color:white;border-color:var(--accent)}} #status.ok{{color:var(--ok)}} #status.bad{{color:var(--bad)}} .help{{background:#fffaeb;border:1px solid #fedf89;border-radius:10px;padding:12px;margin-bottom:16px}}
</style>
</head>
<body>
<header><h1>{title}</h1><div class="progress"><div id="progressText"></div><progress id="progressBar" max="1" value="0"></progress></div><div id="saveState">Saved locally</div></header>
<main>
<div class="help"><strong>Independent blinded review.</strong> Read the shared <a href="{rubric_href}" target="_blank">dialogue-review rubric</a>, rate only the material shown, and do not discuss study items with the other reviewer before both files are complete. No practice test or calibration meeting is required.<br><label><input id="rubricAttestation" type="checkbox"> I have read rubric <code>{rubric_version}</code> (SHA-256 <code>{rubric_hash}</code>).</label><br>Your progress is stored only in this browser. Use Download completed JSON when every required field is filled.</div>
<section class="card" id="app"></section>
<p id="status" role="status"></p>
</main>
<div class="controls"><button id="prev">Previous</button><button id="next">Next</button><button id="validate">Validate all</button><button id="import">Import saved JSON</button><button class="primary" id="download">Download completed JSON</button><input id="file" type="file" accept="application/json" hidden></div>
<script>
const PACKET={payload};
const storageKey=`frontierrag-v3-${{PACKET.experiment_id}}-${{PACKET.reviewer_id}}-${{PACKET.packet_sha256}}`;
const blank=()=>({{schema_version:3,experiment_id:PACKET.experiment_id,reviewer_id:PACKET.reviewer_id,packet_sha256:PACKET.packet_sha256,rubric_attestation:{{completed:false,version:PACKET.rubric.version,guide_sha256:PACKET.rubric.guide_sha256}},output_ratings:{{}},target_ratings:{{}}}});
let state=blank(),current=0;
try{{const saved=localStorage.getItem(storageKey);if(saved)state=JSON.parse(saved)}}catch(e){{state=blank()}}
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
function save(){{localStorage.setItem(storageKey,JSON.stringify(state));document.querySelector('#saveState').textContent='Saved locally'}}
function radio(scope,id,field,value,label){{const checked=String(state[scope][id]?.[field]??'')===String(value)?'checked':'';return `<label class="choice"><input type="radio" name="${{scope}}-${{id}}-${{field}}" value="${{value}}" ${{checked}}> ${{esc(label)}}</label>`}}
function render(){{const item=PACKET.items[current],rating=state.output_ratings[item.annotation_id]||{{}};let out=`<div class="meta">Dialogue ${{current+1}} of ${{PACKET.items.length}} | Scenario: ${{esc(item.scenario)}} | CEFR ceiling: ${{esc(item.evaluation_cefr)}}</div><pre>${{esc(item.dialogue)}}</pre>`;
for(const [field,label] of [['naturalness_rating_1to5','Naturalness'],['coherence_rating_1to5','Coherence'],['scenario_fit_rating_1to5','Scenario fit'],['level_appropriateness_rating_1to5','Level appropriateness']]){{out+=`<fieldset><legend>${{label}} (1-5)</legend><div class="scale">${{[1,2,3,4,5].map(v=>radio('output_ratings',item.annotation_id,field,v,v)).join('')}}</div></fieldset>`}}
out+=`<label>Dialogue notes (optional)<textarea data-scope="output_ratings" data-id="${{item.annotation_id}}" data-field="reviewer_notes">${{esc(rating.reviewer_notes||'')}}</textarea></label><hr><h2>Target decisions</h2>`;
for(const target of item.targets){{const r=state.target_ratings[target.target_annotation_id]||{{}};out+=`<div class="target"><h3>${{esc(target.target_label)}} <small>(${{esc(target.target_kind)}})</small></h3><div>${{esc(target.target_gloss||'')}}</div>`;for(const [field,label] of [['realized','Realized in the dialogue?'],['correct','Used correctly?'],['natural','Used naturally?']]){{out+=`<fieldset><legend>${{label}}</legend><div class="scale">${{radio('target_ratings',target.target_annotation_id,field,1,'Yes')}}${{radio('target_ratings',target.target_annotation_id,field,0,'No')}}</div></fieldset>`}}out+=`<label>Target notes (optional)<textarea data-scope="target_ratings" data-id="${{target.target_annotation_id}}" data-field="reviewer_notes">${{esc(r.reviewer_notes||'')}}</textarea></label></div>`}}
document.querySelector('#app').innerHTML=out;bind();document.querySelector('#prev').disabled=current===0;document.querySelector('#next').disabled=current===PACKET.items.length-1;updateProgress()}}
function bind(){{document.querySelectorAll('input[type=radio]').forEach(el=>el.addEventListener('change',()=>{{const [scope,id,...rest]=el.name.split('-');const field=rest.join('-');state[scope][id]??={{}};state[scope][id][field]=Number(el.value);save();updateProgress()}}));document.querySelectorAll('textarea').forEach(el=>el.addEventListener('input',()=>{{state[el.dataset.scope][el.dataset.id]??={{}};state[el.dataset.scope][el.dataset.id][el.dataset.field]=el.value;save()}}))}}
function missing(){{const rows=[];if(state.rubric_attestation?.completed!==true||state.rubric_attestation?.version!==PACKET.rubric.version||state.rubric_attestation?.guide_sha256!==PACKET.rubric.guide_sha256)rows.push('rubric_attestation');for(const item of PACKET.items){{const o=state.output_ratings[item.annotation_id]||{{}};for(const f of ['naturalness_rating_1to5','coherence_rating_1to5','scenario_fit_rating_1to5','level_appropriateness_rating_1to5'])if(![1,2,3,4,5].includes(o[f]))rows.push(`${{item.annotation_id}}/${{f}}`);for(const t of item.targets){{const r=state.target_ratings[t.target_annotation_id]||{{}};for(const f of ['realized','correct','natural'])if(![0,1].includes(r[f]))rows.push(`${{t.target_annotation_id}}/${{f}}`)}}}}return rows}}
function updateProgress(){{let total=1,done=state.rubric_attestation?.completed===true?1:0;for(const item of PACKET.items){{total+=4+item.targets.length*3;const o=state.output_ratings[item.annotation_id]||{{}};done+=['naturalness_rating_1to5','coherence_rating_1to5','scenario_fit_rating_1to5','level_appropriateness_rating_1to5'].filter(f=>[1,2,3,4,5].includes(o[f])).length;for(const t of item.targets){{const r=state.target_ratings[t.target_annotation_id]||{{}};done+=['realized','correct','natural'].filter(f=>[0,1].includes(r[f])).length}}}}document.querySelector('#progressBar').max=total;document.querySelector('#progressBar').value=done;document.querySelector('#progressText').textContent=`${{done}} / ${{total}} required decisions`}}
document.querySelector('#prev').onclick=()=>{{if(current>0){{current--;render();scrollTo(0,0)}}}};document.querySelector('#next').onclick=()=>{{if(current<PACKET.items.length-1){{current++;render();scrollTo(0,0)}}}};
document.querySelector('#validate').onclick=()=>{{const m=missing(),el=document.querySelector('#status');el.className=m.length?'bad':'ok';el.textContent=m.length?`${{m.length}} decisions are missing. First: ${{m.slice(0,5).join(', ')}}`:'All required decisions are complete.'}};
document.querySelector('#download').onclick=()=>{{const m=missing(),el=document.querySelector('#status');if(m.length){{el.className='bad';el.textContent=`Cannot complete: ${{m.length}} decisions are missing.`;return}}const outputs=PACKET.items.map(item=>({{annotation_id:item.annotation_id,...state.output_ratings[item.annotation_id]}}));const targets=PACKET.items.flatMap(item=>item.targets.map(t=>({{target_annotation_id:t.target_annotation_id,...state.target_ratings[t.target_annotation_id]}})));const result={{schema_version:3,experiment_id:PACKET.experiment_id,reviewer_id:PACKET.reviewer_id,packet_sha256:PACKET.packet_sha256,rubric_attestation:state.rubric_attestation,completed:true,completed_at:new Date().toISOString(),output_ratings:outputs,target_ratings:targets}};const blob=new Blob([JSON.stringify(result,null,2)+'\n'],{{type:'application/json'}}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`v3_review_${{PACKET.reviewer_id}}_completed.json`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}};
document.querySelector('#import').onclick=()=>document.querySelector('#file').click();document.querySelector('#file').onchange=async e=>{{try{{const value=JSON.parse(await e.target.files[0].text());if(value.experiment_id!==PACKET.experiment_id||value.reviewer_id!==PACKET.reviewer_id||value.packet_sha256!==PACKET.packet_sha256)throw Error('This file belongs to a different packet.');if(value.rubric_attestation?.version!==PACKET.rubric.version||value.rubric_attestation?.guide_sha256!==PACKET.rubric.guide_sha256)throw Error('This file uses a different rubric.');state=blank();state.rubric_attestation=value.rubric_attestation;for(const row of value.output_ratings||[])state.output_ratings[row.annotation_id]=row;for(const row of value.target_ratings||[])state.target_ratings[row.target_annotation_id]=row;save();document.querySelector('#rubricAttestation').checked=state.rubric_attestation.completed===true;render();document.querySelector('#status').textContent='Imported saved review.'}}catch(err){{document.querySelector('#status').className='bad';document.querySelector('#status').textContent=err.message}}}};
const rubricAttestation=document.querySelector('#rubricAttestation');rubricAttestation.checked=state.rubric_attestation?.completed===true;rubricAttestation.onchange=()=>{{state.rubric_attestation={{completed:rubricAttestation.checked,version:PACKET.rubric.version,guide_sha256:PACKET.rubric.guide_sha256}};save();updateProgress()}};
render();
</script>
</body></html>
"""
