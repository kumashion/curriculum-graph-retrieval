"""Export deterministic blinded A/B review packages for the v3 selectors.

The machine-readable JSON packets are the immutable source of truth.  Each
reviewer also receives a self-contained local HTML app so that no reviewer has
to edit CSV by hand.  Selector identity and experimental profile metadata are
kept in a separate private key and never embedded in reviewer-facing files.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
REVIEW_TYPE = "v3_frontier_selector_comparison"
DEFAULT_SEED = 20260710
REVIEWERS = ("R1", "R2")
EXPECTED_AUDIT_ROWS = 80
EXPECTED_COMPARISONS = 40
EXPECTED_PAIR_COUNT = 4
EXPECTED_SCENARIO_COUNT = 10
TARGETS_PER_SELECTOR = 3

TARGET_FIELDS = ("id", "label", "kind", "cefr", "pos", "gloss", "examples")


def _ascii_apostrophes(value: Any) -> Any:
    """Normalize typographic apostrophes in all reviewer-facing strings."""

    if isinstance(value, str):
        return (
            value.replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u02bc", "'")
        )
    if isinstance(value, list):
        return [_ascii_apostrophes(item) for item in value]
    if isinstance(value, tuple):
        return [_ascii_apostrophes(item) for item in value]
    if isinstance(value, Mapping):
        return {
            str(key): _ascii_apostrophes(item) for key, item in value.items()
        }
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_order(seed: int, namespace: str, values: Iterable[str]) -> list[str]:
    def key(value: str) -> tuple[str, str]:
        payload = f"{seed}|{namespace}|{value}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest(), value

    return sorted(values, key=key)


def _required_text(row: Mapping[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"v3 selector audit row has no valid {field}")
    return value.strip()


def _normalized_target(target: Any, *, selector: str) -> dict[str, Any]:
    if not isinstance(target, Mapping):
        raise ValueError(f"{selector} target must be a mapping")
    target_id = target.get("id")
    kind = target.get("kind")
    if not isinstance(target_id, str) or not target_id:
        raise ValueError(f"{selector} target is missing id")
    if kind not in {"lexical", "grammatical"}:
        raise ValueError(
            f"{selector} target {target_id!r} has invalid kind {kind!r}"
        )
    result = {field: target.get(field, "") for field in TARGET_FIELDS}
    result["id"] = target_id
    result["kind"] = kind
    if not result["label"]:
        result["label"] = target_id
    if not isinstance(result["examples"], list):
        raise ValueError(f"{selector} target {target_id!r} examples must be a list")
    return _ascii_apostrophes(result)


def _normalized_targets(row: Mapping[str, Any], selector: str) -> list[dict[str, Any]]:
    raw = row.get(f"{selector}_targets")
    if not isinstance(raw, list):
        raise ValueError(f"audit row {selector}_targets must be a list")
    targets = [_normalized_target(target, selector=selector) for target in raw]
    if len(targets) != TARGETS_PER_SELECTOR:
        raise ValueError(
            f"{selector} frontier must contain exactly {TARGETS_PER_SELECTOR} "
            f"targets, found {len(targets)}"
        )
    ids = [target["id"] for target in targets]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{selector} frontier contains duplicate target ids")
    kinds = [target["kind"] for target in targets]
    if kinds.count("lexical") != 2 or kinds.count("grammatical") != 1:
        raise ValueError(
            f"{selector} frontier must contain two lexical and one grammatical target"
        )
    return targets


def _review_context(row: Mapping[str, Any]) -> dict[str, Any]:
    raw = row.get("review_context")
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(
            "v3 selector audit rows must provide a non-empty review_context "
            "without selector identity or experimental role labels"
        )
    forbidden = {
        "profile",
        "profile_id",
        "profile_label",
        "pair_id",
        "pair_role",
        "stratum",
        "selector",
        "graph",
        "flat",
    }
    exposed = {str(key).lower() for key in raw}
    leaked = sorted(exposed & forbidden)
    if leaked:
        raise ValueError(f"review_context leaks blinded metadata: {leaked}")
    return dict(_ascii_apostrophes(raw))


def _validate_audit_rows(selector_audit: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_rows = selector_audit.get("rows")
    if not isinstance(raw_rows, list):
        raise ValueError("selector audit must contain a rows list")
    if len(raw_rows) != EXPECTED_AUDIT_ROWS:
        raise ValueError(
            f"selector audit must contain {EXPECTED_AUDIT_ROWS} rows, "
            f"found {len(raw_rows)}"
        )

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw in raw_rows:
        if not isinstance(raw, Mapping):
            raise ValueError("selector audit rows must be mappings")
        profile = _required_text(raw, "profile")
        scenario = _required_text(raw, "scenario")
        coordinate = (profile, scenario)
        if coordinate in seen:
            raise ValueError(f"duplicate selector audit coordinate: {coordinate}")
        seen.add(coordinate)
        stratum = _required_text(raw, "stratum")
        if stratum not in {"ordinary", "prerequisite_gap"}:
            raise ValueError(f"unexpected v3 stratum: {stratum!r}")
        graph_targets = _normalized_targets(raw, "graph")
        flat_targets = _normalized_targets(raw, "flat")
        rows.append(
            {
                "profile": profile,
                "profile_label": _required_text(raw, "profile_label"),
                "pair_id": _required_text(raw, "pair_id"),
                "pair_role": _required_text(raw, "pair_role"),
                "target_cefr": _required_text(raw, "target_cefr"),
                "stratum": stratum,
                "scenario": scenario,
                "review_context": _review_context(raw),
                "graph_targets": graph_targets,
                "flat_targets": flat_targets,
            }
        )

    profiles = sorted({row["profile"] for row in rows})
    pair_ids = sorted({row["pair_id"] for row in rows})
    scenarios = sorted({row["scenario"] for row in rows})
    if len(profiles) != EXPECTED_PAIR_COUNT * 2:
        raise ValueError(f"selector audit must contain 8 profiles, found {len(profiles)}")
    if len(pair_ids) != EXPECTED_PAIR_COUNT:
        raise ValueError(
            f"selector audit must contain {EXPECTED_PAIR_COUNT} pairs, "
            f"found {len(pair_ids)}"
        )
    if len(scenarios) != EXPECTED_SCENARIO_COUNT:
        raise ValueError(
            f"selector audit must contain {EXPECTED_SCENARIO_COUNT} scenarios, "
            f"found {len(scenarios)}"
        )

    for pair_id in pair_ids:
        pair_rows = [row for row in rows if row["pair_id"] == pair_id]
        pair_profiles = sorted({row["profile"] for row in pair_rows})
        pair_roles = sorted({row["pair_role"] for row in pair_rows})
        pair_strata = {row["stratum"] for row in pair_rows}
        if len(pair_profiles) != 2 or len(pair_roles) != 2:
            raise ValueError(f"pair {pair_id} must contain two profiles and two roles")
        if len(pair_rows) != EXPECTED_SCENARIO_COUNT * 2:
            raise ValueError(f"pair {pair_id} does not cover both profiles in all scenarios")
        if len(pair_strata) != 1:
            raise ValueError(f"pair {pair_id} mixes ordinary and stress strata")
        role_by_profile = {
            profile: {row["pair_role"] for row in pair_rows if row["profile"] == profile}
            for profile in pair_profiles
        }
        if any(len(roles) != 1 for roles in role_by_profile.values()):
            raise ValueError(f"pair {pair_id} changes pair_role across scenarios")
        if set.union(*role_by_profile.values()) != set(pair_roles):
            raise ValueError(f"pair {pair_id} does not map roles one-to-one to profiles")
        for profile in pair_profiles:
            covered = {row["scenario"] for row in pair_rows if row["profile"] == profile}
            if covered != set(scenarios):
                raise ValueError(f"profile {profile} does not cover all scenarios")
    return rows


def select_balanced_comparisons(
    selector_audit: Mapping[str, Any], *, seed: int = DEFAULT_SEED
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select one profile from every pair-scenario with exact 5:5 role balance."""

    rows = _validate_audit_rows(selector_audit)
    pair_ids = sorted({row["pair_id"] for row in rows})
    selected: list[dict[str, Any]] = []
    selection_balance: dict[str, dict[str, int]] = {}
    for pair_id in pair_ids:
        pair_rows = [row for row in rows if row["pair_id"] == pair_id]
        scenarios = sorted({row["scenario"] for row in pair_rows})
        profiles = sorted({row["profile"] for row in pair_rows})
        ordered_scenarios = _stable_order(seed, f"profile-selection|{pair_id}", scenarios)
        chosen_profile = {
            scenario: profiles[0] if index < len(scenarios) // 2 else profiles[1]
            for index, scenario in enumerate(ordered_scenarios)
        }
        counts: dict[str, int] = defaultdict(int)
        for scenario in scenarios:
            row = next(
                item
                for item in pair_rows
                if item["scenario"] == scenario
                and item["profile"] == chosen_profile[scenario]
            )
            counts[row["pair_role"]] += 1
            selected.append(dict(row))
        if sorted(counts.values()) != [5, 5]:
            raise ValueError(f"pair {pair_id} profile selection is not balanced 5:5")
        selection_balance[pair_id] = dict(sorted(counts.items()))

    selected.sort(key=lambda row: (row["pair_id"], row["scenario"]))
    if len(selected) != EXPECTED_COMPARISONS:
        raise ValueError(
            f"expected {EXPECTED_COMPARISONS} comparisons, found {len(selected)}"
        )
    for index, row in enumerate(selected, start=1):
        row["comparison_review_id"] = f"V3F{index:03d}"
    return selected, {
        "comparison_count": len(selected),
        "pair_role_counts": selection_balance,
        "globally_balanced": all(sorted(counts.values()) == [5, 5] for counts in selection_balance.values()),
    }


def _packet_payload(
    selected: list[dict[str, Any]], reviewer_id: str, *, seed: int
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        by_pair[row["pair_id"]].append(row)

    graph_as_a: set[str] = set()
    assignment_balance: dict[str, dict[str, int]] = {}
    for pair_id, pair_rows in sorted(by_pair.items()):
        ids = [row["comparison_review_id"] for row in pair_rows]
        ordered = _stable_order(seed, f"ab-assignment|{reviewer_id}|{pair_id}", ids)
        graph_as_a.update(ordered[: len(ordered) // 2])
        assignment_balance[pair_id] = {"graph_as_a": 5, "graph_as_b": 5}

    private_rows: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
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
        seed,
        f"packet-order|{reviewer_id}",
        [item["comparison_review_id"] for item in items],
    )
    position = {item_id: index for index, item_id in enumerate(order)}
    items.sort(key=lambda item: position[item["comparison_review_id"]])
    packet = {
        "schema_version": SCHEMA_VERSION,
        "review_type": REVIEW_TYPE,
        "reviewer_id": reviewer_id,
        "comparison_count": len(items),
        "instructions": {
            "purpose": "Compare two anonymous curriculum frontiers for the same learner state and scenario.",
            "appropriateness": "Rate how suitable the three targets are for this learner now (1 = unsuitable, 5 = highly suitable).",
            "scenario_fit": "Rate how naturally the three targets support the stated scenario (1 = poor, 5 = excellent).",
            "missing_prerequisite": "Choose Yes only when an obvious prerequisite needed before these targets is absent from the learner state.",
            "preference": "Choose A, B, or Tie based on the better curriculum frontier overall.",
            "independence": "Complete the review independently. Do not try to identify the selector behind A or B.",
        },
        "items": items,
    }
    packet["immutable_sha256"] = _sha256_json(packet)
    return packet, private_rows, {
        "graph_as_a": len(graph_as_a),
        "graph_as_b": len(items) - len(graph_as_a),
        "per_pair_balanced": int(
            all(value == {"graph_as_a": 5, "graph_as_b": 5} for value in assignment_balance.values())
        ),
    }


def verify_packet_payload(packet: Mapping[str, Any], reviewer_id: str) -> str:
    if packet.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported v3 frontier packet schema")
    if packet.get("review_type") != REVIEW_TYPE:
        raise ValueError("unexpected v3 frontier packet type")
    if packet.get("reviewer_id") != reviewer_id:
        raise ValueError(f"packet reviewer_id must be {reviewer_id}")
    if packet.get("comparison_count") != EXPECTED_COMPARISONS:
        raise ValueError("v3 frontier packet must contain 40 comparisons")
    items = packet.get("items")
    if not isinstance(items, list) or len(items) != EXPECTED_COMPARISONS:
        raise ValueError("v3 frontier packet items are incomplete")
    ids = [item.get("comparison_review_id") for item in items if isinstance(item, Mapping)]
    if len(ids) != EXPECTED_COMPARISONS or len(set(ids)) != EXPECTED_COMPARISONS:
        raise ValueError("v3 frontier packet comparison ids are invalid")
    stored_hash = packet.get("immutable_sha256")
    without_hash = dict(packet)
    without_hash.pop("immutable_sha256", None)
    observed_hash = _sha256_json(without_hash)
    if stored_hash != observed_hash:
        raise ValueError("v3 frontier packet immutable hash mismatch")
    return observed_hash


def _review_html(packet: Mapping[str, Any]) -> str:
    reviewer_id = str(packet["reviewer_id"])
    packet_json = json.dumps(packet, ensure_ascii=False).replace("<", "\\u003c")
    title = html.escape(f"V3 Frontier Review - {reviewer_id}")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <link rel="icon" href="data:,">
  <title>{title}</title>
  <style>
    :root {{ color-scheme: light; --ink:#172033; --muted:#5d6678; --line:#d9deea; --blue:#3159d4; --soft:#f5f7fb; --ok:#16734b; }}
    * {{ box-sizing:border-box; }} body {{ margin:0; font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink); background:#eef1f7; }}
    header {{ position:sticky; top:0; z-index:5; background:#fff; border-bottom:1px solid var(--line); padding:14px max(20px,calc((100% - 1180px)/2)); box-shadow:0 2px 8px #17203312; }}
    header h1 {{ font-size:20px; margin:0 0 8px; }} .toolbar {{ display:flex; gap:10px; flex-wrap:wrap; align-items:center; }}
    button,.file-label {{ border:1px solid var(--line); background:#fff; border-radius:8px; padding:8px 12px; cursor:pointer; font-weight:600; }}
    button.primary {{ background:var(--blue); color:#fff; border-color:var(--blue); }} .file-label input {{ display:none; }}
    .progress {{ margin-left:auto; min-width:170px; }} progress {{ width:100%; accent-color:var(--ok); }}
    main {{ max-width:1180px; margin:24px auto; padding:0 20px 60px; }} .instructions,.item {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:20px; margin-bottom:18px; }}
    .instructions h2,.item h2 {{ margin:0 0 12px; font-size:18px; }} .instructions li {{ margin:6px 0; }}
    .meta {{ display:grid; grid-template-columns:1fr 2fr; gap:10px 20px; background:var(--soft); border-radius:8px; padding:12px; margin-bottom:14px; }}
    .meta dt {{ font-weight:700; }} .meta dd {{ margin:0; white-space:pre-wrap; }} .options {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
    .state-groups {{ display:grid; gap:8px; }} .state-group strong {{ display:block; margin-bottom:3px; }}
    .state-items {{ display:flex; gap:6px; flex-wrap:wrap; }} .state-item {{ background:#fff; border:1px solid var(--line); border-radius:999px; padding:3px 8px; }}
    .state-empty {{ color:var(--muted); font-style:italic; }}
    .option {{ border:1px solid var(--line); border-radius:10px; overflow:hidden; }} .option h3 {{ margin:0; padding:10px 14px; background:#edf1ff; }}
    .targets {{ padding:12px 14px; }} .target {{ border-bottom:1px solid var(--line); padding:8px 0; }} .target:last-child {{ border-bottom:0; }}
    .target strong {{ display:block; }} .target small {{ color:var(--muted); }} .ratings {{ background:var(--soft); padding:12px 14px; }}
    fieldset {{ border:0; padding:0; margin:0 0 12px; }} legend {{ font-weight:700; margin-bottom:5px; }} label.choice {{ display:inline-flex; align-items:center; gap:4px; margin-right:10px; }}
    .overall {{ border-top:1px solid var(--line); margin-top:16px; padding-top:14px; }} textarea {{ width:100%; min-height:70px; resize:vertical; border:1px solid var(--line); border-radius:7px; padding:8px; }}
    .status {{ color:var(--muted); }} .complete {{ border-color:#8ecdb1; box-shadow:0 0 0 2px #dff5e9; }} .error {{ color:#a72222; font-weight:700; }}
    @media (max-width:780px) {{ .options {{ grid-template-columns:1fr; }} .meta {{ grid-template-columns:1fr; }} .progress {{ width:100%; margin-left:0; }} }}
  </style>
</head>
<body>
<header><h1>{title}</h1><div class="toolbar">
  <button id="saveDraft">Export draft JSON</button>
  <button id="saveComplete" class="primary">Validate and export completed JSON</button>
  <label class="file-label">Import saved JSON<input id="importFile" type="file" accept="application/json,.json"></label>
  <span id="message" class="status">Progress is saved in this browser.</span>
  <div class="progress"><span id="progressText">0 / 40 complete</span><progress id="progressBar" max="40" value="0"></progress></div>
</div></header>
<main><section class="instructions"><h2>Instructions</h2><ul id="instructions"></ul></section><div id="items"></div></main>
<script>
const packet = {packet_json};
const storageKey = `ragekg:${{packet.review_type}}:${{packet.reviewer_id}}:${{packet.immutable_sha256}}`;
const answers = Object.fromEntries(packet.items.map(item => [item.comparison_review_id, {{}}]));
const required = ['a_appropriateness_rating_1to5','b_appropriateness_rating_1to5','a_scenario_fit_rating_1to5','b_scenario_fit_rating_1to5','a_missing_prerequisite','b_missing_prerequisite','preference'];
const escapeText = value => value == null ? '' : String(value);
function targetNode(target) {{
  const div=document.createElement('div'); div.className='target';
  const strong=document.createElement('strong'); strong.textContent=escapeText(target.label || target.id); div.appendChild(strong);
  const small=document.createElement('small'); small.textContent=[target.kind,target.cefr,target.pos,target.gloss].filter(Boolean).join(' | '); div.appendChild(small);
  if (Array.isArray(target.examples) && target.examples.length) {{ const ex=document.createElement('div'); ex.textContent='Example: '+target.examples.join(' / '); div.appendChild(ex); }}
  return div;
}}
function learnerStateNode(state) {{
  const wrap=document.createElement('div'); wrap.className='state-groups';
  const groups=[['Declared weaknesses',state.declared_weaknesses||[]],['Mastered prerequisites',state.mastered_prerequisites||[]],['Unmastered prerequisites',state.unmastered_prerequisites||[]]];
  for(const [title,items] of groups) {{
    const group=document.createElement('div'); group.className='state-group';
    const heading=document.createElement('strong'); heading.textContent=title; group.appendChild(heading);
    const values=document.createElement('div'); values.className='state-items';
    if(!items.length) {{ const empty=document.createElement('span'); empty.className='state-empty'; empty.textContent='None'; values.appendChild(empty); }}
    for(const item of items) {{ const chip=document.createElement('span'); chip.className='state-item'; const level=item.cefr?` | ${{item.cefr}}`:''; chip.textContent=`${{item.label||item.id}}${{level}} | mastery ${{item.belief}}`; values.appendChild(chip); }}
    group.appendChild(values); wrap.appendChild(group);
  }}
  return wrap;
}}
function choices(itemId, field, values) {{
  const box=document.createElement('div');
  for (const [value,label] of values) {{ const lab=document.createElement('label'); lab.className='choice'; const input=document.createElement('input'); input.type='radio'; input.name=`${{itemId}}:${{field}}`; input.value=value; input.checked=String(answers[itemId][field]??'')===String(value); input.addEventListener('change',()=>{{answers[itemId][field]=isNaN(Number(value))?value:Number(value); persist();}}); lab.append(input,document.createTextNode(label)); box.appendChild(lab); }}
  return box;
}}
function rating(itemId, field, label) {{ const fs=document.createElement('fieldset'); const legend=document.createElement('legend'); legend.textContent=label; fs.appendChild(legend); fs.appendChild(choices(itemId,field,[[1,'1'],[2,'2'],[3,'3'],[4,'4'],[5,'5']])); return fs; }}
function binary(itemId, field) {{ const fs=document.createElement('fieldset'); const legend=document.createElement('legend'); legend.textContent='Obvious missing prerequisite?'; fs.appendChild(legend); fs.appendChild(choices(itemId,field,[[0,'No'],[1,'Yes']])); return fs; }}
function render() {{
  const list=document.getElementById('instructions'); list.replaceChildren(); Object.values(packet.instructions).forEach(text=>{{const li=document.createElement('li');li.textContent=text;list.appendChild(li);}});
  const root=document.getElementById('items'); root.replaceChildren();
  packet.items.forEach((item,index)=>{{ const section=document.createElement('section'); section.className='item'; section.dataset.id=item.comparison_review_id;
    const h=document.createElement('h2'); h.textContent=`${{index+1}}. ${{item.comparison_review_id}}`; section.appendChild(h);
    const dl=document.createElement('dl'); dl.className='meta'; for(const [k,v] of [['Scenario',item.scenario],['Target CEFR',item.target_cefr]]){{const dt=document.createElement('dt');dt.textContent=k;const dd=document.createElement('dd');dd.textContent=v;dl.append(dt,dd);}} const stateTerm=document.createElement('dt');stateTerm.textContent='Learner state';const stateValue=document.createElement('dd');stateValue.appendChild(learnerStateNode(item.learner_state));dl.append(stateTerm,stateValue);section.appendChild(dl);
    const opts=document.createElement('div'); opts.className='options'; for(const [letter,targets] of [['A',item.option_a_targets],['B',item.option_b_targets]]){{const panel=document.createElement('div');panel.className='option';const oh=document.createElement('h3');oh.textContent=`Option ${{letter}}`;panel.appendChild(oh);const ts=document.createElement('div');ts.className='targets';targets.forEach(t=>ts.appendChild(targetNode(t)));panel.appendChild(ts);const rs=document.createElement('div');rs.className='ratings';const p=letter.toLowerCase();rs.append(rating(item.comparison_review_id,`${{p}}_appropriateness_rating_1to5`,'Appropriateness (1-5)'),rating(item.comparison_review_id,`${{p}}_scenario_fit_rating_1to5`,'Scenario fit (1-5)'),binary(item.comparison_review_id,`${{p}}_missing_prerequisite`));panel.appendChild(rs);opts.appendChild(panel);}} section.appendChild(opts);
    const overall=document.createElement('div');overall.className='overall';const fs=document.createElement('fieldset');const lg=document.createElement('legend');lg.textContent='Overall preference';fs.append(lg,choices(item.comparison_review_id,'preference',[['A','A'],['B','B'],['tie','Tie']]));overall.appendChild(fs);const notes=document.createElement('textarea');notes.placeholder='Optional notes';notes.value=answers[item.comparison_review_id].reviewer_notes||'';notes.addEventListener('input',()=>{{answers[item.comparison_review_id].reviewer_notes=notes.value;persist();}});overall.appendChild(notes);section.appendChild(overall);root.appendChild(section);
  }}); updateProgress();
}}
function isComplete(value) {{ return required.every(field => value[field] !== undefined && value[field] !== ''); }}
function updateProgress() {{ let count=0; document.querySelectorAll('.item').forEach(el=>{{const done=isComplete(answers[el.dataset.id]);el.classList.toggle('complete',done);if(done)count++;}});document.getElementById('progressText').textContent=`${{count}} / ${{packet.comparison_count}} complete`;document.getElementById('progressBar').value=count;return count; }}
function persist() {{ localStorage.setItem(storageKey,JSON.stringify(answers)); updateProgress(); }}
function payload(status) {{ return {{schema_version:1,review_type:packet.review_type,reviewer_id:packet.reviewer_id,packet_immutable_sha256:packet.immutable_sha256,status,responses:packet.items.map(item=>({{comparison_review_id:item.comparison_review_id,...answers[item.comparison_review_id]}}))}}; }}
function download(status) {{ const count=updateProgress(); const message=document.getElementById('message'); if(status==='complete'&&count!==packet.comparison_count){{message.textContent=`Complete all ${{packet.comparison_count}} items before final export.`;message.className='error';return;}} const blob=new Blob([JSON.stringify(payload(status),null,2)+'\\n'],{{type:'application/json'}});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`v3_frontier_comparison_${{packet.reviewer_id}}_${{status}}.json`;a.click();URL.revokeObjectURL(a.href);message.textContent=status==='complete'?'Completed review exported.':'Draft exported.';message.className='status'; }}
document.getElementById('saveDraft').addEventListener('click',()=>download('draft')); document.getElementById('saveComplete').addEventListener('click',()=>download('complete'));
document.getElementById('importFile').addEventListener('change',async event=>{{try{{const saved=JSON.parse(await event.target.files[0].text());if(saved.review_type!==packet.review_type||saved.reviewer_id!==packet.reviewer_id||saved.packet_immutable_sha256!==packet.immutable_sha256)throw new Error('This file belongs to a different review packet.');for(const response of saved.responses||[])if(answers[response.comparison_review_id])answers[response.comparison_review_id]={{...response}};persist();render();document.getElementById('message').textContent='Saved review imported.';}}catch(error){{document.getElementById('message').textContent=error.message;document.getElementById('message').className='error';}}}});
try{{const saved=JSON.parse(localStorage.getItem(storageKey)||'null');if(saved)Object.assign(answers,saved);}}catch(_error){{}} render();
</script>
</body></html>
"""


def export_v3_frontier_comparison(
    output_dir: Path,
    *,
    selector_audit: Mapping[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    reviewers: tuple[str, str] = REVIEWERS,
    private_dir: Path | None = None,
) -> dict[str, Any]:
    """Write two HTML/JSON packets, a public manifest, and a private key."""

    if seed != DEFAULT_SEED:
        raise ValueError(f"v3 selector review seed must be {DEFAULT_SEED}")
    if len(reviewers) != 2 or len(set(reviewers)) != 2 or not all(reviewers):
        raise ValueError("exactly two distinct non-empty reviewer ids are required")
    if selector_audit is None:
        from experiments.audit_v3_selectors import build_v3_selector_audit

        selector_audit = build_v3_selector_audit()
    selected, selection_summary = select_balanced_comparisons(
        selector_audit, seed=seed
    )
    selector_audit_hash = _sha256_json(selector_audit)
    inventory_for_hash = [
        {
            key: row[key]
            for key in (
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
        for row in selected
    ]
    inventory_hash = _sha256_json(inventory_for_hash)

    output_dir = output_dir.resolve()
    private_dir = (
        private_dir.resolve()
        if private_dir is not None
        else output_dir.parent / f"{output_dir.name}-private"
    )
    if private_dir == output_dir or output_dir in private_dir.parents:
        raise ValueError(
            "private_dir must be outside the public review directory so freeze "
            "cannot copy the selector key"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"refusing to replace an existing v3 selector review: {output_dir}"
        )
    if private_dir.exists() and any(private_dir.iterdir()):
        raise FileExistsError(
            f"refusing to replace an existing v3 selector private key: {private_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    packet_records: dict[str, dict[str, Any]] = {}
    private_reviewers: dict[str, Any] = {}
    for reviewer_id in reviewers:
        packet, private_rows, assignment_summary = _packet_payload(
            selected, reviewer_id, seed=seed
        )
        json_path = output_dir / f"v3_frontier_comparison_{reviewer_id}.json"
        html_path = output_dir / f"v3_frontier_comparison_{reviewer_id}.html"
        json_path.write_text(
            json.dumps(packet, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        html_path.write_text(_review_html(packet), encoding="utf-8")
        packet_records[reviewer_id] = {
            "json_path": json_path.name,
            "json_sha256": file_sha256(json_path),
            "html_path": html_path.name,
            "html_sha256": file_sha256(html_path),
            "immutable_sha256": packet["immutable_sha256"],
            "comparison_count": EXPECTED_COMPARISONS,
            "assignment_balance": assignment_summary,
        }
        private_reviewers[reviewer_id] = {
            "packet_immutable_sha256": packet["immutable_sha256"],
            "items": private_rows,
        }

    private_key = {
        "schema_version": SCHEMA_VERSION,
        "review_type": REVIEW_TYPE,
        "seed": seed,
        "selector_audit_sha256": selector_audit_hash,
        "selector_inventory_sha256": inventory_hash,
        "selection_summary": selection_summary,
        "reviewers": private_reviewers,
    }
    private_key_path = private_dir / "v3_frontier_comparison_private_key.json"
    private_key_path.write_text(
        json.dumps(private_key, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "review_type": REVIEW_TYPE,
        "hash_algorithm": "sha256",
        "seed": seed,
        "reviewers": list(reviewers),
        "comparison_count": EXPECTED_COMPARISONS,
        "selector_audit_sha256": selector_audit_hash,
        "selector_inventory_sha256": inventory_hash,
        "selection_summary": selection_summary,
        "packets": packet_records,
        "private_key_sha256": file_sha256(private_key_path),
        "private_key_distributed_to_reviewers": False,
    }
    manifest_path = output_dir / "v3_frontier_comparison_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    completed_dir = output_dir / "completed"
    completed_dir.mkdir()
    (completed_dir / "README.txt").write_text(
        "Place v3_frontier_comparison_R1_complete.json and "
        "v3_frontier_comparison_R2_complete.json in this directory.\n",
        encoding="ascii",
    )
    return {
        "manifest_path": manifest_path,
        "private_key_path": private_key_path,
        "packet_paths": {
            reviewer_id: {
                "json": output_dir / record["json_path"],
                "html": output_dir / record["html_path"],
            }
            for reviewer_id, record in packet_records.items()
        },
        "comparison_count": EXPECTED_COMPARISONS,
        "selection_summary": selection_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export blinded v3 graph-versus-flat frontier review apps."
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "v3-selector-review"),
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--private-dir",
        default=None,
        help="Directory kept outside the public/frozen selector-review bundle.",
    )
    args = parser.parse_args()
    result = export_v3_frontier_comparison(
        Path(args.output_dir),
        seed=args.seed,
        private_dir=Path(args.private_dir) if args.private_dir else None,
    )
    print(f"Exported {result['comparison_count']} comparisons per reviewer.")
    for reviewer_id, paths in result["packet_paths"].items():
        print(f"{reviewer_id} app: {paths['html']}")
    print(f"Private key (do not distribute): {result['private_key_path']}")
    print(f"Manifest: {result['manifest_path']}")


if __name__ == "__main__":
    main()
