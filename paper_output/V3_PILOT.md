# v3 pilot decisions

Pilot outputs are development diagnostics. A pilot enters no paper estimate or
frozen evidence unless every predeclared gate passes and a machine-readable
approval binds the exact protocol revision.

## Pilot r1: `b49761d` (rejected)

- 160/160 calls completed with no API error, hard failure, truncation, or
  resume; every final response had `finish_reason=stop` and succeeded on the
  first attempt.
- Response IDs, dialogue texts, and reasoning hashes were all unique, and all
  records shared one model, endpoint, system fingerprint, Git revision, and
  run provenance.
- Exact 12-turn compliance was 147/160 (91.875%), below the predeclared 95%
  pilot gate. The rates were 70/80 for `cefr_only` and 77/80 for
  `graph_targets`; all 13 failures remained within the relaxed 10--14-turn
  diagnostic range.
- The two prompt arms were not fair. Coherence, stable-role, idiomatic-language,
  and anti-padding instructions had been added only to `graph_targets`, while
  `cefr_only` still used the older base template. Medical-appointment controls
  exposed role switching, and the condition-specific format rates confirmed
  that the asymmetry had observable effects.
- A stratified manual audit also found occasional target-driven padding or
  repetition. The next prompt must request one clear, natural use per target,
  allow repetition only when the interaction requires it, and give coherence
  priority over extra demonstrations.
- Thirty-five raw responses contained typographic apostrophes. Raw r1 text is
  retained unchanged; reviewer displays normalize supported apostrophe forms.
- Cache accounting was internally consistent. There were no exact or
  normalized duplicate dialogues, including within identical-prompt groups,
  and no evidence that prompt-cache hits copied a previous answer. Runtime was
  mainly explained by completion/reasoning length; the second half was slower,
  not faster, than the first.

Decision: reject pilot r1 and preserve it under the ignored
`runs/v3-pilot-r1-failed/` and `results/v3-pilot-r1-failed/` directories. This
is an implementation/prompt defect discovered by a planned pilot, not a result
used to change an outcome threshold. Build a new revision with a shared prompt
contract, response-level format validation and retry, explicit ASCII
apostrophes, and monotonic request timing. Rerun the 20-call development check,
replace the protocol lock, and execute an independent pilot r2. Do not approve
the full run from r1.

## Remediation before dev r4

- Both conditions now share one prompt template; only the pedagogical-target
  block differs.
- Accepted records must contain exactly 12 alternating A/B turns. Raw model
  typography is preserved; supported apostrophe variants are normalized only
  in reviewer displays and automatic matching. Structurally invalid responses
  are retried, never edited into compliance.
- The approved 95% format gate applies to persisted outputs after automatic
  validation/retry. Pre-rejection structure rates are reported by condition as
  diagnostics with no unregistered threshold; retry exhaustion is a hard
  failure, so it cannot silently create an invalid persisted record.
- Any `finish_reason=length` on any attempt fails the truncation gate. Other
  retry categories are recorded without retaining rejected text or reasoning.
- Dev, pilot, full preflight, and freeze independently reconstruct every run,
  prompt, lesson, metric, raw CSV row, provenance fingerprint, and record hash.
  The actual response model and system fingerprint must each be singleton.
- Seed `20260710`, safety switches, reviewer sampling, and public/private review
  keys are now enforced throughout the decision and freeze chain.

The obsolete r1 protocol lock was removed. Dev r4 exposed small-sample gate
discretization, dev r5 exposed that one retry counter mixed structure with
typography, and dev r6 showed that the extra attempt-level threshold was not in
the approved protocol. None was rerun for a luckier draw. Details are in
`V3_DEVELOPMENT.md`. Dev r7 passed its automatic gates but failed the manual
role-consistency check. Dev r8 passed both the automatic checks and the full
manual dialogue review, so it is eligible for the replacement protocol lock.
The 160-output pilot remains responsible for detecting whether the isolated
target-driven phrasing seen in r8 is systematic.

## Pilot r2: `c9defe5` (rejected for content quality)

- The strict machine reconstruction accepted all 160/160 persisted records.
  Every final response had `finish_reason=stop` and exact 12-turn structure;
  there were no truncation, provider, timeout, empty-content, or other
  finish-reason retries. Twelve records needed a structural retry, producing 16
  rejected structural attempts in 176 total attempts.
- All records shared `deepseek-v4-pro` and one system fingerprint. Response IDs,
  raw dialogues, and punctuation/case-normalized dialogues were each 160/160
  unique. No final dialogue contained a typographic apostrophe. Completion-token
  use ranged from 324 to 3,552, well below the 8,192-token cap.
- The first launcher lost its stdout pipe after the first record had been
  persisted. The runner consequently logged 159 local `OSError` exceptions from
  its progress `print`, not from generation. A normal same-revision resume
  fingerprint-validated and reused all 160 records, made no replacement calls,
  removed the transient error log through the normal runner path, and rebuilt a
  zero-error manifest. The subsequent bundle reconstruction passed.
- Automatic diagnostics showed a `graph_targets - cefr_only` same-level CS
  difference of 0.554 (crossed-cluster 95% CI [0.425, 0.675]) and an automatic
  in-level difference of 0.001 (95% CI [-0.016, 0.017]). Visible-target recall
  was 0.954; inspected misses included matcher false negatives. These pilot
  estimates are development diagnostics and are excluded from paper evidence.
- All 160 final dialogues were then inspected without reading raw reasoning.
  The control arm had no material (medium-or-high) content defect in 80 outputs.
  The target arm had 26 medium and seven high defects in 80 outputs: 33/80
  (41.25%). By stratum, the target-arm material rates were 11/20 for A2
  ordinary, 10/20 for A2 prerequisite-gap, 6/20 for B1 ordinary, and 6/20 for
  B1 prerequisite-gap profiles.
- The repeated pattern was not a selector or API failure. The model treated an
  explicit grammar target as a drill despite the word `once`: it repeated past
  or future forms, comparatives, passives, relatives, or question tags; inserted
  irrelevant anecdotes; or invented unsupported premises to license a tag.
  Lexical targets were sometimes repeated along with the grammar construction.

Decision: reject r2 even though its machine-only validation file says `passed`.
Do not write a pilot approval or start the full run. Preserve the ignored r2
bundle, bind the rejection in `v3_pilot_r2_quality_decision.json`, and make
pilot approval fail closed on a separate content-quality decision. Revise only
the target-use interface: make coverage explicitly binary, put the grammar
target in one needed turn, and forbid deliberate post-coverage demonstrations
or target-created detours. Keep the three-target selector, model, seed,
generation policy, format gate, and analysis thresholds unchanged. Commit the
new source revision, run a targeted 20-call development check, create a new
protocol lock, and run an independent pilot r3.

## Pilot r3: `a7cfdb2` (approved)

- The runner completed 160/160 calls in one uninterrupted invocation. Strict
  reconstruction found 160 final `stop` responses, exact 12-turn format for all
  records, zero hard failure or truncation, one model, one system fingerprint,
  and no exact or normalized dialogue duplicate. Seven records needed a format
  retry; all nine rejected attempts were content-contract failures rather than
  provider or finish-reason errors.
- Completion-token use ranged from 282 to 4,358, below the 8,192-token cap.
  The first and second chronological halves averaged 18.95 and 16.69 seconds;
  prompt-cache hits did not create duplicate outputs. Two raw dialogues used a
  typographic apostrophe. They remain unchanged in provenance and are normalized
  only in the reviewer display, as specified by the output contract.
- Automatic development diagnostics favored the target interface: same-level
  CS was 0.608 higher than `cefr_only` (crossed-cluster 95% CI [0.479, 0.742]).
  The automatic in-level difference was -0.004 (95% CI [-0.039, 0.026]), and
  visible-target recall was 0.929. These are pilot diagnostics, not paper
  evidence; known matcher false negatives remain subject to full-study matcher
  validation.
- All 160 final dialogues were reviewed under the rubric fixed before r3.
  Controls had 70 `none`, 10 `low`, and no material defect. Targets had 46
  `none`, 28 `low`, six `medium`, and no `high`: 6/80 material defects (7.5%)
  versus 0/80 controls, a difference of 0.075.
- Target-arm material counts for the eight 10-dialogue profile/grammar strata
  were 0, 2, 1, 0, 0, 2, 0, and 1. Thus every stratum was at or below the
  predeclared limit of two. No systematic role drift, third-speaker
  impersonation, fragment, or CEFR-ceiling failure appeared.
- The six medium cases were retained rather than regenerated: two `going to`
  realization/point-of-use problems, one unsupported prior medical treatment,
  one relative-clause return detour, one cafe product/size mismatch, and one
  unsupported cafe question-tag premise. They represent the residual variation
  that the full human Naturalness guardrail must evaluate.

Decision: r3 passes every machine and content-quality pilot gate. Bind the full
160-dialogue decision in `v3_pilot_quality_decision.json`, create the pilot
approval, and do not tune the prompt again. Pilot records and their estimates
remain development-only and are excluded from frozen paper evidence.
