# v3 development revisions

The v3 development calls are prompt checks only. They are excluded from all
paper estimates and frozen experimental evidence.

## Revision 1: `8bcdbc4`

- 20/20 calls completed with `finish_reason=stop`, all on the first attempt.
- All response IDs and dialogue texts were unique.
- Exact 12-turn compliance was 19/20; relaxed 10--14-turn compliance was 20/20.
- Automatic visible-target recall was 1.000.
- Manual prompt inspection found occasional target-driven phrasing and one
  dialogue with an inconsistent speaker role.

Decision: do not lock. Add general instructions for coherent interactions,
consistent speaker roles, idiomatic wording, and avoiding sentences written
only to demonstrate a target. Normalize smart apostrophes only in the blinded
review display; retain raw model text in run records.

## Revision 2: `fff9764`

- 20/20 calls completed with `finish_reason=stop`, all on the first attempt.
- All response IDs and dialogue texts were unique and shared one model,
  endpoint fingerprint, and generation policy.
- Exact and relaxed format compliance were both 20/20.
- Automatic visible-target recall was 0.967. The only automatic miss was the
  `going to` future construction in a dialogue that used the form repeatedly;
  this is a matcher false negative and does not enter the human outcome.
- Manual prompt inspection found materially better role consistency and no
  blocker to the 160-output pilot.

Decision: lock the prompt introduced at `fff9764`, seed `20260710`, the eight
synthetic state overlays, ten scenarios, two conditions, three-target graph
bundle, and the thinking/high/8192 generation policy after one clean validation
run under the final protocol-source revision. The machine-readable lock binds
the full config, development config, validation output, source hashes, and run
metadata.

## Final clean validation: `1bb51f4`

- The unchanged revision-2 prompt was rerun after the protocol-lock code and
  complete source fingerprint were committed.
- 20/20 calls completed with `finish_reason=stop`, all on the first attempt;
  all response IDs and dialogues were unique.
- Exact and relaxed 12-turn compliance were both 20/20.
- Automatic visible-target recall was 1.000.
- The final development metadata and validation now match the complete source
  map byte for byte and are eligible for the machine-readable protocol lock.

## Pilot-remediation validation r4: `14f6381`

- 20/20 persisted outputs satisfied the exact 12-turn/ASCII contract; all had
  `finish_reason=stop`, zero truncation retries, one response model, and one
  system fingerprint.
- One `cefr_only` response failed the content contract and was discarded; its
  retry succeeded. The aggregate pre-rejection contract rate was 20/21
  (95.24%), with rates of 10/11 for `cefr_only` and 10/10 for
  `graph_targets`.
- The automatic visible-target mean was 0.967. The sole apparent miss was a
  matcher false negative: the directions dialogue used the `going to` future
  twice, along with both lexical targets.
- The validation correctly failed under the newly introduced rule that applied
  95% separately to each development arm. At ten accepted records per arm,
  however, that rule unintentionally permits no single rejected response:
  10/11 is 90.91%. The approved plan reserves the 160-call pilot for format
  acceptance; the 20-call stage is a development smoke check.

Decision: do not rerun r4 for a luckier sample and do not create a lock from
it. Preserve its ignored run/results directories. Make the gate stage-aware:
development requires 100% compliant persisted outputs, zero truncation, and an
aggregate attempt-level rate of at least 95%; pilot and full continue to require
at least 95% separately in each condition. Commit that definition and run an
independent dev r5 under the new source fingerprint.

## Stage-aware validation r5: `e5781ac`

- 20/20 persisted outputs had exactly 12 alternating turns and
  `finish_reason=stop`; there were no truncation, provider, timeout, empty, or
  other finish-reason retries.
- Three first responses were rejected by the combined content validator before
  succeeding on attempt two: two in `cefr_only` and one in `graph_targets`.
  The aggregate attempt-level rate was 20/23 (86.96%).
- The stored retry category could not distinguish a structural failure from a
  typographic apostrophe. This matters because raw model text was explicitly
  meant to be retained, with apostrophe normalization confined to evaluation
  and blinded reviewer displays.
- Automatic visible-target recall was again 0.967 because the matcher missed a
  clearly realized `going to` future in the directions dialogue.

Decision: reject r5 and do not lower the structural threshold. Preserve its
ignored run/results directories. Restore the declared raw-text policy, bump the
output contract to version 2, and make automatic retry validate only the exact
12-turn/A-B structure. Continue requesting straight ASCII apostrophes in the
prompt, but preserve any typographic variant returned by the model; the review
export already normalizes it. Run dev r6 under a new source fingerprint before
creating a protocol lock.

## Structure-only validation r6: `481710f`

- 20/20 persisted outputs had exactly 12 alternating turns,
  `finish_reason=stop`, and no truncation, provider, timeout, empty, or other
  finish-reason retry. No persisted record contained a typographic apostrophe,
  although raw typography would have been retained if present.
- Three structurally invalid responses were discarded before a successful
  retry: two in `cefr_only` and one in `graph_targets`. Their attempt-level
  rates were 10/12 and 10/11; these diagnostics are preserved.
- Automatic visible-target recall was 0.900 because the matcher assigned zero
  recall to a directions dialogue that visibly used `turn`, `street`, and the
  `going to` future. This is an automatic matcher failure, not a generation
  miss, and the metric remains secondary.
- The run failed only because an independent code review had added a 95%
  threshold to pre-rejection attempts. The approved plan instead specifies
  automatic retries and an exact-format gate on the resulting output set. It
  does not preregister a retry-rate threshold.

Decision: do not rerun r6 and do not silently reinterpret its diagnostics.
Remove the unregistered attempt-level gate rather than tune it to these values.
Persisted exact-format rate remains gated at 95% (and is 100% whenever all
contract-validating calls complete); retry rates remain machine-bound and
reported by condition, while retry exhaustion remains a hard failure. Commit
that restored protocol meaning and run dev r7 under the final source
fingerprint before creating a lock.

## Final-output validation r7: `ee1d637`

- 20/20 calls completed on the first attempt with exact 12-turn structure,
  `finish_reason=stop`, one response model, one system fingerprint, and zero
  truncation or other retry category. The automatic technical gate passed.
- Automatic visible-target recall was 0.933. Both apparent misses were matcher
  false negatives: one dialogue visibly used `turn`, `street`, and `going to`;
  another visibly used `room`, `hotel`, and the comparative `quieter than`.
- Manual review found the target combinations generally usable. The main
  target-conditioned rough spots were mild (`I turn right`, repeated `plan`,
  and a somewhat engineered passive about garden maintenance), not blockers
  for the pilot.
- Manual review did find two role-consistency blockers. In the medical control,
  a receptionist asked clinical questions, reassured the patient, and gave
  treatment advice before sending the patient to the doctor. In the transport
  delay control, two passengers began addressing and then reporting an
  off-stage staff member without a coherent third-speaker representation.

Decision: do not lock r7 despite its automatic pass. Add deterministic
scenario-role guidance shared by both conditions: medical dialogues must keep a
receptionist within check-in duties or use a patient/clinician pair throughout;
passenger/passenger delay dialogues must not voice an off-stage staff member.
Keep the remaining prompt and all gates unchanged, commit the revision, and run
dev r8 before creating the protocol lock.

## Final role-remediation validation r8: `387ec63`

- 20/20 persisted outputs had exactly 12 alternating turns and
  `finish_reason=stop`. They shared one response model and one system
  fingerprint, and all response IDs and dialogue texts were unique.
- There were no truncation, provider, timeout, empty-content, or other
  finish-reason retries. Two records needed structural retries: one
  `cefr_only` record succeeded on attempt three and one `graph_targets` record
  succeeded on attempt two. The resulting 20/23 attempt-level structure rate is
  retained as a diagnostic; the predeclared gate applies to persisted outputs.
- All 20 final dialogues were read without inspecting raw reasoning. The
  medical control kept the receptionist to check-in duties, and both transport
  dialogues maintained a coherent two-person interaction. No critical or high
  role, scenario, format, or naturalness defect remained.
- Three target-conditioned passages were moderately engineered rather than
  blockers: a weekend-planning dialogue detoured through the previous weekend
  to realize past simple, a hotel dialogue repeated several comparatives, and a
  return dialogue used a stiff subject-relative sentence. Isolated question-tag
  and upper-A2 formulaic expressions also merit monitoring in the larger pilot.
- Automatic visible-target recall was 0.900. The two apparent misses were
  matcher false negatives: the directions dialogue visibly used `street`,
  `turn`, and `going to`, while the hotel dialogue used `hotel`, `room`, and
  several comparative forms. No persisted dialogue contained a typographic
  apostrophe.

Decision: approve r8 as the final development prompt check and create the
machine-readable protocol lock. Do not treat its outputs or automatic estimates
as paper evidence. The independent 160-output pilot must determine whether the
isolated target-driven phrasing recurs often enough to require rejection; do not
retune the prompt from this 20-output sample or relax any registered gate.

## Binary-target remediation r9: `77d87f0`

- This revision followed the rejected r2 pilot. The model-visible interface
  renamed the target block, removed irrelevant lexical CEFR metadata, declared
  coverage binary rather than drill-like, and asked for the grammar target in
  one needed turn. The model, seed, three-target bundle, generation policy,
  format contract, and analysis thresholds were unchanged.
- 20/20 persisted outputs had exact 12-turn structure and
  `finish_reason=stop`, with one response model, one system fingerprint, and no
  duplicate response ID or raw/normalized dialogue. There were no truncation or
  provider errors. Two controls needed structural retries; all ten target calls
  succeeded on their first attempt.
- Automatic visible-target recall was 29/30. The sole apparent miss was a
  matcher false negative for the contraction in `I'm going to send a letter`;
  manual target inspection was 30/30.
- Manual final-dialogue review found no high defect and a large improvement over
  r2, but three of ten target outputs remained medium defects. A cafe dialogue
  extended one past-tense mention into a three-turn memory exchange; a return
  dialogue used a subject-relative fragment to introduce a stain; and an
  apartment dialogue used several passive constructions after the requested
  instance. Controls had no material defect.

Decision: do not lock r9 or reinterpret exact one-turn guidance as optional.
Avoid a regex rejection rule that would penalize incidental natural grammar.
Instead require every target-bearing turn to be a complete, interactionally
needed reply; prohibit the partner from echoing or extending the grammar
example; prefer natural alternative forms after coverage; and request a silent
one-use check. Commit this narrow prompt revision and run independent dev r10.

## Echo/fragment remediation r10: `679b98e`

- 20/20 records passed the machine reconstruction with exact final format,
  `finish_reason=stop`, no truncation or provider failure, one model, one system
  fingerprint, and unique response IDs and dialogues. Two controls needed one
  structural retry each; all ten target outputs succeeded on the first attempt.
- Automatic visible-target recall was 25/30, but manual inspection confirmed
  all 30 targets. The five misses were known matcher limitations involving a
  contraction, proper-noun POS tags, a comparative, and a negative-statement
  positive question tag.
- The r9 cafe memory echo and return-item relative fragment were fixed. Across
  the A2 subset, all five grammar targets appeared as one complete instance in
  one turn with no partner echo; there were no medium or high defects. Relative
  clauses and the question tag were also complete, natural, and non-repeated.
- One medium defect remained in the B1 apartment target output. Although every
  sentence was individually natural and there was no narrative detour, the
  dialogue used three passive clauses (`was updated`, `is included`, and
  `Are pets allowed?`) rather than binary one-use coverage. Controls had no
  material defect; the other nine target outputs had no material defect.

Decision: do not lock r10. Add a target-specific passive hint that requests one
passive clause and active wording for later information. Do not add a regex hard
gate that could reject natural language by mistake. Commit and run dev r11 as
the final prompt-only check; if passive multiplicity persists, stop wording
iterations and redesign the interface or validator before another pilot.

## Passive one-use validation r11: `0a2148c`

- 20/20 records passed strict reconstruction with exact final format,
  `finish_reason=stop`, no hard failure or truncation, one model, one system
  fingerprint, and unique raw and normalized dialogues. One control needed one
  structural retry; all ten target outputs succeeded on the first attempt.
- Automatic visible-target recall was 27/30. Manual inspection confirmed 30/30;
  the three apparent misses were known contraction, POS, and comparative-matcher
  false negatives.
- The apartment output used exactly one passive clause (`was painted`) and
  expressed later information with active or simple clauses. The relative and
  question-tag outputs were complete, relevant, and non-repeated. B1 review
  found no medium or high defect.
- A form-count audit flagged two A2 outputs because one coherent past-time
  utterance contained two past forms, and in the cafe case the partner naturally
  replied with `liked`. The dialogues did not repeat a construction as a drill,
  add unsupported facts, break roles, or become semantically incoherent. They
  are low-level density warnings rather than material naturalness defects. This
  distinction follows the earlier decision not to substitute a brittle regex
  count for interactional quality.

Decision: approve r11 as the final development prompt and stop prompt tuning.
Freeze it only after recording the pilot content-quality rubric. The rubric
must be applied to all 160 r3 outputs and treats conspicuous, interactionally
unnecessary target use as a defect; multiple inflected forms are not a defect by
count alone. Development and pilot remain excluded from paper evidence.

## Full-run dialogue review instrument

The 800-output full run was launched only after the confirmatory selector
round-2 evidence had been committed and bound into the launch receipt. The run
completed at one committed revision, and its runtime/cache audit found 800
unique response IDs, no exact or normalized dialogue duplicate, one response
model, one system fingerprint, and no provenance or cache-accounting failure.
These automatic checks do not replace the human evaluation described below.

The first dialogue-review export prepared browser-based packets with separate
`realized`, `correct`, and `natural` target questions. Before either reviewer
entered a scored response, the coordinator replaced that interface with a
smaller plain Markdown instrument. This was an interface and instrument
simplification, not a result-driven change: the frozen 80-dialogue sample,
blinded IDs, dialogue text, six displayed targets per item, seed, conditions,
and headline thresholds were unchanged.

The instrument actually used had the following fields:

- Naturalness, coherence, scenario fit, and level appropriateness, each scored
  from 1 to 5;
- one binary `correct and natural realization` judgment for each displayed
  target.

The binary target field is a single combined human judgment. It must not be
expanded after collection into three purportedly independent `realized`,
`correct`, and `natural` observations. Agreement, target adjudication, and
target-derived outcomes use the combined field that the reviewers actually
supplied. The automatic occurrence rule is compared with this field only as a
secondary proxy-concordance diagnostic; it is not reported as matcher
precision or recall because the human judgment also includes correctness and
naturalness.

R1 and R2 each received only their own Markdown file and the identical written
instructions embedded at its beginning. They completed all 80 dialogues and
all 480 target decisions independently. There was no scored practice set,
calibration meeting, reviewer discussion, browser page, or separate rubric
attestation. The abandoned browser artifacts are not scored human evidence.

The returned files are:

- `results/v3-full/plain_dialogue_review/completed/review_R1_completed.md`
  (SHA-256 `389f3ee658a70699af6a0e149c7ab5bbe91d83250016e1b61c18f0d25d44757e`);
- `results/v3-full/plain_dialogue_review/completed/review_R2_completed.md`
  (SHA-256 `a3496b4cdddfe9dbb6e4485aac356e0eeda4eb3e34fffa8b119f927c7ab41877`).

Both files contain 80 unique item IDs, 480 unique target IDs, 320 valid ordinal
ratings, 480 valid binary judgments, and no unfinished placeholder. After
normalizing line endings and restoring only the rating placeholders, each
returned file matches its assigned blank packet exactly; dialogue, scenario,
CEFR, target, gloss, ID, and order text were not modified.

The independent ratings create two coordinator-adjudication entries under the
predeclared rule (all binary disagreements and ordinal differences of at least
two):

- `V3A0027`, level appropriateness: R1 = 3 and R2 = 5;
- `V3A0039T01`, comparative adjectives, combined correct-and-natural
  realization: R1 = 0 and R2 = 1.

The coordinator resolves only those two entries after both reviewer files are
locked. The analyzer performs the plain-Markdown validation and canonical
conversion internally, writes the adjudication queue, and is rerun after the
plain adjudication artifact has been completed:

```powershell
conda run --no-capture-output -n rage_kg python -m experiments.analyze_annotations_v3 --config experiments/config-v3.yaml
```

After the analyzer reports two completed reviews, zero unresolved
adjudications, and passing counterfactual-selectivity and naturalness gates,
freeze and independently verify the evidence bundle:

```powershell
conda run --no-capture-output -n rage_kg python -m experiments.freeze_v3_round2
conda run --no-capture-output -n rage_kg python -m experiments.freeze_v3_round2 --verify results/frozen/english_personalization_v3
```

The frozen bundle retains the two completed Markdown files, their conversion
and source hashes, canonical ratings, analysis tables, adjudication decisions,
and public sampling metadata. The private annotation key, abandoned review
pages, and raw reasoning content are excluded.
