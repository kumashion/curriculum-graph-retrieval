# Full-run annotation calibration log

Status: **MAIN REVIEW AND ADJUDICATION COMPLETE; NATURALNESS IS THE ONLY
SECONDARY ORDINAL GUARDRAIL**. At the main-review authorization decision,
neither reviewer had started the 100 scored full-run outputs. Calibration
workbooks are reviewer training records, not paper evidence. The completed
full-sample first pass prompted a conservative post-rating, pre-effect-analysis
claim restriction recorded below; it does not rewrite the earlier calibration
decision as a preregistration.

## Scope and reviewers

- Date: 2026-07-11
- Roles: pseudonymous full-run reviewers R1 and R2
- Recruitment: convenience sample of trained non-experts under
  `REVIEWER_QUALIFICATIONS.md`
- Calibration source: excluded pilot-r2 outputs, never the sampled full-run
  study items
- Target gate: Gwet's AC1 at least `0.80`
- Ordinal gate: quadratic-weighted kappa at least `0.60`; when kappa is
  undefined solely because both reviewers use one identical category,
  `1.00` exact agreement with zero disagreements is accepted

## Round 1: initial calibration

The reviewers independently rated the same 10 dialogues and 79 target rows.
The first comparison found a scale mismatch in naturalness and scenario fit.

| Dimension | Exact agreement | Quadratic-weighted kappa | Gate |
| --- | ---: | ---: | --- |
| Naturalness | 0.50 | 0.487 | Miss |
| Coherence | 0.50 | 0.675 | Pass |
| Scenario fit | 0.80 | 0.412 | Miss |
| Level appropriateness | 0.90 | 0.000 | Miss; ceiling prevalence |

All four binary target decisions had Gwet's AC1 of `1.000`. After discussing
only rubric interpretation, the reviewers froze a first clarification and
re-rated the same 10 items.

Archived workbook SHA-256 values:

- R1: `1edf33a3dd103d429f6b5faa72a5888786582595d1f7dd7f43541212e245f9c9`
- R2: `c5d92a64b72354ece8adbce9b1d5caf5873211194c0f366ffecafc29c790f17e`

## Round 2: same-item re-rating

| Dimension | Exact agreement | Mean absolute difference | Quadratic-weighted kappa | Differences >=2 | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Naturalness | 0.40 | 0.80 | 0.348 | 2 | Miss |
| Coherence | 0.80 | 0.30 | 0.667 | 1 | Pass |
| Scenario fit | 0.80 | 0.20 | 0.630 | 0 | Pass |
| Level appropriateness | 1.00 | 0.00 | undefined | 0 | Pass by exact-agreement rule |

The 79 target rows again had perfect agreement for realized, correct, natural,
and their combined indicator (raw agreement, Cohen's kappa, and Gwet's AC1 all
`1.000`). Workbook structure, immutable source content, and source hashes
passed audit. R1's spreadsheet application rewrote 129 formulas into equivalent
unquoted or shared-formula representations; calculated values and dependencies
were unchanged.

Re-rated workbook SHA-256 values:

- R1: `6d09b766e39d5d88a3d5a086ed933244c4826ecdfc9288f5c60b594d10c452d1`
- R2: `6940d462bf21bf24c7d658867d2cc0c55aafe846c9d6325fa04a349d15a9a02d`

## Diagnosis and frozen anchors

R1 treated a visibly target-rich exchange as inherently unnatural, whereas R2
did not. Target density or suspected hidden prompting is not observable quality
evidence and must not affect a rating by itself. The following anchors are now
frozen before any full-run item is scored:

- judge the visible dialogue only;
- do not penalize target density when wording and transitions remain plausible;
- naturalness 5 has no noticeable wording issue, 4 has one isolated minor
  awkwardness, 3 has a noticeable but still usable awkward/implausible/visibly
  forced expression, and 2 has several serious recurring problems;
- place contradictions and broken links in coherence, not automatically in
  naturalness; one local contradiction in an understandable exchange is
  normally coherence 3;
- scenario fit 5 is specific, complete, and plausible, while 4 allows one
  small omission, detour, or inaccuracy;
- level appropriateness measures difficulty only and does not absorb defects
  from the other three dimensions.

Reference discussions from the first calibration set fixed the intended scale:
`C-A0001` and `C-A0011` are naturalness 5; `C-A0003` is approximately
naturalness 3 and coherence 3; `C-A0009` is naturalness 3; and `C-A0005` is
coherence 3. These examples are training anchors, not scored evidence.

This clarification was derived only from blinded practice disagreements and
rubric interpretation. Reviewers and the coordinator did not use condition
labels or a preferred experimental result to set the anchors.

## Round 3: unseen-item recalibration and decision

R1 and R2 rated 10 previously unseen pilot-r2 dialogues, one per
scenario-by-CEFR cell, using only the four ordinal scales. Selection is
deterministic: after excluding prior calibration IDs, choose the first blinded
annotation ID in each cell. Reviewers worked independently and did not discuss
items until both workbooks were locked.

Selected source IDs, in workbook order, are `A0008`, `A0062`, `A0022`,
`A0033`, `A0007`, `A0073`, `A0014`, `A0017`, `A0010`, and `A0002`. The shared
immutable selection digest is
`b5bc89f5a2b2410a787ee525a50b8f32037329b3cada79c359b69aeab5dcd3b0`.
Initial blank-template SHA-256 values are:

- R1: `54936235484a2891e82f13b2189c3cbdc768cba8f4913893ee46a50a71b174d1`
- R2: `1c5deaa1f4de8b13015cfb247b0053017e614a65b17196906575ce3b964192d9`

Both returned workbooks passed the structural audit: immutable content and
formulas were unchanged, all 40 ratings were legal integers, source hashes and
the selection digest matched, reviewer IDs were distinct, and both Submission
sheets reported 10/10 and independent completion on 2026-07-11.

Completed workbook SHA-256 values:

- R1: `1ad5bd3c9492aa308f3489f891729b914c5d8b2dc7c4200b989a27f34698785c`
- R2: `95ada4d7b65e6fc6ea2a6f581e8edf12a63e8524a1223d660a0615eaad55ec9c`

| Dimension | Exact agreement | Mean absolute difference | Quadratic-weighted kappa | Differences >=2 | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Naturalness | 0.60 | 0.40 | 0.759 | 0 | Pass |
| Coherence | 0.70 | 0.50 | 0.430 | 2 | Exploratory |
| Scenario fit | 1.00 | 0.00 | 1.000 | 0 | Pass |
| Level appropriateness | 0.70 | 0.30 | 0.000 | 0 | Exploratory |

The two large coherence differences were `RC-A0062` and `RC-A0033`, both
R1=3 versus R2=5. For level appropriateness, R2 used 5 for all 10 items while
R1 used 4 for three items and 5 for seven; this does not satisfy the perfect
exact-agreement exception.

Under the rule frozen before Round 3, there is no further calibration cycle.
The 100-item main review was authorized. Naturalness and scenario fit met the
calibration release gate, while coherence and level appropriateness were
already designated exploratory. These release decisions authorized scoring.
The later post-rating, pre-effect-analysis amendment reused the calibration
threshold only as a one-way conservative claim restriction; it was not a
registered full-sample gate. The output-level Naturalness result
does not alter the separately calibrated target-level binary `natural`
decision, whose prior Gwet's AC1 was 1.000.

## Main-review release

Clean main-only workbooks were rebuilt from the canonical full-run annotation
CSVs rather than copied from any reviewer-edited calibration workbook. Each
contains exactly eight sheets (Instructions, five 20-item Review sheets,
Progress, and Submission), 100 outputs, and 790 target rows. The release audit
confirmed 400 blank output-rating cells, 2,370 blank target-decision cells, 890
blank note fields, complete data validation, zero formula errors, no private or
condition fields, R1/R2 blinded-content symmetry, and correct positive and
negative completion smoke tests.

Release-master SHA-256 values:

- R1 workbook: `3ff2c5404097683e617e3ab0446726ede09c99315544fd063648b9ce3d26f3d8`
- R2 workbook: `18c81c1b094891ffd87ea5cbdc5ed8667924442635fc9293a9c3324845e50104`
- R1 rating map: `c15e1a4bea17f7e3ca6f62d5586de447623965d1445d18db537979044d09a0c5`
- R2 rating map: `b5050aee48a0fd4a968f0b9b04af0e48a9cfa570efffedae5010dbd336dffb1e`

Canonical source SHA-256 values:

- R1 outputs: `8eb81f201d3b5cc397a64aeb0bb0192071a4d80180fea2e0d6ffeae7ed58b587`
- R1 targets: `0c3fbfed532ad9bb3a9a548bf783790616a416c709c97201d4aca256364b477f`
- R2 outputs: `f5883ac0343f6af826698e9ebb082d48b97a212f9445d2f51a4bc3cd8230d012`
- R2 targets: `8bc66bf61e92a62c8b5cdc1a1e170a6d48ad5dc584d6356ebd3e06f48b3de385`

The release masters begin at 0/100 and must not be overwritten. Each reviewer
returns a separately saved completed copy. Only ratings, notes, and the fixed
pseudonymous reviewer ID are imported by blinded item ID into the canonical
CSV packet for analysis.

## Full main review: locked first-pass agreement

Both reviewers completed all 100 output cards and all 790 target rows
independently. The completed workbooks passed structural and immutable-content
checks before their mutable ratings and notes were imported into the canonical
reviewer CSVs. Completed-workbook SHA-256 values are:

- R1: `875081258bffac9b4a87eefd8fbc37745f1f20de5e8189f4de994b9138aec69e`
- R2: `b5877dcbfcea13eb9a6931ed794cf94d0e458fb458c358d769c57743464f6cc0`

Imported canonical reviewer CSV SHA-256 values are:

- R1 outputs: `b549640a36a2d86941e10c845ae90232ac48832047e9b2cfd9d0e6273f333785`
- R1 targets: `cfa8ea61a337c59a6abf8d2983af50b30d13af7fd165559af93980f55f26cc97`
- R2 outputs: `e772efa5a04905e20954a394510d16faef272345f191ef6351027610b7c4cbe2`
- R2 targets: `fd1de03cce41a796c5716c5a928e7fae7e74782c4eeefdf13db41572a7775db2`

The locked first-pass ordinal agreement results use 2,000 cluster-bootstrap
iterations with seed `20260710`. Before adjudication or any adjudicated-human
condition summary or effect estimate was computed, the study conservatively
reused the calibration threshold of `0.60` as a one-way claim restriction: a
calibration-authorized guardrail may
be downgraded when the full-sample point estimate is below the threshold, but
an exploratory metric may not be promoted. The interval reports sampling
uncertainty and is not used as the role threshold.

| Dimension | Exact agreement | Quadratic-weighted kappa | Bootstrap 95% CI | Final role |
| --- | ---: | ---: | ---: | --- |
| Naturalness | 0.620 | 0.633 | [0.499, 0.751] | Secondary non-inferiority guardrail |
| Coherence | 0.730 | 0.539 | [0.319, 0.715] | Exploratory |
| Scenario fit | 0.850 | 0.583 | [0.327, 0.763] | Exploratory |
| Level appropriateness | 0.820 | -0.019 | [-0.055, 0.000] | Exploratory |

The target-level binary decisions retain their confirmatory-outcome role. All
four overall agreement rows remain well above the registered AC1 gate:

| Target decision | Raw agreement | Cohen's kappa | Gwet's AC1 | Role |
| --- | ---: | ---: | ---: | --- |
| Realized | 0.997 | 0.995 | 0.995 | Confirmatory outcome input |
| Correct | 0.997 | 0.995 | 0.995 | Confirmatory outcome input |
| Natural | 0.995 | 0.989 | 0.990 | Confirmatory outcome input |
| Realized, correct, and natural | 0.995 | 0.989 | 0.990 | Confirmatory combined indicator |

The first pass created 17 adjudication rows: nine output items and four target
items had at least one queued disagreement. Independent adjudicator `ADJ1`
resolved all 17 fields on 2026-07-11, supplied a reason for every decision, and
confirmed independent completion without prior discussion with R1 or R2. The
completed adjudication workbook SHA-256 is
`422752cfccbdd92b90226bd91152e421d33df59b42691e246d62a941f7c6ada7`.
The canonical resolved queue SHA-256 is
`81105b7fd95c4e757f809ae6a181203766b6c02625892a4014f011b66a1540b7`.
Original reviewer values and notes remain unchanged in the resolved queue.

The conservative amendment is locked in
`human_guardrail_role_lock.json`. Naturalness is the only ordinal measure that
may support a secondary non-inferiority guardrail. Coherence, scenario fit, and
level appropriateness must be reported, if used, only as exploratory or
descriptive outcomes. In particular, Scenario fit passed the calibration-stage
release rule, but its full-sample first-pass kappa of `0.583` triggered a
one-way post-rating restriction before any adjudicated-human condition effects
were inspected.
This restriction cannot promote any previously exploratory metric. Target-level
binary decisions remain inputs to the confirmatory human outcomes;
output-level Naturalness and target-level binary `natural` remain distinct
measures.

## Final analysis handoff

The canonical analyzer completed with 100 unique outputs, 790 unique target
decisions, zero unresolved adjudication rows, four confirmatory Holm-family
contrasts, six separately labelled secondary comparisons, and three matcher
validation rows. The independent automatic-analysis cross-check reproduced all
four confirmatory point estimates. Its bootstrap intervals and p-values are not
the canonical inferential record because that cross-check uses a separate
resampling run; the paper reports the locked 2,000-iteration results from
`human_results/comparisons.csv`.

The final automatic-analysis implementation also emits one separately labelled
`automatic_in_level_sensitivity` row for `full_kg - target_list`. This closes an
implementation omission for the protocol's already declared lower-bound metric,
direction, and `-0.05` sensitivity margin; it is secondary, unadjusted, and is
not part of either four-test family.
