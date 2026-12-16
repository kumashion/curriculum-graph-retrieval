# v3 selector round-2 A/B review handoff

Round 1 is retained only as a failed-calibration diagnostic. The confirmatory
selector review is round 2: the same frozen 40 cells and seed, with newly
randomized A/B labels and packet order. The full 800-output run remains blocked
until round 2 passes every gate.

Classmates or teachers are acceptable reviewers; no formal CEFR, TESOL, or
teaching credential is assumed or claimed.

## Shared rubric before evidence

Both reviewers first read:

`results/v3-selector-review/round2/V3_SELECTOR_REVIEW_RUBRIC.md`

The examples are illustrative anchors only. Reviewers do not answer them and
do not need to meet or discuss them. They independently complete the 40
evidence items using the same rubric.

The full frozen rubric is also available in
`paper_output/V3_SELECTOR_REVIEW_RUBRIC.md` and copied beside the HTML packets.

## Independent evidence assignment

- R1 opens only
  `results/v3-selector-review/round2/v3_frontier_comparison_round2_R1.html`.
- R2 opens only
  `results/v3-selector-review/round2/v3_frontier_comparison_round2_R2.html`.
- Each reviewer confirms that they read the written rubric.
- A and B are independently randomized. Do not infer which selector produced
  either option.
- Do not compare answers, reveal files, or discuss individual evidence items
  until both completed JSON files have been exported.

## Rating each card

Each option contains two lexical targets and one grammar target.

1. Rate learner appropriateness from 1 to 5.
2. Rate scenario fit from 1 to 5 based on whether the three displayed targets
   naturally support the task. A scenario tag alone does not justify a 5.
3. Mark a missing prerequisite only when a foundation required before the
   target is absent from the mastered list. A declared weakness alone is not a
   prerequisite gap.
4. When marking `Yes`, name the missing foundation in that option's dedicated
   field.
5. Choose A, B, or Tie as the overall preference.
6. Write a concrete reviewer note for every rating of 1–2 or any
   missing-prerequisite `Yes`.

The page enforces these requirements before it exports a completed file. Draft
export/import and browser-local progress remain available.

## Delivery

Put the unedited downloads in:

`results/v3-selector-review/round2/completed/`

- `v3_frontier_comparison_round2_R1_complete.json`
- `v3_frontier_comparison_round2_R2_complete.json`

Do not distribute or open the private mapping at
`results/v3-selector-review-private/round2/`.

The coordinator then runs the strict round-2 validator and the frozen
agreement/non-inferiority analyzer. Ordinal QWK 0.60 and binary AC1 0.80 remain
reported reliability benchmarks, not repeat-review gates. All binary
disagreements, ordinal differences of at least 2, graph missing-prerequisite
flags, and graph ratings of 1–2 must be resolved or audited before
`freeze_ready=true`. Confirmed graph implementation defects block the full run.
