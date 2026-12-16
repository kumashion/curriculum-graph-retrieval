# RAGE-KG 2026 experiment protocol

Status: pre-result protocol. Freeze this document, the configs, prompts, model
choice, reviewer-qualification and annotation guides, graph, and source hashes
before the full run.

## Claim boundary

The system consumes an externally supplied learner-state overlay. It does not
infer proficiency from dialogue and is not a knowledge-tracing system. The
experiment asks whether a supplied state changes curriculum selection and
generated practice beyond a CEFR label; it does not measure learning gains.

## Registered constants

- Protocol seed for mode selection, sampling, and bootstrap analysis:
  `20260710`.
- Human ordinal-guardrail non-inferiority margin: `-0.5` rating points for a
  first-minus-second condition difference. Non-inferiority requires the lower
  confidence bound to exceed this margin.
- Development mode-selection margin for the **human correct-and-natural target
  rate**: `-0.05` rate units.
- Pilot/full sensitivity margin for the **secondary automatic in-level lower
  bound**: `-0.05` rate units.

The two `-0.05` margins have different outcomes and decision stages. They must
not be pooled or substituted for one another. Automatic metrics remain
secondary even when a sensitivity check passes.

## Research questions

- **RQ1 — learner-conditioned selection:** do same-CEFR learners with different
  node-level weaknesses receive distinct, prerequisite-safe, scenario-relevant
  frontiers that two trained non-expert reviewers judge face-valid under a
  frozen rubric?
- **RQ2 — generated personalization:** does content for learner `u` realize
  `u`'s frontier more strongly than the frontier of matched learner `v`?
- **RQ3 — graph-context value:** with identical mandatory targets, do graph
  relations improve correct-and-natural target realization over a target list?
- **RQ4 — guardrails:** is any effect obtained without a practically important
  loss in level appropriateness, naturalness, coherence, or scenario fit?

## Profiles, conditions, and grids

Use matched A2 profiles (`P1`, `P4`) and matched B1 profiles (`P2`, `P3`). Pair
members share the CEFR ceiling and base mastery surface but have disjoint
lexical and grammatical weaknesses. These are synthetic experimental inputs.

Hold generator mode, decoding, output length, scenario, CEFR ceiling, and
sample count fixed across these conditions:

1. `cefr_only`: scenario and CEFR ceiling only;
2. `profile_prompt`: the same weaknesses as a flat profile, without retrieval;
3. `target_list`: the selected targets and their labels/glosses, without graph
   neighbours or relations;
4. `full_kg`: the identical target list plus filtered prerequisite/support
   relations;
5. `wrong_profile`: full graph context for the matched same-CEFR learner.

The pilot is 4 profiles × 5 scenarios × 5 conditions × 2 replications = 200
outputs. The full grid changes only the replication count to 10 = 1,000
outputs.

## Trained-reviewer frontier generation gate

The deterministic audit is the primary check of encoded graph and retrieval
invariants but cannot identify every obvious pedagogical or scenario mismatch.
Before pilot or full generation, export all 20 profile–scenario frontiers for a
structured face-validity check:

```powershell
python -m experiments.export_frontier_review
```

R1 and R2 independently score every row:

- `appropriateness_rating_1to5`;
- `scenario_fit_rating_1to5`;
- `missing_prerequisite` (`0` or `1`), with notes where useful.

The anchors and independence rules in `FRONTIER_REVIEW_GUIDE.md` and the
recruitment/training rules in `REVIEWER_QUALIFICATIONS.md` are frozen with this
protocol and supplied unchanged to both reviewers. Reviewers may be classmates
or teachers recruited by convenience and are reported as trained non-experts,
not domain experts.

Analyze the two locked first-pass files with:

```powershell
python -m experiments.analyze_frontier_review
```

Any rating disagreement, missing-prerequisite disagreement, rating below 3, or
missing-prerequisite flag enters the adjudication queue. The analyzer may set
`generation_ready=true` only when both reviewers completed all 20 rows, every
queue row has a documented adjudication, every final appropriateness and
scenario-fit rating is at least 3, and every final missing-prerequisite value is
0. A confirmed low score or missing prerequisite requires graph/frontier
revision and a newly exported review version; adjudication cannot waive the
quality gate.

`generation_ready=true` means that this deterministic-plus-trained-reviewer
quality-control gate passed. It does not establish expert validation of the
authored prerequisite, scenario-link, or pedagogical relations.

## Human outcomes and confirmatory family

For output `y`, let `F_u` and `F_v` be the intended and matched same-CEFR
frontiers. The adjudicated indicator `H(y,t)` is 1 only when target `t` is
realized, correct, and natural.

`PFR(y,u) = sum(H(y,t) for t in F_u) / |F_u|`

`CS(y,u,v) = PFR(y,u) - PFR(y,v)`

The only confirmatory family contains these four cell-level contrasts, in this
order:

1. `profile_prompt - cefr_only` on human CS;
2. `target_list - profile_prompt` on human CS;
3. `full_kg - wrong_profile` on human CS;
4. `full_kg - target_list` on human correct-and-natural intended-target
   realization.

Apply Holm correction across exactly these four adjudicated-human tests. Report
paired differences and clustered 95% confidence intervals. Do not promote any
automatic matcher result into this family.

Automatic intended/counterfactual frontier recall, visible-target recall,
lexical/grammar coverage, in-level/OOV bounds, and corresponding contrasts are
secondary screening or sensitivity analyses. In particular, hidden-target
coverage is not a fair headline comparison between `cefr_only` and a
target-visible condition.

Before every automatic text evaluation, map U+2018, U+2019, U+02BC, and U+FF07
to the ASCII apostrophe U+0027. This deterministic evaluation view prevents
typographic apostrophe choice from changing tokenization or matcher results;
the raw dialogue stored in each run record remains unchanged.

## Guardrails and human validation

The human guardrails are level appropriateness, naturalness, coherence, and
scenario fit on five-point scales. Apply the registered `-0.5` point margin to
declared first-minus-second comparisons; a non-significant difference is not
evidence of “no cost.” Report automatic OOV worst/best-case in-level bounds,
above-level violation, output length, lexical diversity, and failure rate as
secondary diagnostics. The old lexicon-known-only `strict` rate is not a lower
bound.

The short-paper minimum is one output per profile–scenario–condition cell (100
outputs), rated independently by two blinded reviewers. Adjudicate target-use
disagreements and output-rating differences defined by the frozen annotation
guide. Report weighted kappa for ordinal ratings and agreement/kappa for binary
target decisions, including lexical/grammatical breakdowns.

Reviewer recruitment, training, calibration, adjudicator independence, private
metadata, and aggregate disclosure follow `REVIEWER_QUALIFICATIONS.md`.
Classmates or teachers may serve after the common briefing and practice; no
specialist credential or CEFR level is inferred. If registered agreement remains
below threshold after retraining, the affected outcome is exploratory or
excluded from the confirmatory claim.

`python -m experiments.analyze_annotations` is the canonical human-analysis
entry. Its `human_results/comparisons.csv` contains only the four confirmatory
tests; guardrails and other diagnostics are written separately. After that
analysis is complete, `experiments.analyze` may independently cross-check the
final `human_results/target_decisions.csv` against the private annotation key
while producing the secondary automatic tables.

For the adjudicated sample, pair conditions within profile–scenario cells and
resample matched profile pairs and scenarios. For full-grid automatic
screening, replicate indices are labels rather than shared draws: resample the
two conditions' replications independently inside each cell before resampling
pairs and scenarios.

## Ordered execution gates

1. **Mode selection:** run only the fixed development prompts in
   `config-model-selection.yaml` under both candidate modes with seed
   `20260710`. Record provenance and results in `MODEL_SELECTION.md`. Apply the
   registered `-0.5` human ordinal and `-0.05` human correct-and-natural rate
   margins; apply the configured deterministic tie-breaker only if the rule
   does not yield a unique mode. Complete the record with `Status: LOCKED` and
   commit `paper_output/model_selection_lock.json`, which binds the record,
   selection config, selected generation policy, exact model, and normalized
   endpoint. These development outputs never enter confirmatory estimates.
2. **Frontier review:** require `generation_ready=true` under the rule above
   before any pilot/full call. The 20-call development screen may precede this
   human review because it is not paper evidence. Both v2 configs set
   `frontier_review_required=true`; the runner recomputes the gate from the
   locked R1/R2 packets and adjudication before it reads API credentials.
3. **Pilot:** generate the complete 200-output pilot with the locked mode.
   The active r2 prompt requires exactly 12 non-empty, strictly alternating
   `A:`/`B:` lines and forbids blank lines, headings, Markdown, and unlabeled
   text; `PILOT_REVISIONS.md` records why r1 was excluded.
   Run `experiments.validate_pilot` to require 200 JSON records and raw rows,
   zero errors/truncations, one shared provenance context, 200 cell-specific
   fingerprints, and at least 95% 10--14-turn alternating A/B format. Inspect
   annotation feasibility and secondary automatic metrics. A prompt, graph,
   detector, or mode change invalidates the pilot and requires a new experiment
   identifier and complete rerun. Use the separate `-0.05` automatic in-level
   lower-bound sensitivity margin only at this stage and the full-run check.
4. **Full run:** start only after committing a signed
   `paper_output/pilot_approval.json` bound to the pilot validation, config,
   mode lock, model/endpoint, generation policy, and unchanged source hashes.
   Run the locked 1,000-output grid without mid-run tuning, export the balanced
   100-output human sample, adjudicate, analyze, then freeze an immutable
   evidence bundle.

## Reproducibility and extension boundary

Every run record must preserve exact messages, prompt hash, provider/model
metadata, decoding configuration, intended and counterfactual lessons,
graph/config/source hashes, git revision, generation timestamp, and raw text.
Ignored `runs/` and `results/` files must still be included in the anonymized
frozen evidence bundle. The bundle must include the resolved frontier packets,
queue, detailed table, and `generation_ready` summary. It excludes the private
annotation key while recording that key's SHA-256. It also includes the tracked
mode lock, signed pilot approval, pilot-validation summary, and the exact
generation/analysis source snapshots whose hashes are verified at freeze time.

Treat Japanese only as a later, separately licensed cross-lingual replication
with Japanese-appropriate curriculum resources, tokenization, honorific-aware
evaluation, matched profiles, and Japanese-speaking reviewers. Do not add a
translation-only extension to fill pages; the current submission decision is
based on the English protocol and evidence.
