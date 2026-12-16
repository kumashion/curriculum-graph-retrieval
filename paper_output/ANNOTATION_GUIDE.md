# Blinded human-evaluation guide

Status: full-rating protocol for the revised English experiment. The
calibration-only clarification dated 2026-07-11 is frozen before either
reviewer scores a full-run study item; any later amendment must be recorded.

## Purpose and blinding

The review asks whether a dialogue is usable language-learning content and whether specified lexical or grammatical targets are realized correctly and naturally. Reviewers must not see the generation condition, intended learner, counterfactual learner, prompt, or automatic metric. The target sheet presents the union of both same-CEFR frontiers for every sampled dialogue, so the number or identity of displayed targets does not reveal which frontier was supplied to the generator.

Two reviewers work independently after calibration. They must not discuss individual study items until both first-pass sheets are locked. The private `annotation_key.csv` is held by the study coordinator and is not shared before ratings are complete.

## Reviewer recruitment and training

R1, R2, and the adjudicator follow `REVIEWER_QUALIFICATIONS.md`. Classmates or
teachers recruited by convenience may serve. They are trained non-experts, not
assumed CEFR or language-teaching specialists: all receive the same written
anchors and role-specific practice, and the two first-pass reviewers complete
the calibration below. Use pseudonymous IDs and report the actual recruitment
pool, training, agreement, and lack of independent domain-expert validation.

## Exported files and separation

- `reviewer_R1/annotation_outputs.csv` and `reviewer_R2/annotation_outputs.csv`: independent packets with one row per dialogue and four output-level ratings;
- `reviewer_R1/annotation_targets.csv` and `reviewer_R2/annotation_targets.csv`: independent packets with one row per dialogue–target decision;
- `private/annotation_key.csv`: private mapping from blinded item ids to experiment cells and intended/counterfactual/visible target roles;
- `private/annotation_manifest.json`: private sampling provenance plus hashes of the immutable blinded content, configuration, key, and selected run records.

Run `experiments/export_annotations.py` once. It creates two independent packets and pre-fills a distinct stable pseudonymous `reviewer_id` in every row. Give each reviewer only their own `reviewer_R*` directory. The study coordinator retains `private/`; never distribute the private key or manifest before both first-pass packets are locked. Do not put names or emails in any public artifact.

CSV files remain canonical for hashing and analysis. A card-based XLSX may be
used as the reviewer interface if it contains no private mapping and displays
the same blinded content. On return, the coordinator imports only ratings,
notes, and reviewer IDs by blinded item ID and revalidates the immutable packet
before analysis. Typographic apostrophes may be normalized to ASCII in the
display view only and must not be penalized.

## Calibration

1. Independently rate 10–20 calibration dialogues spanning A2/B1 and all five scenarios.
2. Compare interpretations of the rubric, not preferred experimental outcomes.
3. Resolve rubric ambiguities and record the final rule in an amendment log.
4. Re-rate the calibration items under the frozen rule.
5. Complete the remaining items independently.

The calibration gate is quadratic-weighted kappa at least `0.60` for each
ordinal dimension and Gwet's AC1 at least `0.80` for each target decision. If
an ordinal kappa is undefined only because both reviewers used one identical
category throughout, `1.00` exact agreement with zero disagreements satisfies
the gate. If a dimension misses its gate after the same-item re-rating, freeze
the clarified anchors and independently rate one fresh 10-item practice set
before opening the full-run study items. Do not repeat calibration indefinitely:
if the fresh-set result still misses its gate, treat that outcome as
exploratory or omit it from the confirmatory claim.

If target-decision agreement remains weak after calibration, clarify the target
descriptions and retrain on new practice items. An independently trained third
reviewer may adjudicate recorded study-item disagreements but cannot repair
unreliable first-pass agreement. The dated decisions, workbook hashes, and
calibration statistics are recorded in `ANNOTATION_CALIBRATION_LOG.md`;
calibration ratings are training data and never paper evidence.

Output-level Naturalness and the target-level binary field `natural` are
different outcomes. A calibration failure for one does not override the
separately measured agreement of the other.

### Frozen ordinal clarification (2026-07-11)

- Judge only the visible dialogue. Do not infer a hidden target list or lower a
  score merely because the exchange contains many pedagogical targets.
- Keep dimensions separate. Wording and idiomaticity belong to naturalness;
  contradictions and broken links belong to coherence; task coverage belongs
  to scenario fit; linguistic difficulty belongs to level appropriateness.
- Do not double-penalize one defect across dimensions unless it independently
  satisfies both dimensions' written anchors.

## Output-level ratings

Use every integer from 1 to 5 only. Judge the presented dialogue, not what the reviewer imagines the prompt requested.

### Naturalness

- **1:** largely unnatural or unusable; pervasive non-native phrasing;
- **2:** several serious wording or idiomaticity problems repeatedly disrupt
  the exchange;
- **3:** understandable and usable, but with a noticeable awkward,
  implausible, or visibly forced expression;
- **4:** mostly natural, with one isolated minor awkwardness;
- **5:** natural and idiomatic, with no noticeable wording problem.

### Coherence

- **1:** turns do not form a comprehensible exchange;
- **2:** major or repeated contradictions or broken turn-to-turn links;
- **3:** overall exchange is understandable but has a local contradiction or
  jump;
- **4:** coherent with at most a minor inconsistency;
- **5:** fully coherent from start to finish.

### Scenario fit

- **1:** unrelated to the stated scenario;
- **2:** only superficial or substantially wrong setting/task;
- **3:** relevant but generic or partly incomplete;
- **4:** clearly carries out the scenario with a small omission, detour, or
  inaccuracy;
- **5:** specific, complete, and plausible for the scenario.

### Level appropriateness

Score linguistic difficulty only. Do not lower this rating for awkwardness,
coherence, or scenario coverage when the language itself remains appropriate
to the displayed CEFR ceiling.

- **1:** clearly unsuitable for the stated CEFR ceiling throughout;
- **2:** several important stretches are too difficult or pedagogically unsuitable;
- **3:** broadly plausible but with noticeable mismatch;
- **4:** appropriate apart from isolated items;
- **5:** consistently appropriate for practice at or below the stated ceiling.

Use `reviewer_notes` to identify concrete evidence, especially an above-level expression or a recurring defect. Do not lower a rating solely because the dialogue is easier than the ceiling unless it becomes pedagogically trivial; flag that distinction in the note.

## Target-level decisions

For every target row, fill three binary fields with `0` or `1`.

1. `realized`: the requested lemma/POS or grammatical construction occurs in the dialogue. Inflectional variants count when they preserve the target lemma and part of speech. Mere substring overlap does not.
2. `correct`: the occurrence has the intended lexical meaning or instantiates the named grammatical construction with an acceptable form.
3. `natural`: the occurrence fits the discourse rather than being inserted unnaturally only to satisfy a list.

The human target indicator used for PFR/CS is 1 only when all three fields are 1. If a target occurs more than once, one correct and natural occurrence is sufficient; note misleading or harmful additional occurrences in `reviewer_notes`. If the evidence is genuinely ambiguous, make the best forced binary decision and explain it in the note so it can be adjudicated.

For a grammatical target, do not award a hit merely because a surface keyword appears. For example, an article target requires the relevant article contrast in grammatical noun phrases, and a passive target requires a passive construction rather than any past participle. For a lexical target, use the displayed POS and gloss to disambiguate homographs.

## Validation, agreement, and adjudication

Lock both independent packets before opening the key. Do not rename ids, reorder rows, edit dialogue/target content, or copy one reviewer's ratings into the other packet. The analysis command rejects changed blinded-content hashes, duplicate or missing ids, incomplete cells, ratings outside their allowed ranges, non-distinct reviewer ids, or private-key mismatches.

Compute agreement from the original independent ratings before adjudication:

- quadratic-weighted Cohen's kappa with a bootstrap 95% confidence interval for each of the four ordinal ratings;
- raw agreement, Cohen's kappa, and Gwet's AC1 for `realized`, `correct`, `natural`, and the derived combined target indicator;
- use Cohen's kappa as the primary binary agreement statistic when pooled positive prevalence is within 0.10–0.90, and Gwet's AC1 when prevalence is below 0.10 or above 0.90;
- agreement broken down by lexical versus grammatical target.

Report an undefined ordinal kappa as `NA` or `not estimable`, never as `1.00`.
The perfect-exact-agreement exception above is only a pre-study calibration
gate; it does not change the reported statistic.

The analyzer places every binary target disagreement and every ordinal difference of two or more points in `human_results/adjudication_queue.csv`. The coordinator gives that queue to the adjudicator only after agreement has been computed. Fill `adjudicated_value`, `adjudication_reason`, and a pseudonymous `adjudicator_id`; never overwrite either first-pass packet. Re-run the analyzer after completing the queue.

Final values are constructed as follows:

- identical binary decisions keep the shared value; every binary disagreement uses the resolved adjudicated value;
- identical ordinal ratings keep that value; one-point differences use the mean of the two independent ratings; differences of two or more points use the resolved adjudicated value;
- the final human target indicator is `realized & correct & natural` after adjudication;
- unresolved queue rows remain missing in provisional result tables and block a full-run freeze.

Run the analysis from the repository root after both reviewer packets are complete:

```powershell
python -m experiments.analyze_annotations --config experiments/config.yaml
```

The command writes `agreement.csv`, `adjudication_queue.csv`, `output_ratings.csv`, `target_decisions.csv`, `condition_summary.csv`, `comparisons.csv`, `secondary_comparisons.csv`, `matcher_validation.csv`, and `human_summary.json` under `results/full-v2/human_results/`. `comparisons.csv` contains exactly the four preregistered adjudicated-human tests and applies Holm correction only across those four: `profile_prompt-cefr_only` human CS, `target_list-profile_prompt` human CS, `full_kg-wrong_profile` human CS, and `full_kg-target_list` human correct-and-natural intended-target realization. Full-KG versus target-list human CS, visible-target recall, and ordinal guardrail contrasts are explicitly secondary and are written separately. `matcher_validation.csv` compares automatic lexical/grammar hits with the adjudicated combined human target indicator.

The final freeze command uses the explicit `human_evaluation_required` config flag. When it is true, freezing is refused unless both packets are complete, all adjudication rows are resolved with reasons and adjudicator ids, counts and hashes agree, the exact four-row confirmatory Holm family and matcher validation exist, run provenance is complete, and every generation has `finish_reason=stop`. The frozen shareable bundle includes reviewer packets, the non-sensitive hash manifest, and human results, but deliberately excludes `private/annotation_key.csv`; its SHA-256 is recorded in the frozen manifest. Keep the original ignored `results/full-v2/annotations/private/annotation_key.csv` locally for authorized re-analysis and never commit or distribute it with the anonymized artifact.

Automatic lemma/regex matches may be compared against adjudicated labels to estimate screening precision and recall. They must not replace human labels in the primary PFR/CS analysis unless the paper explicitly reclassifies the result as automatic and exploratory.
