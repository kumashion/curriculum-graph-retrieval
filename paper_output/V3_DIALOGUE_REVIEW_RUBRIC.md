# FrontierRAG v3 Dialogue Review Rubric

Version: `v3-dialogue-review-2`

This rubric governs the confirmatory independent blinded review of 80 v3
dialogues. R1 and R2 use this same frozen document. No practice test,
calibration meeting, consensus exercise, or discussion of study items is
required. Reviewers work independently until both completed files have been
returned.

## What is shown

For each item, the review app shows one dialogue, its scenario, a CEFR ceiling,
and six possible lexical or grammatical targets. The six targets are the union
of two hidden same-CEFR learner frontiers. Their order and presence do not reveal
which generation condition produced the dialogue.

Judge only the material shown in the app. Do not try to infer the hidden
condition, learner profile, intended target set, or expected result. Keep the
four dialogue dimensions separate and do not penalize one defect twice unless
it independently affects both dimensions.

## Dialogue ratings

Use one integer from 1 to 5 for every dimension.

### Naturalness

- **1:** largely unnatural or unusable; pervasive non-native phrasing.
- **2:** several serious wording or idiomaticity problems disrupt the exchange.
- **3:** understandable and usable, but noticeably awkward, implausible, or forced.
- **4:** mostly natural, with at most one isolated minor awkwardness.
- **5:** natural and idiomatic, with no noticeable wording problem.

### Coherence

- **1:** the turns do not form a comprehensible exchange.
- **2:** major or repeated contradictions or broken turn-to-turn links.
- **3:** understandable overall, but with a noticeable local contradiction or jump.
- **4:** coherent, with at most a minor inconsistency.
- **5:** fully coherent from start to finish.

### Scenario fit

- **1:** unrelated to the stated scenario.
- **2:** only superficial relevance or a substantially wrong setting or task.
- **3:** relevant but generic or partly incomplete.
- **4:** clearly carries out the scenario with a small omission, detour, or inaccuracy.
- **5:** specific, complete, and plausible for the scenario.

### Level appropriateness

Score linguistic difficulty relative to the displayed CEFR ceiling. Language at
or below the ceiling is allowed. Do not lower this rating for awkwardness,
coherence, or scenario coverage when the linguistic difficulty itself remains
appropriate.

- **1:** clearly unsuitable for the CEFR ceiling throughout.
- **2:** several important stretches are too difficult or pedagogically unsuitable.
- **3:** broadly plausible, but with a noticeable level mismatch.
- **4:** appropriate apart from isolated items.
- **5:** consistently appropriate for practice at or below the ceiling.

## Target decisions

For every displayed target, answer all three questions with Yes (`1`) or No
(`0`).

- **Realized:** The requested lexical lemma and part of speech, or the named
  grammatical construction, occurs in the dialogue. Inflectional variants count
  when they preserve the lemma and part of speech; substring overlap does not.
- **Correct:** The occurrence has the intended lexical meaning or instantiates
  the grammatical construction with an acceptable form.
- **Natural:** The occurrence fits the discourse rather than appearing forced
  solely to satisfy a target list.

If a target is not realized, mark Correct and Natural as No. For a grammatical
target, require the construction itself rather than a related keyword or past
participle. For a lexical target, use the displayed part of speech and gloss to
disambiguate homographs. If a target occurs more than once, one correct and
natural occurrence is sufficient; use the optional note to flag any misleading
or harmful additional occurrence.

## Independence and file handling

- Complete the assigned R1 or R2 packet without consulting the other reviewer.
- Do not discuss individual study items until both completed JSON files are locked.
- Do not edit item text, IDs, target descriptions, packet files, or their order.
- Notes are optional, but useful when a judgment is genuinely ambiguous.
- Before exporting the completed JSON, attest in the app that this exact rubric
  version and SHA-256 were read.

The study coordinator retains the private condition/profile mapping. Reviewers
must not receive it before both independent reviews are complete.
