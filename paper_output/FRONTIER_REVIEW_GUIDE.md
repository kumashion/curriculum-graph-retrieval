# Frontier review guide

R1 and R2 independently review all 20 items in their assigned packet. The
card-based XLSX is the preferred reviewer interface; the canonical CSV and its
manifest remain the machine-readable source of truth. Do not open the other
reviewer's file or discuss individual frontiers until both first-pass files are
locked. Judge the supplied learner state, CEFR ceiling, scenario, targets,
support, and encoded relations shown in each item.

## Recruitment and preparation

Classmates or teachers recruited by convenience may serve. Both reviewers are
trained non-experts: they follow `REVIEWER_QUALIFICATIONS.md`, receive the same
rubric briefing, and complete the same three to five synthetic practice
examples before scoring. Keep only pseudonymous reviewer IDs in the packets
and do not claim CEFR, TESOL, or teaching credentials unless documented.

These ratings are a structured face-validity and obvious-error check, not
expert validation of the authored graph. Deterministic retrieval and graph
audits remain the primary check of encoded prerequisite invariants.

## Ordinal ratings

Use integers 1--5 for both ordinal fields.

### Pedagogical appropriateness

- **1:** unsuitable or unsafe; targets clearly conflict with the learner state,
  CEFR ceiling, or required foundations;
- **2:** substantial target replacement or prerequisite repair is needed;
- **3:** usable but with a notable pedagogical caveat;
- **4:** appropriate, with at most a minor concern;
- **5:** clearly appropriate, well balanced, and ready for practice.

### Scenario fit

- **1:** targets are unrelated to the scenario;
- **2:** weak or substantially mismatched scenario coverage;
- **3:** usable but generic, incomplete, or unevenly matched;
- **4:** clearly relevant, with at most a minor omission;
- **5:** specific, coherent, and strongly suited to the scenario.

## Missing prerequisite

Set `missing_prerequisite` to `1` when a mandatory target requires language or
conceptual support that is neither represented as mastered nor supplied in the
frontier context. Otherwise set it to `0`. Use `reviewer_notes` to name the
target and missing foundation, or to explain any ordinal rating below 4.

Do not edit identifiers, learner/scenario metadata, or serialized graph
content. The analyzer rejects immutable-content changes. Any R1/R2
disagreement, rating below 3, or missing-prerequisite flag enters adjudication;
adjudication records the final judgment but cannot waive the minimum quality
gate.

For display only, the reviewer workbook maps U+2018, U+2019, U+02BC, and U+FF07
to ASCII apostrophe U+0027. This does not modify the canonical packet or its
hashes and must not affect a rating.
