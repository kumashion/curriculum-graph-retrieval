# Reviewer recruitment, training, and disclosure

Status: pre-rating protocol. Freeze these requirements before any scored
development, frontier, or full-run packet is returned.

The study does not require or claim professional language-teaching, CEFR,
TESOL, or applied-linguistics credentials. Available reviewers may be
classmates or teachers recruited by convenience. They are described as
**trained reviewers** or **trained non-expert reviewers**, never as experts
unless a documented qualification actually exists.

## Common eligibility and preparation

Every reviewer must:

- be comfortable reading the English material and following the written
  rating anchors;
- complete the role-specific briefing and practice exercise before scoring;
- work independently and remain blind to generation conditions and private
  keys;
- use a pseudonymous reviewer ID and record reasons where the rubric requires;
- avoid discussing individual study items until first-pass packets are locked.

Do not infer a CEFR proficiency level from being a student, teacher, native
speaker, or frequent English user. Report only facts the reviewer actually
provides.

## Role-specific procedure

### Development mode-selection reviewer

One classmate or teacher may complete the development-only packet after a
short orientation and two or three practice judgments. This reviewer chooses
between generation modes; their ratings are not paper evidence.

### Frontier R1 and R2

Two distinct classmates or teachers independently read the same frontier
guide and complete three to five synthetic practice examples that are not part
of the 20 scored frontiers. Their ratings are a structured face-validity and
obvious-error check. They do **not** constitute expert validation of authored
prerequisite, scenario-link, or pedagogical relations. Deterministic graph and
retrieval audits remain the primary check of encoded invariants.

If a reviewer cannot apply the missing-prerequisite rule after the practice
exercise, pause scoring, clarify the rubric, and repeat practice. Do not change
the substantive rule after scored packets are opened.

### Full-run R1 and R2

Two distinct classmates or teachers complete the 10--20-item calibration in
`ANNOTATION_GUIDE.md`, then independently rate the blinded sample. Agreement
thresholds, not an assumed credential, determine whether the rubric was
applied consistently. If agreement remains below the registered threshold
after retraining, the affected outcome must be treated as exploratory or
omitted from the confirmatory claim.

### Adjudicator

The adjudicator is a third classmate or teacher who did not provide either
first-pass rating for the disputed item. They receive the same written guide
and practice exercise, remain blind where possible, and record a reason for
every decision. Adjudication resolves recorded disagreements; it does not turn
the review into expert validation.

## Records and paper disclosure

The study coordinator keeps a private local log of pseudonymous reviewer ID,
role, broad status such as university student or teacher, self-described
English-use background, training completed, calibration date, and conflicts of
interest. Do not commit names, emails, or other personal data.

The paper reports the actual recruitment pool, that reviewers were trained
non-experts, the calibration procedure, agreement statistics, and the absence
of independent domain-expert validation. It must not claim C1/C2, CEFR
familiarity, teaching experience, or specialist credentials unless those facts
are documented.

Spreadsheet workbooks are a reviewer interface only. Canonical CSV packets,
private keys, and hash manifests remain the machine-readable source of truth.
The coordinator imports only ratings, notes, and pseudonymous IDs by blinded
item ID, then revalidates immutable content before unblinding or analysis.
