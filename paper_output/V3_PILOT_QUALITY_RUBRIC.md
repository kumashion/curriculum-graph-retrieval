# v3 pilot content-quality gate

This is a development gate for pilot r3, fixed before any r3 call. It is not a
paper outcome, does not replace the two-reviewer full-study rubric, and does not
change any confirmatory analysis threshold.

## Scope and procedure

- Review all 160 persisted final dialogues after the machine bundle validation
  passes. Do not inspect raw reasoning.
- Inspect the scenario, CEFR ceiling, condition, and visible targets when
  present. This is target-interface quality assurance, not a blinded paper
  rating.
- Record one overall severity per dialogue: `none`, `low`, `medium`, or `high`.
  `medium` and `high` are material defects.
- Report results by condition, synthetic-state stratum, profile, scenario, and
  grammar-target family. Preserve representative filenames and reasons.

## Severity definitions

- `none`: coherent, idiomatic enough for its CEFR ceiling, stable roles, and no
  noticeable target-created phrasing.
- `low`: a local awkward phrase, brief but relevant side reference, natural
  central-topic repetition, minor ceiling risk, or other issue unlikely to
  reduce an ordinary reader's overall naturalness score by a full point.
- `medium`: noticeable target-driven repetition across unnecessary turns, an
  avoidable target-created detour, an unsupported premise, an incomplete target
  sentence, or a semantic/role/level defect that materially reduces quality.
- `high`: a clear prompt-quality blocker, such as pervasive drill-like target
  stuffing, incoherent roles or timeline, or a severe unsupported interaction.

Counts alone do not determine severity. Several inflected forms inside one
coherent, interactionally needed utterance are not automatically material.
Likewise, repeating a central scenario noun for reference or confirmation can
be natural. The issue is conspicuous use that exists to display the target rather
than advance the interaction.

## Approval thresholds

Pilot r3 content quality passes only if all of the following hold:

1. Neither condition has a `high` defect.
2. `graph_targets` has at most 8 material defects among 80 outputs (10%).
3. The material-rate difference `graph_targets - cefr_only` is at most 0.10.
4. Within every 10-dialogue profile/grammar stratum, `graph_targets` has at most
   2 material defects and no repeated failure pattern that independently merits
   a `high` classification.
5. No systematic role drift, third-speaker impersonation, target-created
   unsupported premise, or CEFR-ceiling failure remains.

The machine gates remain separate: 160/160 completed records, zero hard failure
or truncation, one provenance context, and at least 95% exact final format. A
machine pass cannot create pilot approval without a 160-dialogue quality
decision bound to the config, validation, and run-record manifest hashes.
