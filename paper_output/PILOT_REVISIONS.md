# Pilot revision history

## r1 - excluded after deterministic format futility

- experiment id: `english_personalization_v2_pilot`
- run revision: `1c1af44a40df8e44a3d63a3bac9f89de72d7732b`
- retained local paths: `runs/pilot-v2/` and `results/pilot-v2/`
- completed before stop: 114/200
- strict 10-14-line alternating A/B format: 100/114 (0.8772)
- non-adherent records: 14
- API hard failures, empty answers, non-stop finishes, or multi-attempt calls: 0

The registered pass threshold permits at most 10 format failures in 200
outputs. Once r1 had 14 failures, it could not pass even if every remaining
call were adherent. The coordinator therefore stopped the development pilot,
preserved every completed record without moving or deleting it, and excluded
r1 from approval and paper evidence. Violations occurred across all five
conditions, so the issue was the shared output contract rather than a
condition-specific treatment prompt.

## r2 - passed and approved complete-rerun revision

- experiment id: `english_personalization_v2_pilot_r2`
- run revision: `9a8f4971229b0e08fb16ae6402bfa45d0e3977b9`
- run directory: `runs/pilot-v2-r2/`
- results directory: `results/pilot-v2-r2/`
- generation model, endpoint, thinking mode, token budget, targets,
  conditions, scenarios, seed, and analysis thresholds: unchanged
- prompt change: replace "about 12 turns" with an explicit requirement for
  exactly 12 non-empty lines, starting with `A:` and alternating `A:`/`B:`;
  forbid blank lines, headings, numbering, bullets, Markdown, code fences,
  and unlabeled text

The r2 run started only from the clean committed revision containing this
record. Its run provenance supplies the exact revision and source hashes. It
passed the registered validator with 200/200 records, zero generation errors,
200 `stop` finishes, one shared provenance context, 200 coordinate-specific
fingerprints, and 200/200 records satisfying the broader 10--14-line
alternating format rule. Of these, 182/200 used exactly 12 lines; the paper
must therefore say that outputs were *instructed* to use exactly 12 lines, not
that every output did so.

The first long-running shell's monitoring pipe closed after its external
timeout, so successful record writes followed by progress-print `OSError`s
were temporarily counted as runner errors. A same-revision resume reused and
revalidated all 200 fingerprint-matched records without making API calls,
removed the instrumentation-only error file, and regenerated zero-error run
metadata before the independent pilot validator ran.

Automatic diagnostics showed no aggregate in-level sensitivity failure and
the expected directional separation for profile prompt versus CEFR only and
full KG versus wrong-profile KG. They also showed no automatic advantage for
full KG versus the explicit target list. These metrics remain secondary and
must not replace the registered blinded human outcomes. A deterministic
qualitative audit covering one output from every cell found no hard safety,
format, or label-leakage blocker, but noted concentrated cross-scenario
stuffing in the flat `profile_prompt` condition and isolated model errors.
These are preserved as treatment outcomes for the registered naturalness,
scenario-fit, level, and target-use ratings rather than tuned away after
inspection.

Study coordinator `SC1` approved the go/no-go decision at
`2026-07-10T17:17:45Z`. The tracked approval binds the following local
validation artifacts:

- pilot config SHA-256: `cae3a1af2e595c0ea715278184d8cf34e4aa9ddd0d11981c7de430852fdabd5e`
- pilot validation SHA-256: `4a735122b8d6be7dcd088a94af920d99c2096f017288f007596a43c29c097b4e`
- mode-selection lock SHA-256: `309bf1a2ac94e1a2eecf75a3ab43ceac5f4c2f0cd3e1470fb673da480db3c1ca`
