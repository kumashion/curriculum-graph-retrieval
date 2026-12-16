# Development model-mode selection record

Status: **LOCKED**

This development screen chose the generation mode. Its outputs are never part
of the confirmatory pilot/full estimates.

## Frozen inputs

| Field | Registered value |
|---|---|
| Config | `experiments/config-model-selection.yaml` |
| Experiment id | `deepseek_mode_selection_v1` |
| Seed | `20260710` |
| Prompt set | 10 fixed profile–scenario–condition prompts |
| Candidate modes | `thinking`, `nonthinking` |
| Human ordinal non-inferiority margin | `-0.5` points |
| Human correct-and-natural target-rate margin | `-0.05` rate units |
| Deterministic tie-breaker | `thinking` |
| Reviewer role/training | Development procedure in `REVIEWER_QUALIFICATIONS.md`; trained non-expert |
| Display normalization | Smart/full-width apostrophes to ASCII in the blinded UI only; raw output unchanged |

The `-0.05` value here applies to human correct-and-natural target realization.
It is independent of the later `-0.05` secondary automatic in-level
lower-bound sensitivity margin.

Run the fixed calls, export the blinded single-reviewer packet, and analyze the
completed packet in that order:

```powershell
python -m experiments.model_selection run
python -m experiments.model_selection export
python -m experiments.model_selection analyze
```

The clean-worktree runner captured and froze these fields before its first
request:

- git revision: `cb5c4926cd33bde8802c015f29d9003d0bb8783e`
- graph SHA-256: `56c9b2bbc3e0ed7cb02c44d13e9d0092974512c4552417d7dc2c541ee51503ee`
- mode-selection config SHA-256: `3a5ec9e7a56900ab847b96acefb7141f916994701798fea26d3d63c96ede331f`
- prompt source SHA-256: `b4159ae1b96baebca43540d8968abc24cd06b27a40e1c0d77f04df614d36f57d`; per-call prompt hashes remain in the ignored run records
- provider endpoint and exact model: `https://api.deepseek.com`, `deepseek-v4-pro`
- system fingerprint: `fp_9954b31ca7_prod0820_fp8_kvcache_20260402`
- run interval (UTC): `2026-07-10T12:37:19.008896Z` to `2026-07-10T12:40:16.968912Z`
- development reviewer: `DEV1`, a trained non-expert who used the frozen rubric and blinded workbook; no CEFR/TESOL credential is claimed

Commit `f8ca290` was made after these calls and normalizes smart/full-width
apostrophes only for automatic evaluation and the blinded display. It did not
change raw dialogues, provider request parameters, the prompt source, or the
human outcomes used here. The pilot/full evaluator intentionally includes that
normalization.

## Completion and quality check

| Check | Thinking | Nonthinking |
|---|---:|---:|
| Expected outputs | 10 | 10 |
| Completed outputs | 10 | 10 |
| Unrecovered failures | 0 | 0 |
| Provenance/fingerprint violations | 0 | 0 |
| Format violations | 0 | 0 |

A mode with an unrecovered generation or provenance failure is ineligible.
Format adherence is recorded as a diagnostic. Do not replace a failed prompt
or change decoding after seeing its output; correct the protocol, assign a new
experiment id, and rerun the complete screen.

## Human comparison

Report `thinking - nonthinking`, which is the direction used by the frozen
analyzer. Preserve individual ratings and target decisions with the record.

| Outcome | Thinking | Nonthinking | Thinking − nonthinking | Margin | Pass |
|---|---:|---:|---:|---:|:---:|
| Mean of four ordinal guardrails (1–5) | 4.600 | 4.475 | +0.125 | -0.5 | yes |
| Correct-and-natural target rate | 0.8182 | 0.7727 | +0.0455 | -0.05 | yes |
| Format-adherence rate (diagnostic) | 1.000 | 1.000 | 0.000 | n/a | n/a |

Choose `thinking` when both registered differences meet or exceed their
margins and neither mode has a hard failure. Choose `nonthinking` if either
difference falls below its margin. The configured `thinking` tie-breaker
therefore governs an exact boundary. This small development screen uses the
observed differences, not confirmatory inference; no threshold may be changed
after outputs are opened.

## Locked decision

- selected mode: **thinking**
- decision timestamp (UTC): `2026-07-10T14:55:44.198657Z`
- completed by: `SC1` (study coordinator pseudonym)
- tracked summary: `paper_output/model_selection_summary.json`, SHA-256 `e37a704da5477f867ad1fc54ff163c9c336712a29936df5a2937db6e972a2d9d`
- ignored local run summary: `results/dev-mode-selection/run_summary.json`, SHA-256 `263ff0de52e257ddc7f01781df58dc55a8c5cf1e9e1dd7c95a0842c2dd48de7f`
- ignored local analyzer summary: `results/dev-mode-selection/selection_summary.json`, SHA-256 `ccad60a4ce0feefffb7888f5b87ee33a7b9188c0e0d1011806ff83acca0966bb`
- ignored rated output packet: `results/dev-mode-selection/review/dev_outputs.csv`, SHA-256 `c68db5cd9171ce825bc01ccc5671a5f9d7a211f898a4dce355aee94859165474`
- ignored rated target packet: `results/dev-mode-selection/review/dev_targets.csv`, SHA-256 `9d8670dca7228937b9537c16d111895e4b91c8d231c04a558b42c8bf96a40608`
- decision rationale: all 20 calls stopped normally on the first attempt; thinking passed both registered non-inferiority margins and had higher observed ordinal quality and correct-and-natural target realization, so the registered rule selects thinking without invoking a boundary tie-break

The selected mode and its exact decoding configuration must be copied into the
pilot and full configs. Any later mode or decoding change invalidates the pilot
and requires a new experiment identifier.

The accompanying `model_selection_lock.json` hashes this final record and the
evaluated config. It also records the exact generator model and canonical API
endpoint; pilot/full calls are rejected if either environment value changes.
