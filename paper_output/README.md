# Protocol documents and decision records

The scripts read several of these files by path, so the directory keeps its
original name.

## v3 study (reported in the paper)

| File | Content |
|---|---|
| `V3_DEVELOPMENT.md` | Development revisions of the v3 prompt; these calls are excluded from all estimates |
| `V3_PILOT.md`, `V3_PILOT_QUALITY_RUBRIC.md` | Pilot run and its quality rubric |
| `V3_SELECTOR_REVIEW_GUIDE.md`, `V3_SELECTOR_REVIEW_RUBRIC.md` | Reviewer guide and rubric for the blinded selector comparison |
| `V3_DIALOGUE_REVIEW_RUBRIC.md` | Rubric for the human dialogue ratings |
| `v3_protocol_lock.json`, `v3_pilot_approval.json`, `v3_pilot_quality_decision.json`, `v3_pilot_r2_quality_decision.json` | Locked protocol and pilot decisions |
| `v3_selector_calibration_round1_diagnostic.json` | Round-1 selector review, kept as a rubric-development diagnostic only |
| `MODEL_SELECTION.md`, `model_selection_lock.json`, `model_selection_summary.json` | Choice of the generator's thinking mode |
| `plot_v3_main_figure.py` | Redraws the paired-profile selectivity figure from the frozen results |

## Shared with the earlier v2 protocol

The v3 pipeline reuses analysis code from an earlier protocol iteration (v2:
four profiles, five generation conditions). Its documents and locks are kept
because that code and its tests read them: `EXPERIMENT_PROTOCOL.md`,
`ANNOTATION_GUIDE.md`, `ANNOTATION_CALIBRATION_LOG.md`,
`FRONTIER_REVIEW_GUIDE.md`, `PILOT_REVISIONS.md`, `REVIEWER_QUALIFICATIONS.md`,
`human_guardrail_role_lock.json`, `pilot_approval.json` and the `*.example.json`
templates. The v2 results are not part of the paper.
