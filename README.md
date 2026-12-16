# Prerequisite-Aware Curriculum-Graph Retrieval for Personalized Language Practice

Code, data, prompts, generated dialogues and human ratings for the paper:

> Shuangding Xiong, Siyuan Kan, Jiawen Xu, and Yves Lepage. 2026.
> Prerequisite-Aware Curriculum-Graph Retrieval for Personalized Language
> Practice. In *Proceedings of the Third International Workshop on
> Retrieval-Augmented Generation Enabled by Knowledge Graphs (RAGE-KG 2026)*,
> CEUR Workshop Proceedings, Vol. 4312, pp. 1–8.
> <https://doi.org/10.83095/ceurws_04312_001>

For each learner profile and lesson scenario, a selector picks two lexical
targets and one grammar target from a CEFR-graded curriculum graph, skipping any
target whose transitive prerequisites the learner has not mastered. A dialogue
generator then receives either the CEFR level and scenario only (`cefr_only`)
or also the three selected targets (`graph_targets`). The study uses eight
synthetic profiles in four same-level pairs (a regular pair and a
prerequisite-gap pair at each of A2 and B1), ten scenarios, two conditions and
five replicates per cell: 800 dialogues in total.

## Contents

| Paper item | Location |
|---|---|
| Curriculum graph: 9,847 lexical, 47 grammar and 5 scenario nodes; 9,675 edges | `data/graph.json`, RDF export `data/graph.ttl` |
| The 47 grammar nodes and their 57 prerequisite edges | `data/grammar_constructions.json` (field `prerequisites`) |
| CEFR lexicon | `data/cefr_lexicon.json` |
| Ten lesson scenarios and their lexical links | `data/v3_scenarios.json` |
| Eight synthetic learner profiles | `learner/profiles_v3.py` |
| Graph selector and the prerequisite-unaware (flat) ranker | `retrieval/frontier_v3.py` |
| Generation prompts | `generation/prompts_v3.py` |
| Generation settings | `experiments/config-v3.yaml` |
| Evidence for every reported number | `results/frozen/english_personalization_v3/` |
| Protocols, rubrics and decision records | `paper_output/` |

Inside the frozen bundle `results/frozen/english_personalization_v3/`:

| Item | Path |
|---|---|
| Selector audit over the 80 profile–scenario cells | `selector_audit/` |
| Blinded selector review: 40 comparisons, two reviewers | `selector_review/` (`detail.json` holds the unblinded ratings) |
| 800 run records: exact prompt messages, selected targets, the paired profile's targets, dialogue, automatic metrics, provenance | `runs/*.json` |
| Automatic analysis of all 800 dialogues | `results/raw.csv`, `results/condition_summary.csv`, `results/automatic_comparisons.csv`, `results/v3_summary.json` |
| Reviewers' rating files for the 80-dialogue sample | `results/plain_dialogue_review/` |
| Per-dialogue human outcomes, agreement, confirmatory comparisons | `results/human_results/` |
| Code and data used for the runs, and SHA-256 hashes of every file | `source_snapshot/`, `MANIFEST.json` |

## Setup

You need Python 3.11 or 3.12 and git. Run everything from the root of a git
clone, because several scripts record the current git revision. If you
downloaded an archive instead (GitHub's "Download ZIP"), make the unpacked
folder a repository first:

```bash
git init
git add -A
git commit -m "release snapshot"
```

Then install the exact package versions of the original run and run the tests:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
python -m pytest -q
```

The tests take a few minutes. `requirements-lock.txt` pins every package to
the version that produced the paper's results, including spaCy 3.8.14 and the
`en_core_web_sm` 3.8.0 model, so no separate model download is needed.
`requirements.txt` gives version ranges instead. It is fine for new work, but
newer spaCy versions can change the recomputed automatic metrics (with spaCy
3.8.21, the lexical metrics of one of the 800 dialogues change), and
`experiments.reanalyze_frozen_v3` then fails.

## Reproduce the reported results (no API calls)

### Verify the frozen evidence

```bash
python -m experiments.freeze_v3_round2 --verify results/frozen/english_personalization_v3
```

The verifier checks every file in the bundle against the SHA-256 hashes in
`MANIFEST.json`. It re-parses both reviewers' rating files, recomputes
inter-rater agreement and the adjudication queue, and reruns the
10,000-resample crossed bootstrap for the two confirmatory comparisons. Their
values are in `results/human_results/confirmatory_comparisons.csv`:

| `graph_targets` − `cefr_only` (40 pair–scenario units) | Mean difference | 95% CI |
|---|---|---|
| Paired-profile target selectivity | 0.733 | [0.558, 0.917] |
| Naturalness, 1–5 | −0.113 | [−0.363, 0.150] |

### Rebuild the selector audit

The audit is deterministic and does not call a model. It writes to
`results/v3-selector-audit/`:

```bash
python -m experiments.audit_v3_selectors
python -c "import json,sys; a,b=[json.load(open(p,encoding='utf-8')) for p in sys.argv[1:]]; print('identical' if a==b else 'different')" results/v3-selector-audit/audit.json results/frozen/english_personalization_v3/selector_audit/audit.json
```

### Rebuild the prompts

The released code rebuilds the exact messages stored in all 800 run records.
From the repository root:

```bash
python -c "import glob,json; from generation.generate_v3 import expected_v3_messages as m; r=[json.load(open(p,encoding='utf-8')) for p in glob.glob('results/frozen/english_personalization_v3/runs/*.json')]; print(sum(m(x['profile'],x['scenario'],x['condition'])[0]!=x['messages'] for x in r), 'of', len(r), 'prompts differ')"
```

### Recompute the automatic analysis

```bash
python -m experiments.reanalyze_frozen_v3
```

The script copies the 800 frozen run records into `runs/v3-full/` and their
raw table and run metadata into `results/v3-full/`, then reruns
`experiments.analyze_v3`, which first
re-validates every run record, recomputing its automatic metrics from the
dialogue. It then checks that the recomputed tables match the frozen ones. It
never modifies the frozen bundle. It stops if those working directories
already exist, removes them again if the analysis fails, and warns if the
installed spaCy, thinc, numpy or blis versions differ from
`requirements-lock.txt`.

### Redraw the paired-profile selectivity figure

```bash
python paper_output/plot_v3_main_figure.py
```

The figure is written to `paper_output/figures/`.

## Generate new dialogues (API calls)

Copy `.env.example` to `.env` and add your API key. The paper used
`deepseek-v4-pro` through the DeepSeek API; any OpenAI-compatible endpoint
works.

Note that `generation/generate.py` reads two files: first a `.env` in the
folder that contains the repository, then the repository's own `.env`. Neither
overrides a variable that is already set, so your shell environment comes
first and the parent folder's file beats the repository's. Make sure no `.env`
in the parent folder sets `OPENAI_BASE_URL`, `OPENAI_API_KEY` or
`GENERATOR_MODEL`; otherwise a key meant for one provider can be sent to
another.

The runners that produced the 800 dialogues (`experiments.run_v3_round2` and
`experiments.run_v3`) enforce the original study's gates: a clean worktree,
protocol locks, and pilot and review files from the original study that are
not part of this release. They are kept for provenance. For new runs, call the
generation functions directly, from the repository root (for example in an
interactive `python` session):

```python
from pathlib import Path

import yaml

from generation.generate_v3 import expected_v3_messages, generate_one_v3

# The exact prompt for one cell, without an API call
messages, lesson, paired_lesson, visible_lesson, paired_profile, level = expected_v3_messages(
    "V3_A2_OA", "ordering at a cafe", "graph_targets"
)
print(messages[1]["content"])
print([target["id"] for target in lesson["targets"]])

# One dialogue with the paper's generation settings (calls the API)
with open("experiments/config-v3.yaml", encoding="utf-8") as handle:
    settings = yaml.safe_load(handle)["generation"]
generate_one_v3(
    profile="V3_A2_OA",
    scenario="ordering at a cafe",
    condition="graph_targets",
    index=0,
    out_dir=Path("runs/demo"),
    generation_config=settings,
)
```

Regenerated text will not match the released dialogues: the model was sampled
in thinking mode on 2026-07-12, and the provider may have changed it since. To
reproduce the reported numbers, start from the released run records.

## Using other learner profiles

A profile is a target CEFR level, a mastery value in [0, 1] for each node ID in
`data/graph.json` (`beliefs`), and a set of weak nodes (`weak_nodes`). With the
constants in `retrieval/frontier_v3.py`:

- candidates are nouns, verbs, adjectives, adverbs and grammar nodes at or
  below the target level, with mastery between 0.15 and 0.65;
- both selectors share one ranking: weak nodes first, then lower mastery, then
  higher word frequency (`retrieval.frontier.score_key`);
- the graph selector drops any candidate whose transitive prerequisite closure
  contains a node with mastery below 0.70;
- the first two scenario-linked lexical candidates and the first grammar
  candidate become the targets.

The synthetic profiles start from a shared surface (mastery 0.9 below the
target level, 0.8 at it, 0.05 above it) and set declared weaknesses to 0.25.
`retrieve_v3_frontier` and `build_v3_lessons` look profiles up by ID in
`learner.profiles_v3.V3_PROFILES`, and `build_v3_lessons` expects every profile
to have a matched partner (`V3_COUNTERFACTUAL_PAIR`), because paired-profile
selectivity scores a dialogue against the partner's targets. To use profiles
estimated from learner data, map the estimates onto the graph's node IDs and
register them in `learner/profiles_v3.py`, or adapt the lookup.

## Notes on this release

- This repository is a cleaned copy of the development repository. Every file
  in `source_snapshot/` is byte-identical to the file at the same path here.
  Git revisions recorded in run metadata refer to the development history,
  which is not public.
- Changes made for this release:
  - `experiments/reanalyze_frozen_v3.py` is new.
  - `requirements-lock.txt` is new: it pins the package versions of the
    original run.
  - `tests/test_v3_review_markdown.py` builds its absolute-path example for the
    platform running the tests, so the test no longer assumes Windows.
  - The RDF namespace in `kg/export_rdf.py`, `data/graph.ttl` and
    `data/queries.sparql` now points to this repository.
  - In the frozen bundle, `results/run_metadata.json` recorded `config_path` as
    an absolute path on the machine that ran the experiment; it now reads
    `experiments/config-v3.yaml`. The hashes that cover this file (in
    `MANIFEST.json` and `results/runtime_cache_duplicate_audit.json`) and the
    manifest entry for that audit file were updated to match. Nothing else in
    the bundle was changed.
- Files are stored byte for byte (`.gitattributes`), including their original
  mix of LF and CRLF line endings, because recorded SHA-256 hashes depend on
  them. Keep it that way if you edit files that the hash checks cover.
- The code includes modules from an earlier protocol iteration (v2: four
  profiles, five generation conditions) that the v3 pipeline reuses, together
  with their configs and protocol documents. The v2 results are not part of the
  paper and are not included.
- Reviewer packets were blinded. As recorded in the bundle's `MANIFEST.json`,
  the A/B keys are not included; the unblinded per-item results are in
  `selector_review/detail.json` and `results/human_results/human_outcomes.csv`.
- Raw model reasoning was not stored. Run records keep only its length and
  SHA-256 hash.

## Licence

Code: MIT (`LICENSE`). Data created for this study: CC BY 4.0. The lexical
data files (`data/cefr_lexicon.json`, `data/graph.json`, `data/graph.ttl`)
adapt CEFR-J, Octanove and `wordfreq` data and are distributed under
CC BY-SA 4.0, with the CEFR-J terms also applying. `DATA_LICENSE.md` has the
details and the citations these sources ask for.

## Citation

```bibtex
@inproceedings{xiong2026prerequisite,
  author    = {Shuangding Xiong and Siyuan Kan and Jiawen Xu and Yves Lepage},
  title     = {Prerequisite-Aware Curriculum-Graph Retrieval for Personalized Language Practice},
  booktitle = {Proceedings of the Third International Workshop on Retrieval-Augmented Generation Enabled by Knowledge Graphs (RAGE-KG 2026)},
  series    = {CEUR Workshop Proceedings},
  volume    = {4312},
  pages     = {1--8},
  publisher = {CEUR-WS.org},
  year      = {2026},
  doi       = {10.83095/ceurws_04312_001},
  url       = {https://ceur-ws.org/Vol-4312/short7.pdf}
}
```
