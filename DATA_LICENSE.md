# Data licence

The code in this repository is released under the MIT License (`LICENSE`).
The data that the authors created for this study are released under the
Creative Commons Attribution 4.0 International licence
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). This includes:

- the 47 grammar constructions and their 57 prerequisite edges in
  `data/grammar_constructions.json`, authored for this study (their CEFR levels
  were informed by the English Grammar Profile and the CEFR-J Grammar Profile
  20180315);
- the scenario overlay `data/v3_scenarios.json` and the synthetic learner
  profiles defined in `learner/profiles_v3.py`;
- the prompts, the 800 generated dialogues, the selector audit and review, the
  human ratings and the analysis outputs under `results/frozen/` (the
  `source_snapshot/` there holds copies of the code, which stay under MIT, and
  copies of the third-party-derived files listed below);
- the protocol documents and decision records under `paper_output/`.

## Third-party data

The lexical part of the curriculum graph is derived from the third-party data
below. The Octanove profile and the `wordfreq` data are licensed under
CC BY-SA 4.0, whose ShareAlike terms cover adaptations, so the files that
contain this lexical data are distributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) rather than
CC BY 4.0: `data/cefr_lexicon.json`, `data/graph.json`, `data/graph.ttl`, and
the copies of `cefr_lexicon.json` and `graph.json` under
`results/frozen/english_personalization_v3/source_snapshot/data/`. The entries
derived from CEFR-J also remain subject to the CEFR-J terms. The grammar
constructions inside `data/graph.json` are also available on their own under
CC BY 4.0, in `data/grammar_constructions.json`.

| Source | Used for | Terms |
|---|---|---|
| CEFR-J Vocabulary Profile v1.5, © Tono Laboratory, Tokyo University of Foreign Studies | A1–B2 lemmas, parts of speech and levels | Free for research, education and commercial use with proper citation; modified word lists are allowed if the list is cited ([cefr-j.org](https://www.cefr-j.org/download.html)) |
| Octanove Vocabulary Profile C1/C2 v1.0, Octanove Labs | C1–C2 lemmas, parts of speech and levels | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `wordfreq` 3.1.1 data files | Zipf frequencies stored on lexical nodes | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

Both vocabulary profiles were taken from the Open Language Profiles repository
(<https://github.com/openlanguageprofiles/olp-en-cefrj>). If you reuse these
files, cite the sources below and share adaptations under CC BY-SA 4.0.

### Citing the sources

- The CEFR-J Wordlist Version 1.5. Compiled by Yukio Tono, Tokyo University of
  Foreign Studies. Retrieved from http://www.cefr-j.org/download.html on
  1/20/2020. (This is the reference given by Open Language Profiles, whose copy
  we used.)
- The CEFR-J Grammar Profile Version 20180315. Retrieved from
  http://www.cefr-j.org/download.html on 1/20/2020. (Consulted for the levels
  of the grammar constructions; not redistributed here.)
- Octanove Vocabulary Profile C1/C2, version 1.0. Octanove Labs. Distributed by
  Open Language Profiles, <https://github.com/openlanguageprofiles/olp-en-cefrj>.
- Robyn Speer. (2022). rspeer/wordfreq: v3.0 (v3.0.2). Zenodo.
  <https://doi.org/10.5281/zenodo.7199437>. The `wordfreq` data in turn derive
  from sources listed in its README, including Google Books Ngrams,
  OpenSubtitles 2018, SUBTLEX and Wikipedia.

## Generated text and ratings

The dialogues were generated with DeepSeek V4 Pro (`deepseek-v4-pro`) through
the DeepSeek API and are included as experimental data. The human ratings are
pseudonymous: reviewers appear only as R1 and R2.
