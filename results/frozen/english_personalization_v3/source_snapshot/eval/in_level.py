"""CEFR in-level metrics with explicit uncertainty for lexicon OOV tokens."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import spacy
from wordfreq import zipf_frequency

from eval.text import normalize_evaluation_text


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEXICON = ROOT / "data" / "cefr_lexicon.json"
ORDER = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}
FREQ_THRESHOLD = 3.0
SPEAKER_LABEL_RE = re.compile(r"(?m)^\s*[A-Z]\s*:\s*")


@lru_cache(maxsize=1)
def nlp():
    return spacy.load("en_core_web_sm")


def load_lexicon(path: str | Path = DEFAULT_LEXICON) -> list[dict[str, str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lexicon_indexes(
    lexicon: str | Path | Iterable[dict[str, str]] = DEFAULT_LEXICON,
) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    rows = load_lexicon(lexicon) if isinstance(lexicon, (str, Path)) else list(lexicon)
    by_lemma_pos: dict[tuple[str, str], str] = {}
    by_lemma: dict[str, str] = {}
    for row in rows:
        level = row["cefr"]
        if level not in ORDER:
            continue
        lemma = row["lemma"].lower()
        pos = row["pos"]
        key = (lemma, pos)
        old = by_lemma_pos.get(key)
        if old is None or ORDER[level] < ORDER[old]:
            by_lemma_pos[key] = level
        old_lemma = by_lemma.get(lemma)
        if old_lemma is None or ORDER[level] < ORDER[old_lemma]:
            by_lemma[lemma] = level
    return by_lemma_pos, by_lemma


def content_lemmas(text: str) -> list[tuple[str, str]]:
    text = normalize_evaluation_text(text)
    text = SPEAKER_LABEL_RE.sub("", text)
    rows = []
    for token in nlp()(text):
        if token.pos_ in CONTENT_POS and token.lemma_.strip():
            rows.append((token.lemma_.lower(), token.pos_))
    return rows


def in_level_counts(
    text: str,
    target_cefr: str,
    cefr_lexicon: str | Path | Iterable[dict[str, str]] = DEFAULT_LEXICON,
    freq_threshold: float = FREQ_THRESHOLD,
) -> dict[str, float | int]:
    by_lemma_pos, by_lemma = lexicon_indexes(cefr_lexicon)
    in_level_strict_count = 0
    above_level_strict_count = 0
    in_level_freq_count = 0
    above_level_freq_count = 0
    oov = 0
    oov_items = []
    for lemma, pos in content_lemmas(text):
        level = by_lemma_pos.get((lemma, pos), by_lemma.get(lemma))
        if level is None:
            oov += 1
            zipf = zipf_frequency(lemma, "en")
            classification = "above_level" if zipf < freq_threshold else "in_level"
            if classification == "above_level":
                above_level_freq_count += 1
            else:
                in_level_freq_count += 1
            oov_items.append(
                {
                    "lemma": lemma,
                    "pos": pos,
                    "zipf": zipf,
                    "classification": classification,
                }
            )
        else:
            if ORDER[level] <= ORDER[target_cefr]:
                in_level_strict_count += 1
                in_level_freq_count += 1
            else:
                above_level_strict_count += 1
                above_level_freq_count += 1
    strict_denominator = in_level_strict_count + above_level_strict_count
    freq_denominator = in_level_freq_count + above_level_freq_count
    total_content = strict_denominator + oov

    # These bounds deliberately use *all* content tokens as the denominator.
    # ``in_level_strict`` is retained for backwards compatibility, but is a
    # known-token rate and therefore is not an OOV-aware lower bound.
    if total_content:
        in_level_oov_as_above_lower_bound = in_level_strict_count / total_content
        in_level_oov_as_in_level_upper_bound = (
            in_level_strict_count + oov
        ) / total_content
        above_level_oov_as_in_level_lower_bound = (
            above_level_strict_count / total_content
        )
        above_level_oov_as_above_upper_bound = (
            above_level_strict_count + oov
        ) / total_content
    else:
        in_level_oov_as_above_lower_bound = 0.0
        in_level_oov_as_in_level_upper_bound = 0.0
        above_level_oov_as_in_level_lower_bound = 0.0
        above_level_oov_as_above_upper_bound = 0.0

    return {
        "in_level": in_level_strict_count,
        "above_level": above_level_strict_count,
        "oov": oov,
        "known": strict_denominator,
        "total_content": total_content,
        "in_level_strict_count": in_level_strict_count,
        "above_level_strict_count": above_level_strict_count,
        "in_level_freqbackstop_count": in_level_freq_count,
        "above_level_freqbackstop_count": above_level_freq_count,
        "in_level_strict": in_level_strict_count / strict_denominator
        if strict_denominator
        else 0.0,
        "in_level_freqbackstop": in_level_freq_count / freq_denominator
        if freq_denominator
        else 0.0,
        "in_level_rate": in_level_freq_count / freq_denominator if freq_denominator else 0.0,
        "oov_rate": oov / total_content if total_content else 0.0,
        # Concise names for tables/aggregation.
        "in_level_rate_lower_bound": in_level_oov_as_above_lower_bound,
        "in_level_rate_upper_bound": in_level_oov_as_in_level_upper_bound,
        "above_level_violation_rate_lower_bound": above_level_oov_as_in_level_lower_bound,
        "above_level_violation_rate_upper_bound": above_level_oov_as_above_upper_bound,
        # Scenario-explicit aliases make the treatment of OOV tokens auditable.
        "in_level_rate_oov_as_above_lower_bound": in_level_oov_as_above_lower_bound,
        "in_level_rate_oov_as_in_level_upper_bound": in_level_oov_as_in_level_upper_bound,
        "above_level_violation_rate_oov_as_in_level_lower_bound": (
            above_level_oov_as_in_level_lower_bound
        ),
        "above_level_violation_rate_oov_as_above_upper_bound": above_level_oov_as_above_upper_bound,
        "freq_threshold": freq_threshold,
        "oov_items": oov_items,
    }


def in_level_rate(
    text: str,
    target_cefr: str,
    cefr_lexicon: str | Path | Iterable[dict[str, str]] = DEFAULT_LEXICON,
) -> float:
    return float(in_level_counts(text, target_cefr, cefr_lexicon)["in_level_freqbackstop"])


def in_level_rate_strict(
    text: str,
    target_cefr: str,
    cefr_lexicon: str | Path | Iterable[dict[str, str]] = DEFAULT_LEXICON,
) -> float:
    return float(in_level_counts(text, target_cefr, cefr_lexicon)["in_level_strict"])
