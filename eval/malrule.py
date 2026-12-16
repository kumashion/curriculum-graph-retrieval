"""Simple L1-transfer mal-rule counter for article omission."""

from __future__ import annotations

from eval.in_level import nlp
from eval.text import normalize_evaluation_text


ARTICLE_OMISSION_RULE = {
    "id": "malrule:article_omission_singular_count_noun",
    "description": "Counts likely missing a/an/the before singular common count nouns.",
    "examples": {
        "hit": "I need receipt.",
        "miss": "I need a receipt.",
    },
}

SKIP_LEMMAS = {"home", "school", "work", "bed", "breakfast", "lunch", "dinner"}


def article_omission_hits(text: str) -> int:
    hits = 0
    for token in nlp()(normalize_evaluation_text(text)):
        if token.pos_ != "NOUN" or token.lemma_.lower() in SKIP_LEMMAS:
            continue
        if token.morph.get("Number") != ["Sing"]:
            continue
        if token.dep_ in {"compound", "attr"}:
            continue
        has_determiner = any(
            child.dep_ in {"det", "poss", "nummod"} or child.pos_ in {"DET", "PRON", "NUM"}
            for child in token.children
        )
        if not has_determiner:
            hits += 1
    return hits


def hit_count(text: str, rule_id: str = ARTICLE_OMISSION_RULE["id"]) -> int:
    if rule_id != ARTICLE_OMISSION_RULE["id"]:
        raise ValueError(f"unknown mal-rule: {rule_id}")
    return article_omission_hits(text)
