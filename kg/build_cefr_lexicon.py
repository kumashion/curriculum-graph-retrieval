"""Build cefr_lexicon.json from public CEFR-J/Open Language Profiles CSVs."""

from __future__ import annotations

import csv
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "cefr_lexicon.json"

SOURCES = [
    "https://raw.githubusercontent.com/openlanguageprofiles/olp-en-cefrj/master/cefrj-vocabulary-profile-1.5.csv",
    "https://raw.githubusercontent.com/openlanguageprofiles/olp-en-cefrj/master/octanove-vocabulary-profile-c1c2-1.0.csv",
]

ORDER = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
POS_MAP = {
    "noun": "NOUN",
    "verb": "VERB",
    "adjective": "ADJ",
    "adverb": "ADV",
    "determiner": "DET",
    "preposition": "ADP",
    "pronoun": "PRON",
    "conjunction": "CCONJ",
    "interjection": "INTJ",
    "modal verb": "VERB",
    "number": "NUM",
}
QUOTE_TRANSLATION = str.maketrans(
    {
        # Curly, modifier, and full-width apostrophes.
        ord(char): "'"
        for char in "\u2018\u2019\u201b\u02bc\uff07"
    }
    | {
        # Curly and full-width double quotes.
        ord(char): '"'
        for char in "\u201c\u201d\uff02"
    }
)


def normalize_cefr(value: str) -> str | None:
    match = re.match(r"([ABC][12])", value.strip().upper())
    if not match:
        return None
    level = match.group(1)
    return level if level in ORDER else None


def headword_variants(value: str) -> list[str]:
    variants = []
    for part in value.split("/"):
        clean = part.strip().lower().translate(QUOTE_TRANSLATION)
        clean = re.sub(r"\s+", " ", clean)
        if clean:
            variants.append(clean)
    return variants


def lemma_for(nlp, text: str) -> str | None:
    doc = nlp(text)
    lemmas = [
        token.lemma_.lower()
        for token in doc
        if not token.is_space and not token.is_punct and token.lemma_.strip()
    ]
    if not lemmas:
        return None
    lemma = " ".join(lemmas)
    lemma = re.sub(r"[^a-z0-9 '\-]", "", lemma).strip()
    return lemma or None


def rows_from_sources() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for url in SOURCES:
        with urllib.request.urlopen(url, timeout=30) as response:
            text = response.read().decode("utf-8-sig")
        rows.extend(csv.DictReader(text.splitlines()))
    return rows


def build() -> list[dict[str, str]]:
    import spacy

    nlp = spacy.load("en_core_web_sm", exclude=["parser", "ner"])
    by_key: dict[tuple[str, str], str] = {}

    for row in rows_from_sources():
        level = normalize_cefr(row.get("CEFR", ""))
        pos = POS_MAP.get(row.get("pos", "").strip().lower())
        if not level or not pos:
            continue
        for variant in headword_variants(row.get("headword", "")):
            lemma = lemma_for(nlp, variant)
            if not lemma:
                continue
            key = (lemma, pos)
            old = by_key.get(key)
            if old is None or ORDER[level] < ORDER[old]:
                by_key[key] = level

    entries = [
        {"lemma": lemma, "pos": pos, "cefr": level}
        for (lemma, pos), level in by_key.items()
    ]
    entries.sort(key=lambda item: (ORDER[item["cefr"]], item["lemma"], item["pos"]))
    return entries


def main() -> None:
    entries = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PATH} with {len(entries)} entries")


if __name__ == "__main__":
    main()
