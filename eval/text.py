"""Deterministic text normalization for automatic evaluation only.

Generated dialogue is retained verbatim as experiment evidence.  Automatic
matchers operate on this normalized view so typographic apostrophe choices do
not change tokenization or regex results.
"""

from __future__ import annotations


APOSTROPHE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",  # LEFT SINGLE QUOTATION MARK
        "\u2019": "'",  # RIGHT SINGLE QUOTATION MARK
        "\u02bc": "'",  # MODIFIER LETTER APOSTROPHE
        "\uff07": "'",  # FULLWIDTH APOSTROPHE
    }
)


def normalize_evaluation_text(text: str) -> str:
    """Return the canonical text view used by automatic evaluators."""

    return text.translate(APOSTROPHE_TRANSLATION)
