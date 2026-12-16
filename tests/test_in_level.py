import eval.in_level as in_level_module
from eval.in_level import in_level_counts, in_level_rate, in_level_rate_strict


def test_worked_example_matches_plan():
    lexicon = [
        {"lemma": "eat", "pos": "VERB", "cefr": "A1"},
        {"lemma": "depart", "pos": "VERB", "cefr": "B1"},
        {"lemma": "ubiquitous", "pos": "ADJ", "cefr": "C2"},
        {"lemma": "train", "pos": "NOUN", "cefr": "A2"},
    ]
    text = "I eat. The train departs. It is ubiquitous."
    counts = in_level_counts(text, "B1", lexicon)
    assert counts["in_level"] == 3
    assert counts["above_level"] == 1
    assert abs(counts["in_level_strict"] - 0.75) <= 0.001
    assert abs(counts["in_level_freqbackstop"] - 0.75) <= 0.001
    assert abs(in_level_rate(text, "B1", lexicon) - 0.75) <= 0.001
    assert abs(in_level_rate_strict(text, "B1", lexicon) - 0.75) <= 0.001


def test_oov_bounds_use_all_content_tokens_and_do_not_relabel_strict(monkeypatch):
    monkeypatch.setattr(
        in_level_module,
        "content_lemmas",
        lambda _text: [
            ("easy", "ADJ"),
            ("hard", "ADJ"),
            ("mystery", "NOUN"),
            ("unknown", "NOUN"),
        ],
    )
    monkeypatch.setattr(in_level_module, "zipf_frequency", lambda _lemma, _lang: 4.0)
    lexicon = [
        {"lemma": "easy", "pos": "ADJ", "cefr": "A1"},
        {"lemma": "hard", "pos": "ADJ", "cefr": "C1"},
    ]

    counts = in_level_counts("ignored", "B1", lexicon)

    assert counts["in_level"] == 1
    assert counts["above_level"] == 1
    assert counts["oov"] == 2
    assert counts["total_content"] == 4
    assert counts["in_level_strict"] == 0.5
    assert counts["in_level_rate_lower_bound"] == 0.25
    assert counts["in_level_rate_upper_bound"] == 0.75
    assert counts["above_level_violation_rate_lower_bound"] == 0.25
    assert counts["above_level_violation_rate_upper_bound"] == 0.75
    assert counts["in_level_rate_oov_as_above_lower_bound"] == 0.25
    assert counts["in_level_rate_oov_as_in_level_upper_bound"] == 0.75
    assert (
        counts["above_level_violation_rate_oov_as_in_level_lower_bound"]
        == 0.25
    )
    assert (
        counts["above_level_violation_rate_oov_as_above_upper_bound"]
        == 0.75
    )


def test_oov_bounds_cover_empty_and_all_oov_content(monkeypatch):
    monkeypatch.setattr(in_level_module, "content_lemmas", lambda _text: [])
    empty = in_level_counts("", "A1", [])
    for key in (
        "in_level_rate_lower_bound",
        "in_level_rate_upper_bound",
        "above_level_violation_rate_lower_bound",
        "above_level_violation_rate_upper_bound",
    ):
        assert empty[key] == 0.0

    monkeypatch.setattr(
        in_level_module,
        "content_lemmas",
        lambda _text: [("mystery", "NOUN"), ("unknown", "ADJ")],
    )
    monkeypatch.setattr(in_level_module, "zipf_frequency", lambda _lemma, _lang: 0.0)
    all_oov = in_level_counts("ignored", "A1", [])
    assert all_oov["in_level_rate_lower_bound"] == 0.0
    assert all_oov["in_level_rate_upper_bound"] == 1.0
    assert all_oov["above_level_violation_rate_lower_bound"] == 0.0
    assert all_oov["above_level_violation_rate_upper_bound"] == 1.0
