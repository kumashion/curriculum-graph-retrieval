import json

import pytest

import generation.generate as generate_module
from eval.coverage import coverage
from eval.in_level import in_level_counts
from eval.malrule import article_omission_hits
from eval.text import normalize_evaluation_text
from generation.generate import evaluate_dialogue


APOSTROPHE_VARIANTS = ("\u2018", "\u2019", "\u02bc", "\uff07")


def lesson(*target_ids: str) -> dict:
    return {
        "targets": [
            {
                "id": target_id,
                "kind": (
                    "lexical" if target_id.startswith("lex:") else "grammatical"
                ),
            }
            for target_id in target_ids
        ]
    }


def test_evaluation_normalizer_maps_only_supported_apostrophes():
    source = "a\u2018b a\u2019b a\u02bcb a\uff07b \u201cquoted\u201d \u2014 unchanged"

    assert normalize_evaluation_text(source) == (
        "a'b a'b a'b a'b \u201cquoted\u201d \u2014 unchanged"
    )


@pytest.mark.parametrize("apostrophe", APOSTROPHE_VARIANTS)
def test_smart_and_ascii_apostrophes_have_identical_automatic_metrics(apostrophe):
    ascii_text = "A: Pat's room is ready, isn't it?\nB: I don't know."
    variant_text = ascii_text.replace("'", apostrophe)
    intended = lesson("gram:possessive_s", "gram:question_tag")
    counterfactual = lesson("gram:negation_do_support")
    lexicon = [
        {"lemma": "room", "pos": "NOUN", "cefr": "A1"},
        {"lemma": "ready", "pos": "ADJ", "cefr": "A1"},
        {"lemma": "know", "pos": "VERB", "cefr": "A1"},
    ]

    assert coverage(variant_text, intended) == coverage(ascii_text, intended)
    assert in_level_counts(variant_text, "B1", lexicon) == in_level_counts(
        ascii_text, "B1", lexicon
    )
    assert article_omission_hits(variant_text) == article_omission_hits(ascii_text)
    assert evaluate_dialogue(
        variant_text,
        "B1",
        intended,
        counterfactual_lesson=counterfactual,
        visible_lesson=intended,
    ) == evaluate_dialogue(
        ascii_text,
        "B1",
        intended,
        counterfactual_lesson=counterfactual,
        visible_lesson=intended,
    )


def test_generate_one_preserves_raw_dialogue_while_evaluating_normalized_view(
    monkeypatch, tmp_path
):
    raw_dialogue = "A: Pat\u2019s room is ready, isn\u2019t it?\nB: I don\u2019t know."
    ascii_dialogue = raw_dialogue.replace("\u2019", "'")
    intended = lesson("gram:possessive_s", "gram:question_tag")
    counterfactual = lesson("gram:negation_do_support")

    monkeypatch.setattr(
        generate_module,
        "build_experimental_lessons",
        lambda _profile, _scenario: (
            intended,
            counterfactual,
            "P1",
            "P2",
            "B1",
        ),
    )
    monkeypatch.setattr(generate_module, "weak_node_payload", lambda _profile: [])
    monkeypatch.setattr(
        generate_module,
        "messages_for",
        lambda *_args: ([{"role": "user", "content": "prompt"}], intended),
    )
    monkeypatch.setattr(
        generate_module,
        "call_generator",
        lambda *_args, **_kwargs: (raw_dialogue, {"finish_reason": "stop"}),
    )
    monkeypatch.setattr(generate_module, "lesson_selection_audit", lambda *_args: {})
    monkeypatch.setattr(generate_module, "git_revision", lambda: "test-revision")

    path = generate_module.generate_one(
        "P1",
        "ordering at a cafe",
        "target_list",
        0,
        out_dir=tmp_path,
        evaluate=True,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["dialogue"] == raw_dialogue
    assert "\u2019" in payload["dialogue"]
    assert payload["metrics"] == evaluate_dialogue(
        ascii_dialogue,
        "B1",
        intended,
        counterfactual_lesson=counterfactual,
        visible_lesson=intended,
    )
