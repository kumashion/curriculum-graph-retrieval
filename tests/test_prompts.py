from generation.prompts import (
    cefr_only_messages,
    graph_context_messages,
    profile_messages,
    target_list_messages,
)


LESSON = {
    "targets": [
        {
            "id": "lex:reserve.v",
            "kind": "lexical",
            "label": "reserve (verb)",
            "gloss": "arrange in advance",
        },
        {
            "id": "gram:passive",
            "kind": "grammatical",
            "label": "passive",
            "gloss": "be plus past participle",
        },
    ],
    "support": [
        {
            "id": "gram:past_simple",
            "kind": "grammatical",
            "label": "past simple",
            "gloss": "finished past event",
        }
    ],
    "relations": [
        {
            "source": "gram:passive",
            "target": "gram:past_simple",
            "rel": "prerequisite",
        }
    ],
}


def test_cefr_only_prompt_does_not_leak_targets():
    prompt = cefr_only_messages("checking into a hotel", "B1")[1]["content"]
    assert "reserve" not in prompt
    assert "passive" not in prompt


def test_target_list_and_graph_context_share_mandatory_targets():
    target_prompt = target_list_messages("checking into a hotel", "B1", LESSON)[1]["content"]
    graph_prompt = graph_context_messages("checking into a hotel", "B1", LESSON)[1]["content"]
    for target in ("lex:reserve.v", "gram:passive"):
        assert target in target_prompt
        assert target in graph_prompt
    assert "gram:past_simple" not in target_prompt
    assert "gram:past_simple" in graph_prompt


def test_profile_prompt_exposes_weaknesses_without_a_fixed_target_list():
    prompt = profile_messages(
        "checking into a hotel",
        "B1",
        "passive; reservation",
    )[1]["content"]
    assert "passive; reservation" in prompt
    assert "Use every pedagogical target" not in prompt


def test_every_condition_freezes_the_strict_twelve_line_dialogue_contract():
    message_sets = [
        cefr_only_messages("checking into a hotel", "B1"),
        profile_messages("checking into a hotel", "B1", "passive; reservation"),
        target_list_messages("checking into a hotel", "B1", LESSON),
        graph_context_messages("checking into a hotel", "B1", LESSON),
    ]

    for messages in message_sets:
        for message in messages:
            content = message["content"]
            assert "exactly 12 non-empty lines" in content
            assert "Line 1 must begin with 'A:'" in content
            assert "labels must alternate through line 12" in content
            assert "Do not include blank lines" in content
            assert "about 12 turns" not in content
