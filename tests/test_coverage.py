from eval.coverage import coverage


def lesson(*target_ids: str) -> dict:
    targets = []
    for target_id in target_ids:
        kind = "lexical" if target_id.startswith("lex:") else "grammatical"
        targets.append({"id": target_id, "kind": kind})
    return {"targets": targets}


def test_article_matcher_requires_a_definite_indefinite_contrast():
    target = lesson("gram:articles_definite_indefinite")
    assert coverage("A: I need a room.", target)["gram_cov"] == 0.0
    assert coverage("A: I need a room. B: The room is ready.", target)["gram_cov"] == 1.0


def test_speaker_labels_do_not_count_as_imperatives():
    target = lesson("gram:imperative")
    assert coverage("A: Hello.\nB: Hi.", target)["gram_cov"] == 0.0
    assert coverage("A: Please wait here.\nB: Okay.", target)["gram_cov"] == 1.0


def test_total_target_recall_weights_each_target_once():
    target = lesson("lex:reserve.v", "lex:room.n", "gram:articles_definite_indefinite")
    result = coverage("A: I reserved a room. B: The room is ready.", target)
    assert result["target_count"] == 3
    assert result["target_hits"] == 3
    assert result["target_recall"] == 1.0
