"""Target coverage metrics for lexical and grammatical lesson targets."""

from __future__ import annotations

import re
from typing import Any, Callable

from eval.in_level import SPEAKER_LABEL_RE, content_lemmas, nlp
from eval.text import normalize_evaluation_text


TARGET_POS = {"n": "NOUN", "v": "VERB", "adj": "ADJ", "adv": "ADV"}


def _target_lemma(node: dict[str, Any]) -> str:
    node_id = node["id"]
    body = node_id.removeprefix("lex:")
    lemma = body.rsplit(".", 1)[0].replace("_", " ")
    return lemma.lower()


def _target_pos(node: dict[str, Any]) -> str | None:
    if node.get("pos"):
        return str(node["pos"])
    suffix = node["id"].rsplit(".", 1)[-1]
    return TARGET_POS.get(suffix)


def _lexical_hits(text: str, targets: list[dict[str, Any]]) -> dict[str, bool]:
    lemma_pos = set(content_lemmas(text))
    lemmas = {lemma for lemma, _ in lemma_pos}
    hits = {}
    for node in targets:
        lemma = _target_lemma(node)
        pos = _target_pos(node)
        hits[node["id"]] = (lemma, pos) in lemma_pos if pos else lemma in lemmas
    return hits


def _strip_speaker_labels(text: str) -> str:
    return SPEAKER_LABEL_RE.sub("", text)


def _has_dep_object(text: str) -> bool:
    for token in nlp()(text):
        if token.dep_ in {"obj", "dobj", "iobj"}:
            return True
    return False


def _has_past_participle_after_be(text: str) -> bool:
    doc = nlp()(text)
    for i, token in enumerate(doc[:-1]):
        if token.lemma_.lower() == "be":
            window = doc[i + 1 : min(i + 4, len(doc))]
            if any(child.tag_ == "VBN" for child in window):
                return True
    return False


def _past_simple(text: str) -> bool:
    return any(token.tag_ == "VBD" for token in nlp()(text))


def _present_continuous(text: str) -> bool:
    doc = nlp()(text)
    for token in doc:
        if token.tag_ != "VBG":
            continue
        if any(child.lemma_.lower() == "be" and child.dep_ in {"aux", "auxpass"} for child in token.children):
            return True
        if token.head.lemma_.lower() == "be":
            return True
    return False


def _present_perfect(text: str) -> bool:
    doc = nlp()(text)
    for token in doc:
        if token.tag_ != "VBN":
            continue
        if any(child.lemma_.lower() == "have" and child.dep_ == "aux" for child in token.children):
            return True
    return False


def _passive(text: str) -> bool:
    doc = nlp()(text)
    for token in doc:
        if token.morph.get("Voice") == ["Pass"] or token.dep_ in {"nsubjpass", "auxpass"}:
            return True
        if token.tag_ == "VBN" and any(
            child.lemma_.lower() == "be" and child.dep_ in {"aux", "auxpass"}
            for child in token.children
        ):
            return True
    return False


def _articles_contrast(text: str) -> bool:
    """Require evidence of both indefinite and definite article use.

    This is still only an automatic screening heuristic; correctness requires
    human validation.
    """

    return bool(re.search(r"\b(a|an)\b", text, re.I)) and bool(re.search(r"\bthe\b", text, re.I))


def _comparative(text: str) -> bool:
    doc = nlp()(text)
    has_than = any(token.lower_ == "than" for token in doc)
    has_comparative = any(token.tag_ in {"JJR", "RBR"} for token in doc)
    has_more_less = any(token.lower_ in {"more", "less"} for token in doc)
    return has_than and (has_comparative or has_more_less)


def _regex(pattern: str) -> Callable[[str], bool]:
    compiled = re.compile(pattern, re.I | re.S)
    return lambda text: bool(compiled.search(text))


def _present_simple(text: str) -> bool:
    return any(token.tag_ in {"VB", "VBP", "VBZ"} for token in nlp()(text))


def _intransitive(text: str) -> bool:
    doc = nlp()(text)
    for sent in doc.sents:
        verbs = [token for token in sent if token.pos_ == "VERB"]
        if verbs and not any(token.dep_ in {"obj", "dobj", "iobj"} for token in sent):
            return True
    return False


def _relative_subject(text: str) -> bool:
    return bool(re.search(r"\b(who|which|that)\s+\w+(s|es|ed|ing)?\b", text, re.I))


def _relative_object(text: str) -> bool:
    return bool(re.search(r"\b(who|which|that)\s+(i|you|he|she|we|they|the|a|an)\b", text, re.I))


def _adjective_order(text: str) -> bool:
    doc = nlp()(text)
    for token in doc:
        if token.pos_ == "NOUN":
            left_adjs = [child for child in token.lefts if child.pos_ == "ADJ"]
            if len(left_adjs) >= 2:
                return True
    return False


GRAMMAR_MATCHERS: dict[str, Callable[[str], bool]] = {
    "gram:basic_clause": _regex(r"\b(i|you|he|she|we|they|it|the|a|an)\b.+\b(am|is|are|was|were|do|does|did|have|has|can|will|\w+ed|\w+s)\b"),
    "gram:be_verb_predicative": _regex(r"\b(am|is|are|was|were|be|been|being)\b"),
    "gram:present_simple": _present_simple,
    "gram:transitive_svo": _has_dep_object,
    "gram:intransitive_sv": _intransitive,
    "gram:imperative": _regex(r"(^|\n)\s*(please\s+)?(go|come|take|turn|tell|show|give|bring|wait|look|ask|call|check|choose|sit|open|close|fill|pay|keep|try)\b"),
    "gram:yes_no_question": _regex(r"\b(do|does|did|is|are|am|was|were|can|could|will|would|should|have|has)\b[^?\n]*\?"),
    "gram:wh_question": _regex(r"\b(what|where|when|why|who|which|how)\b[^?\n]*\?"),
    "gram:negation_do_support": _regex(r"\b(do|does|did)\s+not\b|\b(don't|doesn't|didn't)\b"),
    "gram:articles_definite_indefinite": _articles_contrast,
    "gram:countable_uncountable_nouns": _regex(r"\b(some|any|many|much|a few|a little)\b"),
    "gram:prepositions_time_place": _regex(r"\b(in|on|at|to|from|near|by|under|over|before|after)\b"),
    "gram:pronouns_subject_object": _regex(r"\b(i|me|you|he|him|she|her|we|us|they|them|it)\b"),
    "gram:possessive_s": _regex(r"\b[a-z]+'s\b"),
    "gram:quantifiers_some_any": _regex(r"\b(some|any)\b"),
    "gram:past_simple": _past_simple,
    "gram:present_continuous": _present_continuous,
    "gram:future_going_to": _regex(r"\b(am|is|are|was|were)\s+going\s+to\b"),
    "gram:future_will": _regex(r"\bwill\s+\w+\b"),
    "gram:ditransitive": _regex(r"\b(give|gave|send|sent|show|showed|tell|told|offer|offered)\s+(me|you|him|her|us|them)\s+\b"),
    "gram:comparative": _comparative,
    "gram:superlative": _regex(r"\b(the\s+)?(most|least)\s+\w+\b|\bthe\s+\w+est\b"),
    "gram:adverbs_of_frequency": _regex(r"\b(always|usually|often|sometimes|never|rarely)\b"),
    "gram:modal_ability": _regex(r"\b(can|could|be able to|am able to|is able to|are able to)\b"),
    "gram:modal_obligation": _regex(r"\b(must|should|have to|has to|need to|needs to)\b"),
    "gram:zero_conditional": _regex(r"\bif\b(?![^.\n]*\bwill\b)[^.\n]*,\s*[^.\n]*\b(is|are|do|does|\w+s)\b"),
    "gram:past_continuous": _regex(r"\b(was|were)\s+\w+ing\b"),
    "gram:present_perfect": _present_perfect,
    "gram:passive": _passive,
    "gram:first_conditional": _regex(r"\bif\b[^.\n]*,\s*[^.\n]*\bwill\b|\bwill\b[^.\n]*\bif\b"),
    "gram:relative_clause_subject": _relative_subject,
    "gram:gerund_vs_infinitive": _regex(r"\b(enjoy|avoid|finish|mind)\s+\w+ing\b|\b(want|need|plan|hope|decide)\s+to\s+\w+\b"),
    "gram:phrasal_verb_separable": _regex(r"\b(fill|pick|turn|put|take|bring)\s+(it|them|this|that|the\s+\w+)\s+(out|up|on|off|away|back)\b"),
    "gram:reported_speech": _regex(r"\b(said|told|reported|explained)\s+(that\s+)?\b"),
    "gram:too_enough": _regex(r"\btoo\s+\w+\b|\b\w+\s+enough\b"),
    "gram:used_to": _regex(r"\bused\s+to\s+\w+\b"),
    "gram:indirect_question": _regex(r"\b(could you tell me|do you know|i wonder)\s+(what|where|when|why|who|which|how)\b"),
    "gram:question_tag": _regex(r",\s*(isn't|aren't|wasn't|weren't|don't|doesn't|didn't|won't|can't|shouldn't)\s+(it|you|he|she|we|they)\?"),
    "gram:second_conditional": _regex(r"\bif\b[^.\n]*,\s*[^.\n]*\bwould\b|\bwould\b[^.\n]*\bif\b"),
    "gram:relative_clause_object": _relative_object,
    "gram:past_perfect": _regex(r"\bhad\s+\w+(ed|en)\b"),
    "gram:present_perfect_continuous": _regex(r"\b(have|has)\s+been\s+\w+ing\b"),
    "gram:so_such": _regex(r"\bso\s+\w+\b|\bsuch\s+(a|an)?\s*\w+\b"),
    "gram:adjective_order": _adjective_order,
    "gram:reduced_relative_clause": _regex(r"\b(the|a|an)\s+\w+\s+(\w+ing|\w+ed)\b"),
    "gram:third_conditional": _regex(r"\bif\b[^.\n]*\bhad\s+\w+(ed|en)\b[^.\n]*\bwould\s+have\b"),
    "gram:wish_present": _regex(r"\bwish\s+(i|you|he|she|we|they|it)\s+(were|was|had|could|did)\b"),
}


def _grammar_hits(text: str, targets: list[dict[str, Any]]) -> tuple[dict[str, bool], list[str]]:
    hits = {}
    unsupported = []
    for node in targets:
        matcher = GRAMMAR_MATCHERS.get(node["id"])
        if matcher is None:
            hits[node["id"]] = False
            unsupported.append(node["id"])
        else:
            hits[node["id"]] = matcher(text)
    return hits, unsupported


def coverage(text: str, lesson: dict[str, Any]) -> dict[str, Any]:
    text = normalize_evaluation_text(text)
    text = _strip_speaker_labels(text)
    targets = lesson.get("targets", [])
    lex_targets = [node for node in targets if node.get("kind") == "lexical"]
    gram_targets = [node for node in targets if node.get("kind") == "grammatical"]

    lex_hits = _lexical_hits(text, lex_targets)
    gram_hits, unsupported = _grammar_hits(text, gram_targets)
    lex_cov = sum(lex_hits.values()) / len(lex_hits) if lex_hits else 0.0
    gram_cov = sum(gram_hits.values()) / len(gram_hits) if gram_hits else 0.0
    total_hits = sum(lex_hits.values()) + sum(gram_hits.values())
    total_targets = len(lex_hits) + len(gram_hits)
    return {
        "lex_cov": lex_cov,
        "gram_cov": gram_cov,
        "target_recall": total_hits / total_targets if total_targets else 0.0,
        "target_hits": total_hits,
        "target_count": total_targets,
        "lex_hits": lex_hits,
        "gram_hits": gram_hits,
        "unsupported_constructions": unsupported,
        "llm_judged_constructions": [],
    }
