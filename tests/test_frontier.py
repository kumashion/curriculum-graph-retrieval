from collections import Counter

from wordfreq import zipf_frequency

from learner.profiles import PROFILES, TARGET, WEAK
from retrieval.frontier import (
    ORDER,
    belief_for,
    level_eligible,
    load_graph,
    prerequisite_targets,
    retrieve_lesson,
)


SCENARIOS = [
    "ordering at a cafe",
    "asking for directions",
    "checking into a hotel",
    "a job interview small-talk",
    "renting an apartment",
]


def test_retrieve_lesson_filters_targets_with_fixed_defaults():
    graph = load_graph()
    beliefs = PROFILES["P2"]
    lesson = retrieve_lesson(graph, beliefs, TARGET["P2"], WEAK["P2"])
    targets = lesson["targets"]

    assert 0 < len(targets) <= 10
    assert {"gram:passive", "gram:articles_definite_indefinite"}.issubset(
        {node["id"] for node in targets}
    )

    for node in targets:
        node_id = node["id"]
        assert level_eligible(node, TARGET["P2"])
        belief = belief_for(beliefs, node_id)
        assert 0.15 <= belief <= 0.65
        for prereq in prerequisite_targets(graph, node_id):
            assert belief_for(beliefs, prereq) >= 0.7
        if node.get("cefr") is not None:
            assert ORDER[node["cefr"]] <= ORDER[TARGET["P2"]]


def test_graph_contains_full_lexicon_and_authored_scenario_relations():
    graph = load_graph()
    kinds = Counter(node.get("kind") for _, node in graph.nodes(data=True))
    relations = Counter(data.get("rel") for _, _, data in graph.edges(data=True))

    assert kinds["lexical"] == 9847
    assert kinds["grammatical"] == 47
    assert kinds["scenario"] == 5
    assert relations["relevant_to"] == 26
    assert {
        node["label"]
        for _, node in graph.nodes(data=True)
        if node.get("kind") == "scenario"
    } == set(SCENARIOS)

    topic_words = {
        source
        for source, target, data in graph.edges(data=True)
        if data.get("rel") == "relevant_to"
        and graph.nodes[target].get("kind") == "scenario"
    }
    assert len(topic_words) == 24
    assert graph.nodes["lex:recommend.v"]["features"]["freq_zipf"] == zipf_frequency(
        "recommend", "en"
    )


def test_scenario_restricts_lexical_targets_but_not_grammar_frontier():
    graph = load_graph()
    beliefs = {
        node_id: 0.4 if node.get("kind") == "lexical" else 0.8
        for node_id, node in graph.nodes(data=True)
    }
    beliefs["gram:passive"] = 0.2

    cafe = retrieve_lesson(
        graph, beliefs, "B1", {"gram:passive"}, scenario="ordering at a cafe"
    )
    hotel = retrieve_lesson(
        graph, beliefs, "B1", {"gram:passive"}, scenario="checking into a hotel"
    )
    cafe_lex = {node["id"] for node in cafe["targets"] if node["kind"] == "lexical"}
    hotel_lex = {node["id"] for node in hotel["targets"] if node["kind"] == "lexical"}
    cafe_grammar = {node["id"] for node in cafe["targets"] if node["kind"] == "grammatical"}
    hotel_grammar = {node["id"] for node in hotel["targets"] if node["kind"] == "grammatical"}

    assert cafe_lex
    assert hotel_lex
    assert cafe_lex.isdisjoint(hotel_lex)
    assert cafe_grammar == hotel_grammar
    assert "gram:passive" in cafe_grammar


def test_p2_support_is_bounded_and_never_above_target_level():
    graph = load_graph()
    lesson = retrieve_lesson(
        graph,
        PROFILES["P2"],
        TARGET["P2"],
        WEAK["P2"],
        scenario="checking into a hotel",
    )

    assert len(lesson["support"]) < 30
    assert all(node.get("kind") != "scenario" for node in lesson["support"])
    assert all(
        node.get("cefr") is None
        or ORDER[node["cefr"]] <= ORDER[TARGET["P2"]]
        for node in lesson["support"]
    )
    hotel_words = {
        source
        for source, _, data in graph.in_edges(
            "scenario:checking_into_a_hotel", data=True
        )
        if data.get("rel") == "relevant_to"
    }
    assert all(
        node.get("kind") != "lexical" or node["id"] in hotel_words
        for node in lesson["support"]
    )


def test_p3_frequency_ranking_is_not_alphabetical_truncation():
    graph = load_graph()
    lesson = retrieve_lesson(graph, PROFILES["P3"], TARGET["P3"], WEAK["P3"])
    lexical_ids = [
        node["id"] for node in lesson["targets"] if node.get("kind") == "lexical"
    ]
    eligible = [
        (node_id, node)
        for node_id, node in graph.nodes(data=True)
        if node.get("kind") == "lexical"
        and node.get("pos") in {"NOUN", "VERB", "ADJ", "ADV"}
        and level_eligible(node, TARGET["P3"])
        and 0.15 <= belief_for(PROFILES["P3"], node_id) <= 0.65
    ]
    expected = [
        node_id for node_id, _ in sorted(
            eligible,
            key=lambda item: (
                -(item[0] in WEAK["P3"]),
                belief_for(PROFILES["P3"], item[0]),
                -item[1]["features"]["freq_zipf"],
                item[0],
            ),
        )[:3]
    ]

    assert lexical_ids == sorted(expected)
    assert lexical_ids != sorted(node_id for node_id, _ in eligible)[:3]
