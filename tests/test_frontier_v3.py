import copy

import pytest

from experiments.audit_v3_selectors import (
    build_v3_selector_audit,
    write_v3_selector_audit,
)
from learner.profiles_v3 import V3_PROFILE_PAIRS, V3_PROFILES, V3_SCENARIOS
from retrieval.frontier import load_graph
from retrieval.frontier_v3 import (
    default_v3_graph,
    encoded_prerequisite_violations,
    load_v3_graph,
    load_v3_scenario_spec,
    retrieve_v3_frontier,
    validate_v3_scenarios,
)


def test_v3_scenario_layer_is_validated_without_changing_v2_graph():
    base_graph = load_graph()
    v3_graph = load_v3_graph()
    validation = validate_v3_scenarios(base_graph, load_v3_scenario_spec())

    assert sum(node.get("kind") == "scenario" for _, node in base_graph.nodes(data=True)) == 5
    assert sum(node.get("kind") == "scenario" for _, node in v3_graph.nodes(data=True)) == 10
    assert validation["scenario_count"] == 10
    assert all(row["a1_a2_item_count"] >= 6 for row in validation["rows"])


def test_default_v3_graph_is_cached_and_frozen():
    first = default_v3_graph()
    second = default_v3_graph()

    assert first is second
    assert first.frozen


def test_v3_scenario_validation_rejects_missing_lexicon_item():
    payload = copy.deepcopy(load_v3_scenario_spec())
    payload["scenarios"][0]["items"][0] = "lex:not_in_frozen_inventory.n"

    with pytest.raises(ValueError, match="missing from lexicon"):
        validate_v3_scenarios(load_graph(), payload)


def test_v3_scenario_validation_rejects_non_targetable_pos():
    graph = load_graph()
    non_targetable = next(
        node_id
        for node_id, node in graph.nodes(data=True)
        if node.get("kind") == "lexical"
        and node.get("pos") not in {"NOUN", "VERB", "ADJ", "ADV"}
    )
    payload = copy.deepcopy(load_v3_scenario_spec())
    payload["scenarios"][0]["items"][0] = non_targetable

    with pytest.raises(ValueError, match="non-targetable POS"):
        validate_v3_scenarios(graph, payload)


def test_v3_selectors_share_rank_and_return_two_lexical_plus_one_grammar():
    graph = load_v3_graph()
    for profile_id in V3_PROFILES:
        for scenario in V3_SCENARIOS:
            graph_lesson = retrieve_v3_frontier(
                profile_id, scenario, "graph", graph=graph
            )
            flat_lesson = retrieve_v3_frontier(
                profile_id, scenario, "flat", graph=graph
            )
            for lesson in (graph_lesson, flat_lesson):
                assert len(lesson["targets"]) == 3
                assert sum(node["kind"] == "lexical" for node in lesson["targets"]) == 2
                assert sum(node["kind"] == "grammatical" for node in lesson["targets"]) == 1
                assert lesson["support"] == []
                assert lesson["relations"] == []
            assert (
                graph_lesson["selection_provenance"]["shared_ranked_candidate_ids"]
                == flat_lesson["selection_provenance"]["shared_ranked_candidate_ids"]
            )


def test_flat_selector_never_traverses_prerequisites(monkeypatch):
    graph = load_v3_graph()

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("flat selection traversed prerequisite edges")

    monkeypatch.setattr("retrieval.frontier_v3.prerequisite_closure", fail_if_called)
    lesson = retrieve_v3_frontier(
        "V3_A2_SA", V3_SCENARIOS[0], "flat", graph=graph
    )
    assert len(lesson["targets"]) == 3


def test_v3_graph_filters_stress_violations_and_pairs_stay_disjoint():
    graph = load_v3_graph()
    for left, right in V3_PROFILE_PAIRS:
        for scenario in V3_SCENARIOS:
            for selector in ("graph", "flat"):
                left_lesson = retrieve_v3_frontier(left, scenario, selector, graph=graph)
                right_lesson = retrieve_v3_frontier(right, scenario, selector, graph=graph)
                assert {
                    node["id"] for node in left_lesson["targets"]
                }.isdisjoint(node["id"] for node in right_lesson["targets"])

            profile = V3_PROFILES[left]
            graph_lesson = retrieve_v3_frontier(left, scenario, "graph", graph=graph)
            flat_lesson = retrieve_v3_frontier(left, scenario, "flat", graph=graph)
            graph_audit = encoded_prerequisite_violations(
                graph,
                profile["beliefs"],
                [node["id"] for node in graph_lesson["targets"]],
            )
            flat_audit = encoded_prerequisite_violations(
                graph,
                profile["beliefs"],
                [node["id"] for node in flat_lesson["targets"]],
            )
            assert graph_audit["violation_count"] == 0
            if profile["stratum"] == "prerequisite_gap":
                assert flat_audit["violation_count"] > 0
                assert flat_lesson["targets"][-1]["id"] == profile["stress_blocked_target"]
                assert graph_lesson["targets"][-1]["id"] == profile["stress_safe_alternative"]
            else:
                assert flat_audit["violation_count"] == 0
                assert graph_lesson["targets"] == flat_lesson["targets"]


def test_v3_selector_audit_covers_80_cells_and_is_deterministic(tmp_path):
    audit = build_v3_selector_audit()
    aggregate = audit["aggregate"]

    assert len(audit["rows"]) == 8 * 10 == 80
    assert len(audit["pair_scenarios"]) == 4 * 10 == 40
    assert aggregate["target_count_per_selector"] == 80 * 3
    assert aggregate["ordinary"]["graph"]["target_yield_rate"] == 1.0
    assert aggregate["prerequisite_gap"]["flat"]["target_yield_rate"] == 1.0
    assert aggregate["graph_prerequisite_violation_count"] == 0
    assert aggregate["ordinary"]["flat"]["prerequisite_violation_count"] == 0
    assert aggregate["prerequisite_gap"]["flat"]["prerequisite_violation_count"] > 0
    assert aggregate["graph_pair_target_overlap_count"] == 0
    assert aggregate["flat_pair_target_overlap_count"] == 0
    assert all(
        row["graph_metrics"]["scenario_coverage_rate"] == 1.0
        and row["flat_metrics"]["scenario_coverage_rate"] == 1.0
        for row in audit["rows"]
    )
    assert all(
        "pair_role" not in row["review_context"]
        and "stratum" not in row["review_context"]
        for row in audit["rows"]
    )

    json_one = tmp_path / "one.json"
    csv_one = tmp_path / "one.csv"
    json_two = tmp_path / "two.json"
    csv_two = tmp_path / "two.csv"
    write_v3_selector_audit(audit, json_one, csv_one)
    write_v3_selector_audit(build_v3_selector_audit(), json_two, csv_two)
    assert json_one.read_bytes() == json_two.read_bytes()
    assert csv_one.read_bytes() == csv_two.read_bytes()
