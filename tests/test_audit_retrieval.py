from experiments.audit_retrieval import (
    PROFILE_ORDER,
    SCENARIO_ORDER,
    build_audit,
    write_audit,
)


def test_retrieval_audit_covers_grid_and_recomputes_invariants(tmp_path):
    audit = build_audit()
    aggregate = audit["aggregate"]

    assert len(audit["rows"]) == len(PROFILE_ORDER) * len(SCENARIO_ORDER) == 20
    assert len(audit["pair_scenarios"]) == 10
    assert aggregate["target_above_ceiling_count"] == 0
    assert aggregate["unlearnable_target_count"] == 0
    assert aggregate["prerequisite_violation_count"] == 0
    assert aggregate["support_above_ceiling_count"] == 0
    assert aggregate["support_scenario_node_count"] == 0
    assert aggregate["scenario_irrelevant_lexical_target_count"] == 0
    assert aggregate["minimum_pair_target_jaccard_distance"] > 0.0
    assert all(row["target_count"] <= 5 for row in audit["rows"])

    interview_p2 = next(
        row
        for row in audit["rows"]
        if row["profile"] == "P2"
        and row["scenario"] == "a job interview small-talk"
    )
    assert "lex:experience.n" in interview_p2["lexical_target_ids"]
    assert "lex:experience.v" not in interview_p2["lexical_target_ids"]

    csv_one = tmp_path / "one.csv"
    json_one = tmp_path / "one.json"
    csv_two = tmp_path / "two.csv"
    json_two = tmp_path / "two.json"
    write_audit(audit, csv_one, json_one)
    write_audit(build_audit(), csv_two, json_two)

    assert csv_one.read_bytes() == csv_two.read_bytes()
    assert json_one.read_bytes() == json_two.read_bytes()
    assert len(csv_one.read_text(encoding="utf-8").splitlines()) == 21
