import csv
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

import experiments.analyze_annotations as annotation_module
from experiments.analyze import confirmatory_comparison_rows, human_outcome_rows
from experiments.export_annotations import (
    export_annotations,
    load_config,
    load_run_grid,
    sample_balanced,
)
from experiments.analyze_annotations import (
    _validate_guardrail_role_lock_binding,
    _validate_guardrail_role_lock_estimates,
    analyze_annotations,
    cohen_kappa_binary,
    file_sha256,
    guardrail_noninferiority_status,
    gwet_ac1_binary,
    quadratic_weighted_kappa,
)
from experiments.freeze import (
    _copy_annotation_artifacts_without_private_key,
    validate_full_human_evidence,
)


PROFILES = ["P1", "P4"]
SCENARIOS = ["cafe", "hotel"]
CONDITIONS = [
    "cefr_only",
    "profile_prompt",
    "target_list",
    "full_kg",
    "wrong_profile",
]
COUNTERFACTUAL = {"P1": "P4", "P4": "P1"}

GRAMMARS = {
    "P1": {
        "id": "gram:alpha",
        "kind": "grammatical",
        "label": "alpha construction",
        "cefr": "A2",
    },
    "P4": {
        "id": "gram:beta",
        "kind": "grammatical",
        "label": "beta construction",
        "cefr": "A2",
    },
}
TARGETS = {
    "P1": [
        {
            "id": "lex:alpha.n",
            "kind": "lexical",
            "label": "alpha",
            "cefr": "A2",
            "gloss": "alpha item",
            "features": {"source": "synthetic"},
        },
        GRAMMARS["P1"],
    ],
    "P4": [
        {
            "id": "lex:beta.n",
            "kind": "lexical",
            "label": "beta",
            "cefr": "A2",
            "gloss": "beta item",
            "features": {"source": "synthetic"},
        },
        GRAMMARS["P4"],
    ],
}


def _lesson(profile: str) -> dict:
    return {"targets": TARGETS[profile], "support": [], "relations": []}


def make_run_fixture(tmp_path: Path) -> tuple[Path, Path]:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)
    config = {
        "experiment_id": "annotation-test-v2",
        "profiles": PROFILES,
        "scenarios": SCENARIOS,
        "conditions": CONDITIONS,
        "n_per_cell": 3,
        "runs_dir": str(runs_dir),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    serial = 0
    for profile in PROFILES:
        counterpart = COUNTERFACTUAL[profile]
        for scenario in SCENARIOS:
            for condition in CONDITIONS:
                for index in range(config["n_per_cell"]):
                    serial += 1
                    visible = None
                    if condition in {"target_list", "full_kg"}:
                        visible = _lesson(profile)
                    elif condition == "wrong_profile":
                        visible = _lesson(counterpart)
                    payload = {
                        "schema_version": 2,
                        "experiment_id": config["experiment_id"],
                        "profile": profile,
                        "source_profile": (
                            counterpart if condition == "wrong_profile" else profile
                        ),
                        "counterfactual_profile": counterpart,
                        "scenario": scenario,
                        "condition": condition,
                        "index": index,
                        "target_cefr": "A2",
                        "dialogue": f"A: Sample dialogue {serial}.\nB: Thank you.",
                        "intended_lesson": _lesson(profile),
                        "counterfactual_lesson": _lesson(counterpart),
                        "visible_lesson": visible,
                        "metrics": {
                            "intended_lex_hits": {
                                TARGETS[profile][0]["id"]: True,
                            },
                            "intended_gram_hits": {
                                GRAMMARS[profile]["id"]: True
                            },
                            "counterfactual_lex_hits": {
                                TARGETS[counterpart][0]["id"]: False,
                            },
                            "counterfactual_gram_hits": {
                                GRAMMARS[counterpart]["id"]: True
                            },
                        },
                    }
                    path = runs_dir / f"run_{serial:03d}.json"
                    path.write_text(json.dumps(payload), encoding="utf-8")
    return config_path, runs_dir


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def complete_reviewer_packet(
    packet: dict[str, Path],
    *,
    ordinal_override: tuple[int, int] | None = None,
    binary_override: tuple[int, int] | None = None,
) -> None:
    outputs = read_csv(packet["annotation_outputs"])
    for row in outputs:
        for field in (
            "naturalness_rating_1to5",
            "coherence_rating_1to5",
            "scenario_fit_rating_1to5",
            "level_appropriateness_rating_1to5",
        ):
            row[field] = "4"
        row["reviewer_notes"] = "independent output note"
    if ordinal_override is not None:
        row_index, value = ordinal_override
        outputs[row_index]["naturalness_rating_1to5"] = str(value)
    write_csv(packet["annotation_outputs"], outputs)

    targets = read_csv(packet["annotation_targets"])
    for row in targets:
        row["realized"] = row["correct"] = row["natural"] = "1"
        row["reviewer_notes"] = "independent target note"
    if binary_override is not None:
        row_index, value = binary_override
        targets[row_index]["realized"] = str(value)
    write_csv(packet["annotation_targets"], targets)


def test_export_is_balanced_deterministic_and_blinded(tmp_path):
    config_path, runs_dir = make_run_fixture(tmp_path)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first = export_annotations(
        config_path,
        runs_dir=runs_dir,
        output_dir=first_dir,
        sample_per_cell=1,
        seed=41,
    )
    second = export_annotations(
        config_path,
        runs_dir=runs_dir,
        output_dir=second_dir,
        sample_per_cell=1,
        seed=41,
    )

    for relative in (
        "reviewer_R1/annotation_outputs.csv",
        "reviewer_R1/annotation_targets.csv",
        "reviewer_R2/annotation_outputs.csv",
        "reviewer_R2/annotation_targets.csv",
        "private/annotation_key.csv",
        "private/annotation_manifest.json",
    ):
        assert (first_dir / relative).read_bytes() == (second_dir / relative).read_bytes()

    outputs = read_csv(first["annotation_outputs"])
    targets = read_csv(first["annotation_targets"])
    key = read_csv(first["annotation_key"])
    r2_outputs = read_csv(
        first["reviewer_packets"]["R2"]["annotation_outputs"]
    )
    r2_targets = read_csv(
        first["reviewer_packets"]["R2"]["annotation_targets"]
    )
    expected_outputs = len(PROFILES) * len(SCENARIOS) * len(CONDITIONS)
    assert len(outputs) == expected_outputs == first["sampled_outputs"]
    assert len(targets) == len(key) == expected_outputs * 4

    forbidden = {
        "experiment_id",
        "profile",
        "source_profile",
        "counterfactual_profile",
        "condition",
        "index",
        "run_file",
        "intended_role",
        "counterfactual_role",
        "visible_role",
        "visible_lesson_role",
    }
    assert forbidden.isdisjoint(outputs[0])
    assert forbidden.isdisjoint(targets[0])
    for row in outputs:
        assert row["reviewer_id"] == "R1"
        assert row["naturalness_rating_1to5"] == ""
        assert row["coherence_rating_1to5"] == ""
        assert row["scenario_fit_rating_1to5"] == ""
        assert row["level_appropriateness_rating_1to5"] == ""
    for row in targets:
        assert row["reviewer_id"] == "R1"
        assert row["realized"] == row["correct"] == row["natural"] == ""
    assert {row["reviewer_id"] for row in r2_outputs} == {"R2"}
    assert {row["reviewer_id"] for row in r2_targets} == {"R2"}
    assert not (first_dir / "annotation_key.csv").exists()
    assert not (first_dir / "reviewer_R1" / "annotation_key.csv").exists()
    assert not (first_dir / "reviewer_R2" / "annotation_key.csv").exists()

    frozen_annotations = tmp_path / "frozen" / "results" / "annotations"
    excluded = _copy_annotation_artifacts_without_private_key(
        first_dir, frozen_annotations
    )
    assert set(excluded) == {"results/annotations/private/annotation_key.csv"}
    assert (frozen_annotations / "reviewer_R1" / "annotation_outputs.csv").exists()
    assert (frozen_annotations / "reviewer_R2" / "annotation_targets.csv").exists()
    assert (
        frozen_annotations / "private" / "annotation_manifest.json"
    ).exists()
    assert not list(frozen_annotations.rglob("annotation_key.csv"))

    output_metadata = {}
    for row in key:
        metadata = (row["profile"], row["scenario"], row["condition"], row["index"])
        previous = output_metadata.setdefault(row["annotation_id"], metadata)
        assert previous == metadata
        if row["visible_lesson_role"] == "none":
            assert row["visible_role"] == "0"
        elif row["visible_lesson_role"] == "intended":
            assert row["visible_role"] == row["intended_role"]
        else:
            assert row["visible_lesson_role"] == "counterfactual"
            assert row["visible_role"] == row["counterfactual_role"]
    cell_counts = Counter(metadata[:3] for metadata in output_metadata.values())
    assert set(cell_counts.values()) == {1}
    assert len(output_metadata) == expected_outputs


def test_grid_validation_rejects_schema_experiment_and_visible_role_errors(tmp_path):
    config_path, runs_dir = make_run_fixture(tmp_path)
    config = load_config(config_path)
    path = sorted(runs_dir.glob("*.json"))[0]
    original = json.loads(path.read_text(encoding="utf-8"))

    bad_schema = {**original, "schema_version": 1}
    path.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_run_grid(config, runs_dir)

    bad_experiment = {**original, "experiment_id": "other-experiment"}
    path.write_text(json.dumps(bad_experiment), encoding="utf-8")
    with pytest.raises(ValueError, match="experiment_id mismatch"):
        load_run_grid(config, runs_dir)

    bad_visible = {**original, "condition": "full_kg", "visible_lesson": _lesson("P4")}
    path.write_text(json.dumps(bad_visible), encoding="utf-8")
    with pytest.raises(ValueError, match="visible targets do not match intended"):
        load_run_grid(config, runs_dir)


def test_grid_must_be_complete_and_sample_size_must_fit_cell(tmp_path):
    config_path, runs_dir = make_run_fixture(tmp_path)
    config = load_config(config_path)
    sorted(runs_dir.glob("*.json"))[0].unlink()
    with pytest.raises(ValueError, match="incomplete v2 run grid"):
        load_run_grid(config, runs_dir)

    _, complete_runs_dir = make_run_fixture(tmp_path / "complete")
    indexed = load_run_grid(config, complete_runs_dir)
    with pytest.raises(ValueError, match="exceeds configured"):
        sample_balanced(indexed, config, sample_per_cell=4, seed=1)


def test_export_requires_two_distinct_safe_reviewer_ids(tmp_path):
    config_path, runs_dir = make_run_fixture(tmp_path)
    with pytest.raises(ValueError, match="filesystem-safe reviewer ids"):
        export_annotations(
            config_path,
            runs_dir=runs_dir,
            output_dir=tmp_path / "annotations",
            reviewer_ids=("R1", "../private"),
        )


def test_annotation_analysis_builds_agreement_queue_and_final_results(tmp_path):
    config_path, runs_dir = make_run_fixture(tmp_path)
    annotation_dir = tmp_path / "results" / "annotations"
    exported = export_annotations(
        config_path,
        runs_dir=runs_dir,
        output_dir=annotation_dir,
        sample_per_cell=1,
        seed=41,
    )
    complete_reviewer_packet(exported["reviewer_packets"]["R1"])
    complete_reviewer_packet(
        exported["reviewer_packets"]["R2"],
        ordinal_override=(0, 2),
        binary_override=(0, 0),
    )

    output_dir = tmp_path / "results" / "human_results"
    first = analyze_annotations(
        config_path,
        annotation_dir,
        output_dir=output_dir,
        runs_dir=runs_dir,
        bootstrap_iterations=100,
        seed=9,
    )
    assert first["summary"]["analysis_complete"] is False
    assert first["summary"]["unresolved_adjudication_count"] == 2
    queue = read_csv(first["adjudication_queue.csv"])
    assert {row["scope"] for row in queue} == {"output", "target"}
    assert {row["status"] for row in queue} == {"open"}

    agreement = read_csv(first["agreement.csv"])
    rare_binary = next(
        row
        for row in agreement
        if row["scope"] == "target_overall" and row["metric"] == "realized"
    )
    assert rare_binary["primary_statistic"] == "gwet_ac1"
    assert any(row["scope"] == "target_lexical" for row in agreement)
    assert any(row["scope"] == "target_grammatical" for row in agreement)

    for row in queue:
        row["adjudicated_value"] = row["reviewer_1_value"]
        row["adjudication_reason"] = "resolved from rubric evidence"
        row["adjudicator_id"] = "A1"
        row["status"] = "resolved"
    write_csv(first["adjudication_queue.csv"], queue)

    final = analyze_annotations(
        config_path,
        annotation_dir,
        output_dir=output_dir,
        runs_dir=runs_dir,
        bootstrap_iterations=100,
        seed=9,
    )
    assert final["summary"]["analysis_complete"] is True
    assert final["summary"]["unresolved_adjudication_count"] == 0
    assert final["summary"]["comparison_count"] == 4
    assert final["summary"]["secondary_comparison_count"] == 6
    assert final["summary"]["matcher_validation_count"] == 3
    assert final["summary"]["analysis_git_revision"]
    assert set(final["summary"]["analysis_source_sha256"]) == {
        "experiments/analyze_annotations.py",
        "experiments/export_annotations.py",
        "experiments/analyze.py",
        "paper_output/ANNOTATION_GUIDE.md",
        "paper_output/REVIEWER_QUALIFICATIONS.md",
        "paper_output/ANNOTATION_CALIBRATION_LOG.md",
        "paper_output/human_guardrail_role_lock.json",
    }
    assert set(final["summary"]["annotation_inputs"]) == {
        "private/annotation_key.csv",
        "private/annotation_manifest.json",
        "reviewer_R1/annotation_outputs.csv",
        "reviewer_R1/annotation_targets.csv",
        "reviewer_R2/annotation_outputs.csv",
        "reviewer_R2/annotation_targets.csv",
    }
    assert all(row["status"] == "resolved" for row in read_csv(final["adjudication_queue.csv"]))
    decisions = read_csv(final["target_decisions.csv"])
    assert {row["human_target_indicator"] for row in decisions} == {"1"}
    comparisons = read_csv(final["comparisons.csv"])
    assert {row["contrast"] for row in comparisons} == {
        "profile_prompt_minus_cefr_only",
        "target_list_minus_profile_prompt",
        "full_kg_minus_wrong_profile",
        "full_kg_minus_target_list_human_correct_natural",
    }
    assert {row["family"] for row in comparisons} == {"confirmatory_human"}
    assert {row["adjustment"] for row in comparisons} == {"holm"}
    assert {row["claim_role"] for row in comparisons} == {"confirmatory"}
    assert all(row["holm_adjusted_p"] for row in comparisons)
    secondary = read_csv(final["secondary_comparisons.csv"])
    assert {row["analysis_role"] for row in secondary} == {"secondary"}
    assert {
        "full_kg_minus_target_list_human_cs",
        "full_kg_minus_target_list_visible_target_recall",
    }.issubset({row["contrast"] for row in secondary})
    secondary_by_metric = {row["metric"]: row for row in secondary}
    naturalness = secondary_by_metric["naturalness_rating_1to5"]
    assert naturalness["claim_role"] == "guardrail"
    assert naturalness["noninferiority_margin"] == "-0.5"
    assert naturalness["guardrail_status"] in {"noninferior", "not_established"}
    for metric in (
        "coherence_rating_1to5",
        "scenario_fit_rating_1to5",
        "level_appropriateness_rating_1to5",
    ):
        assert secondary_by_metric[metric]["claim_role"] == "exploratory"
        assert secondary_by_metric[metric]["noninferiority_margin"] == ""
        assert secondary_by_metric[metric]["guardrail_status"] == "exploratory"
    assert final["summary"]["ordinal_claim_roles"] == {
        "naturalness_rating_1to5": "guardrail",
        "coherence_rating_1to5": "exploratory",
        "scenario_fit_rating_1to5": "exploratory",
        "level_appropriateness_rating_1to5": "exploratory",
    }
    assert (
        final["summary"]["guardrail_decision_type"]
        == "roles_may_only_be_restricted_not_promoted"
    )
    assert final["summary"]["target_binary_role"] == "confirmatory_outcome_input"
    crosscheck_outcomes = human_outcome_rows(
        final["target_decisions.csv"], exported["annotation_key"]
    )
    write_csv(tmp_path / "results" / "human_outcomes.csv", crosscheck_outcomes)
    write_csv(
        tmp_path / "results" / "confirmatory_comparisons.csv",
        confirmatory_comparison_rows(crosscheck_outcomes, iterations=100, seed=9),
    )
    validate_full_human_evidence(
        config_path,
        tmp_path / "results",
        runs_dir,
        load_config(config_path),
    )

    crosscheck_path = tmp_path / "results" / "confirmatory_comparisons.csv"
    crosscheck_rows = read_csv(crosscheck_path)
    original_crosscheck_rows = [dict(row) for row in crosscheck_rows]
    crosscheck_rows[0]["mean_difference_first_minus_second"] = "999"
    write_csv(crosscheck_path, crosscheck_rows)
    with pytest.raises(ValueError, match="independent point estimate"):
        validate_full_human_evidence(
            config_path,
            tmp_path / "results",
            runs_dir,
            load_config(config_path),
        )
    write_csv(crosscheck_path, original_crosscheck_rows)

    summary_path = final["summary_path"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    original_summary = json.loads(json.dumps(summary))
    summary["analysis_source_sha256"]["experiments/analyze.py"] = "0" * 64
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="human analysis source hashes differ"):
        validate_full_human_evidence(
            config_path,
            tmp_path / "results",
            runs_dir,
            load_config(config_path),
        )

    summary = json.loads(json.dumps(original_summary))
    summary["unresolved_adjudication_count"] = 1
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="adjudication queue is unresolved"):
        validate_full_human_evidence(
            config_path,
            tmp_path / "results",
            runs_dir,
            load_config(config_path),
        )

    summary = json.loads(json.dumps(original_summary))
    summary["ordinal_claim_roles"]["naturalness_rating_1to5"] = "exploratory"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="ordinal claim roles differ"):
        validate_full_human_evidence(
            config_path,
            tmp_path / "results",
            runs_dir,
            load_config(config_path),
        )

    secondary_path = output_dir / "secondary_comparisons.csv"
    secondary_rows = read_csv(secondary_path)
    reduced_secondary_rows = [
        row
        for row in secondary_rows
        if row["contrast"] != "full_kg_minus_target_list_human_cs"
    ]
    write_csv(secondary_path, reduced_secondary_rows)
    summary = json.loads(json.dumps(original_summary))
    summary["secondary_comparison_count"] = len(reduced_secondary_rows)
    summary["human_artifacts"]["secondary_comparisons.csv"] = file_sha256(
        secondary_path
    )
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="secondary comparison contract"):
        validate_full_human_evidence(
            config_path,
            tmp_path / "results",
            runs_dir,
            load_config(config_path),
        )

    changed_secondary_rows = [dict(row) for row in secondary_rows]
    next(
        row
        for row in changed_secondary_rows
        if row["metric"] == "naturalness_rating_1to5"
    )["first_condition"] = "profile_prompt"
    write_csv(secondary_path, changed_secondary_rows)
    summary = json.loads(json.dumps(original_summary))
    summary["human_artifacts"]["secondary_comparisons.csv"] = file_sha256(
        secondary_path
    )
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="secondary comparison contract"):
        validate_full_human_evidence(
            config_path,
            tmp_path / "results",
            runs_dir,
            load_config(config_path),
        )

    write_csv(secondary_path, secondary_rows)
    naturalness_row = next(
        row
        for row in secondary_rows
        if row["metric"] == "naturalness_rating_1to5"
    )
    naturalness_row["guardrail_status"] = (
        "not_established"
        if naturalness_row["guardrail_status"] == "noninferior"
        else "noninferior"
    )
    write_csv(secondary_path, secondary_rows)
    summary = json.loads(json.dumps(original_summary))
    summary["human_artifacts"]["secondary_comparisons.csv"] = file_sha256(
        secondary_path
    )
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="guardrail status mismatch"):
        validate_full_human_evidence(
            config_path,
            tmp_path / "results",
            runs_dir,
            load_config(config_path),
        )


def test_annotation_analysis_rejects_changed_blinded_content(tmp_path):
    config_path, runs_dir = make_run_fixture(tmp_path)
    annotation_dir = tmp_path / "annotations"
    exported = export_annotations(
        config_path,
        runs_dir=runs_dir,
        output_dir=annotation_dir,
        sample_per_cell=1,
        seed=41,
    )
    complete_reviewer_packet(exported["reviewer_packets"]["R1"])
    complete_reviewer_packet(exported["reviewer_packets"]["R2"])
    r2_path = exported["reviewer_packets"]["R2"]["annotation_outputs"]
    rows = read_csv(r2_path)
    rows[0]["dialogue"] = "tampered dialogue"
    write_csv(r2_path, rows)

    with pytest.raises(ValueError, match="blinded content hash changed"):
        analyze_annotations(
            config_path,
            annotation_dir,
            output_dir=tmp_path / "human_results",
            runs_dir=runs_dir,
            bootstrap_iterations=10,
        )


@pytest.mark.parametrize(
    ("packet_field", "mutation"),
    [
        ("annotation_outputs", "reorder"),
        ("annotation_targets", "extra"),
    ],
)
def test_annotation_analysis_requires_exact_reviewer_csv_headers(
    tmp_path, packet_field, mutation
):
    config_path, runs_dir = make_run_fixture(tmp_path)
    annotation_dir = tmp_path / "annotations"
    exported = export_annotations(
        config_path,
        runs_dir=runs_dir,
        output_dir=annotation_dir,
        sample_per_cell=1,
        seed=41,
    )
    complete_reviewer_packet(exported["reviewer_packets"]["R1"])
    complete_reviewer_packet(exported["reviewer_packets"]["R2"])

    path = exported["reviewer_packets"]["R2"][packet_field]
    rows = read_csv(path)
    if mutation == "reorder":
        fields = list(rows[0])
        fields[0], fields[1] = fields[1], fields[0]
        rows = [{field: row[field] for field in fields} for row in rows]
    else:
        for row in rows:
            row["unexpected_column"] = "unexpected"
    write_csv(path, rows)

    with pytest.raises(ValueError, match="header must exactly match"):
        analyze_annotations(
            config_path,
            annotation_dir,
            output_dir=tmp_path / "human_results",
            runs_dir=runs_dir,
            bootstrap_iterations=10,
        )


def test_annotation_analysis_rejects_reviewer_input_drift_after_first_pass(
    tmp_path,
):
    config_path, runs_dir = make_run_fixture(tmp_path)
    annotation_dir = tmp_path / "annotations"
    exported = export_annotations(
        config_path,
        runs_dir=runs_dir,
        output_dir=annotation_dir,
        sample_per_cell=1,
        seed=41,
    )
    complete_reviewer_packet(exported["reviewer_packets"]["R1"])
    complete_reviewer_packet(exported["reviewer_packets"]["R2"])
    output_dir = tmp_path / "human_results"
    analyze_annotations(
        config_path,
        annotation_dir,
        output_dir=output_dir,
        runs_dir=runs_dir,
        bootstrap_iterations=10,
    )

    path = exported["reviewer_packets"]["R2"]["annotation_outputs"]
    rows = read_csv(path)
    rows[0]["reviewer_notes"] = "changed after first analysis"
    write_csv(path, rows)

    with pytest.raises(ValueError, match="changed since the first human-analysis pass"):
        analyze_annotations(
            config_path,
            annotation_dir,
            output_dir=output_dir,
            runs_dir=runs_dir,
            bootstrap_iterations=10,
        )


def test_canonical_guardrail_role_lock_binds_first_pass_inputs_and_protocol():
    inputs = {"reviewer_R1/annotation_outputs.csv": "a" * 64}
    lock = {
        "experiment_id": "canonical-v2",
        "sampled_outputs": 100,
        "sampled_target_decisions_per_reviewer": 790,
        "annotation_inputs": inputs,
        "ordinal_agreement_gate": {
            "bootstrap_iterations": 2000,
            "seed": 20260710,
        },
    }
    validated = {
        "config": {"experiment_id": "canonical-v2"},
        "manifest": {
            "sampled_outputs": 100,
            "sampled_target_decisions": 790,
        },
    }
    assert _validate_guardrail_role_lock_binding(
        lock,
        validated,
        inputs,
        bootstrap_iterations=2000,
        seed=20260710,
    )

    with pytest.raises(ValueError, match="locked first-pass evidence"):
        _validate_guardrail_role_lock_binding(
            lock,
            validated,
            {**inputs, "reviewer_R2/annotation_outputs.csv": "b" * 64},
            bootstrap_iterations=2000,
            seed=20260710,
        )
    with pytest.raises(ValueError, match="locked bootstrap"):
        _validate_guardrail_role_lock_binding(
            lock,
            validated,
            inputs,
            bootstrap_iterations=100,
            seed=20260710,
        )

    noncanonical = {
        **validated,
        "config": {"experiment_id": "synthetic-test"},
    }
    assert not _validate_guardrail_role_lock_binding(
        lock,
        noncanonical,
        {},
        bootstrap_iterations=10,
        seed=1,
    )


def test_guardrail_role_lock_rejects_changed_first_pass_agreement():
    lock = {
        "ordinal_metrics": {
            metric: {"quadratic_weighted_kappa": estimate}
            for metric, estimate in (
                ("naturalness_rating_1to5", 0.63),
                ("coherence_rating_1to5", 0.54),
                ("scenario_fit_rating_1to5", 0.58),
                ("level_appropriateness_rating_1to5", -0.02),
            )
        },
        "target_metrics": {
            metric: {
                "raw_agreement": 0.99,
                "cohen_kappa": 0.98,
                "gwet_ac1": 0.97,
            }
            for metric in (
                "realized",
                "correct",
                "natural",
                "human_target_indicator",
            )
        },
    }
    rows = [
        {
            "scope": "output",
            "metric": metric,
            "quadratic_weighted_kappa": values["quadratic_weighted_kappa"],
        }
        for metric, values in lock["ordinal_metrics"].items()
    ] + [
        {
            "scope": "target_overall",
            "metric": metric,
            **values,
        }
        for metric, values in lock["target_metrics"].items()
    ]
    _validate_guardrail_role_lock_estimates(lock, rows)
    rows[0]["quadratic_weighted_kappa"] = 0.64
    with pytest.raises(ValueError, match="differs from the role lock"):
        _validate_guardrail_role_lock_estimates(lock, rows)


def test_guardrail_noninferiority_requires_ci_to_exceed_margin():
    assert guardrail_noninferiority_status(-0.5, -0.5) == "not_established"
    assert guardrail_noninferiority_status(-0.500001, -0.5) == "not_established"
    assert guardrail_noninferiority_status(-0.499999, -0.5) == "noninferior"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("target_role", "invalid target role"),
        ("bootstrap_seed", "invalid bootstrap protocol"),
        ("promote_exploratory", "role disagrees with kappa"),
    ],
)
def test_guardrail_role_lock_rejects_invalid_protocol_fields(
    tmp_path, monkeypatch, mutation, message
):
    lock = json.loads(
        annotation_module.GUARDRAIL_ROLE_LOCK_PATH.read_text(encoding="utf-8")
    )
    if mutation == "target_role":
        lock["target_binary_role"] = "exploratory"
    elif mutation == "bootstrap_seed":
        lock["ordinal_agreement_gate"]["seed"] += 1
    else:
        coherence = lock["ordinal_metrics"]["coherence_rating_1to5"]
        coherence["quadratic_weighted_kappa"] = 0.75
        coherence["claim_role"] = "guardrail"
    path = tmp_path / "invalid-role-lock.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setattr(annotation_module, "GUARDRAIL_ROLE_LOCK_PATH", path)
    with pytest.raises(ValueError, match=message):
        annotation_module.load_guardrail_role_lock()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("reviewer_id", "R1", "reviewer_id must be consistently"),
        ("naturalness_rating_1to5", "6", "must be an integer in"),
        ("coherence_rating_1to5", "", "must be an integer in"),
    ],
)
def test_annotation_analysis_rejects_reviewer_or_completion_errors(
    tmp_path, field, value, message
):
    config_path, runs_dir = make_run_fixture(tmp_path)
    annotation_dir = tmp_path / "annotations"
    exported = export_annotations(
        config_path,
        runs_dir=runs_dir,
        output_dir=annotation_dir,
        sample_per_cell=1,
        seed=41,
    )
    complete_reviewer_packet(exported["reviewer_packets"]["R1"])
    complete_reviewer_packet(exported["reviewer_packets"]["R2"])
    r2_path = exported["reviewer_packets"]["R2"]["annotation_outputs"]
    rows = read_csv(r2_path)
    rows[0][field] = value
    write_csv(r2_path, rows)

    with pytest.raises(ValueError, match=message):
        analyze_annotations(
            config_path,
            annotation_dir,
            output_dir=tmp_path / "human_results",
            runs_dir=runs_dir,
            bootstrap_iterations=10,
        )


def test_agreement_statistics_cover_perfect_and_prevalence_cases():
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1
    assert cohen_kappa_binary([0, 1, 0, 1], [0, 1, 0, 1]) == 1
    assert gwet_ac1_binary([1, 1, 1, 1], [1, 1, 1, 1]) == 1
