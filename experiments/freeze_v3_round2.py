"""Freeze v3 evidence with the written-rubric selector round-2 gate attached."""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import shutil
import tempfile
from pathlib import Path

import experiments.freeze_v3 as legacy_freezer
from experiments.analyze_v3_frontier_comparison import verify_v3_frontier_final_manifest
from experiments.review_markdown_v3 import (
    PLAIN_REVIEW_FORMAT,
    PLAIN_REVIEW_VERSION,
    TARGET_JUDGMENT_FIELD,
    parse_completed_v3_markdown_against_template,
    validate_v3_adjudication_markdown,
)
from generation.generate import sha256_json
from experiments.run_v3 import file_sha256, load_v3_config
from experiments.run_v3_round2 import (
    LAUNCH_RECEIPT_FILENAME,
    validate_round2_launch_receipt,
)


ROOT = Path(__file__).resolve().parents[1]
# Retain a patchable alias for focused tests while patching the legacy module's
# obsolete selector gate around the actual call.
freeze_v3 = legacy_freezer.freeze_v3
ROUND2_SOURCE_SNAPSHOT = (
    "experiments/prepare_v3_selector_round2.py",
    "experiments/analyze_v3_selector_round2.py",
    "experiments/run_v3_round2.py",
    "experiments/freeze_v3_round2.py",
)
ROUND2_DECISIONS = (
    "paper_output/V3_SELECTOR_REVIEW_RUBRIC.md",
    "paper_output/V3_SELECTOR_REVIEW_GUIDE.md",
)
ROUND2_ANALYSIS_FILES = (
    "summary.json",
    "final_manifest.json",
    "adjudication_queue.json",
    "detail.json",
    "adjudication.html",
    "round2_completion_validation.json",
    "round2_safety_confirmation_queue.json",
    "round2_safety_confirmation.html",
)
ROUND2_OPTIONAL_ANALYSIS_FILES = (
    "round2_adjudication_completed.json",
    "round2_safety_confirmation_completed.json",
)
ROUND2_PACKAGE_FILES = (
    "V3_SELECTOR_REVIEW_RUBRIC.md",
    "v3_frontier_comparison_round2_manifest.json",
    "v3_frontier_comparison_round2_R1.json",
    "v3_frontier_comparison_round2_R1.html",
    "v3_frontier_comparison_round2_R2.json",
    "v3_frontier_comparison_round2_R2.html",
    "completed/README.txt",
    "completed/v3_frontier_comparison_round2_R1_complete.json",
    "completed/v3_frontier_comparison_round2_R2_complete.json",
)


def _preflight_round2_inputs() -> tuple[Path, set[str]]:
    selector_source = ROOT / "results" / "v3-selector-review"
    round2_source = selector_source / "round2"
    discovered = list(round2_source.rglob("*")) if round2_source.is_dir() else []
    if any(path.is_symlink() for path in discovered):
        raise ValueError("round-2 review package must not contain symbolic links")
    actual_package_files = {
        path.relative_to(round2_source).as_posix()
        for path in discovered
        if path.is_file()
    }
    if actual_package_files != set(ROUND2_PACKAGE_FILES):
        missing = sorted(set(ROUND2_PACKAGE_FILES) - actual_package_files)
        extra = sorted(actual_package_files - set(ROUND2_PACKAGE_FILES))
        raise ValueError(
            f"round-2 review package is not a strict evidence set; "
            f"missing={missing}, extra={extra}"
        )
    required = [
        *(selector_source / name for name in ROUND2_ANALYSIS_FILES),
        *(ROOT / relative for relative in ROUND2_SOURCE_SNAPSHOT),
        *(ROOT / relative for relative in ROUND2_DECISIONS),
    ]
    if any(not path.is_file() or path.is_symlink() for path in required):
        raise FileNotFoundError("a required round-2 source/analysis file is missing or linked")
    summary = json.loads((selector_source / "summary.json").read_text(encoding="utf-8"))
    referenced_optional: set[str] = set()
    adjudication = summary.get("round2_adjudication_input")
    if isinstance(adjudication, dict):
        referenced_optional.add(str(adjudication.get("path")))
    safety = summary.get("round2_safety_confirmation")
    if isinstance(safety, dict) and safety.get("confirmation_path") is not None:
        referenced_optional.add(str(safety["confirmation_path"]))
    if not referenced_optional.issubset(set(ROUND2_OPTIONAL_ANALYSIS_FILES)):
        raise ValueError("summary references an unsupported round-2 optional artifact")
    if any(
        not (selector_source / name).is_file()
        or (selector_source / name).is_symlink()
        for name in referenced_optional
    ):
        raise FileNotFoundError("a referenced round-2 optional artifact is missing or linked")
    return selector_source, referenced_optional


def _copy_verified(source: Path, destination: Path, copied: list[tuple[Path, Path]]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    copied.append((source.resolve(), destination.resolve()))


def _freeze_legacy_after_round2_gate(
    config_path: Path,
    staging_root: Path,
    config: dict,
    selector_summary_path: Path,
) -> Path:
    """Call the base freezer after replacing only its obsolete selector gate."""

    selector_summary_path = selector_summary_path.resolve()
    original_gate = legacy_freezer.enforce_v3_selector_review_gate

    def already_enforced(inner_config: dict) -> Path:
        if (
            inner_config.get("stage") != "full"
            or inner_config.get("experiment_id") != config.get("experiment_id")
            or inner_config.get("selector_review_summary_path")
            != config.get("selector_review_summary_path")
        ):
            raise RuntimeError("base freezer parsed a different v3 full configuration")
        return selector_summary_path

    legacy_freezer.enforce_v3_selector_review_gate = already_enforced
    try:
        return freeze_v3(config_path, staging_root)
    finally:
        legacy_freezer.enforce_v3_selector_review_gate = original_gate


def freeze_v3_round2(config_path: Path, destination_root: Path) -> Path:
    """Fail closed on round 2, then extend the frozen source/protocol snapshot."""

    config_path = config_path.resolve()
    config = load_v3_config(config_path)
    destination_root = destination_root.resolve()
    final_target = destination_root / config["experiment_id"]
    if final_target.exists():
        raise FileExistsError(f"refusing to replace frozen v3 evidence: {final_target}")
    receipt_path = validate_round2_launch_receipt(config, config_path)
    if receipt_path.is_symlink():
        raise ValueError("round-2 launch receipt must not be a symbolic link")
    receipt_sha256 = file_sha256(receipt_path)
    selector_source, referenced_optional = _preflight_round2_inputs()

    destination_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(
            prefix=".v3-round2-freeze-", dir=str(destination_root.parent)
        )
    ).resolve()
    moved = False
    try:
        target = _freeze_legacy_after_round2_gate(
            config_path,
            staging_root,
            config,
            selector_source / "summary.json",
        ).resolve()
        if target.parent != staging_root:
            raise RuntimeError("legacy freeze returned a target outside staging")
        post_receipt = validate_round2_launch_receipt(config, config_path)
        if (
            post_receipt.resolve() != receipt_path.resolve()
            or file_sha256(post_receipt) != receipt_sha256
        ):
            raise RuntimeError("round-2 launch receipt changed during freeze")

        copied: list[tuple[Path, Path]] = []
        # The base freezer copied the historical selector directory. Replace the
        # staging copy with the exact confirmatory round-2 file set.
        selector_target = (target / "selector_review").resolve()
        if selector_target.parent != target or not selector_target.is_dir():
            raise RuntimeError("unsafe or missing staged selector-review directory")
        shutil.rmtree(selector_target)
        selector_target.mkdir()
        for relative in ROUND2_PACKAGE_FILES:
            _copy_verified(
                selector_source / "round2" / relative,
                selector_target / "round2" / relative,
                copied,
            )
        for name in ROUND2_ANALYSIS_FILES:
            _copy_verified(selector_source / name, selector_target / name, copied)
        for name in sorted(referenced_optional):
            _copy_verified(selector_source / name, selector_target / name, copied)
        for relative in ROUND2_SOURCE_SNAPSHOT:
            _copy_verified(
                ROOT / relative, target / "source_snapshot" / relative, copied
            )
        for relative in ROUND2_DECISIONS:
            _copy_verified(
                ROOT / relative, target / "decisions" / Path(relative).name, copied
            )
        _copy_verified(
            receipt_path, target / "decisions" / receipt_path.name, copied
        )

        final_receipt = validate_round2_launch_receipt(config, config_path)
        if (
            final_receipt.resolve() != receipt_path.resolve()
            or file_sha256(final_receipt) != receipt_sha256
            or any(file_sha256(source) != file_sha256(destination) for source, destination in copied)
        ):
            raise RuntimeError("round-2 inputs changed while staging frozen evidence")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        for relative, expected_hash in receipt["gate"]["round2_source_sha256"].items():
            if file_sha256(target / "source_snapshot" / relative) != expected_hash:
                raise ValueError(f"frozen round-2 source differs from launch receipt: {relative}")

        manifest_path = target / "MANIFEST.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = sorted(
            path for path in target.rglob("*") if path.is_file() and path != manifest_path
        )
        manifest["files"] = {
            path.relative_to(target).as_posix(): file_sha256(path) for path in files
        }
        manifest["round2_selector_gate_attached"] = True
        manifest["excluded_from_confirmatory_evidence"] = [
            "selector review round 1 (failed calibration diagnostic)",
            "paper_output/v3_selector_calibration_round1_diagnostic.json",
            "results/v3-selector-review-private/round2 (private A/B key)",
        ]
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        verify_v3_round2_frozen_bundle(target)

        destination_root.mkdir(parents=True, exist_ok=True)
        target.rename(final_target)
        moved = True
        return final_target
    finally:
        if staging_root.exists():
            if staging_root.parent != destination_root.parent or not staging_root.name.startswith(
                ".v3-round2-freeze-"
            ):
                raise RuntimeError("refusing to clean an unsafe freeze staging path")
            if moved:
                with contextlib.suppress(OSError):
                    staging_root.rmdir()
            else:
                shutil.rmtree(staging_root)


def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"missing frozen CSV evidence: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _verify_frozen_source_map(
    target: Path, source_map: object, label: str
) -> None:
    if not isinstance(source_map, dict) or not source_map:
        raise ValueError(f"frozen {label} source map is missing")
    snapshot = (target / "source_snapshot").resolve()
    for relative, expected in source_map.items():
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise ValueError(f"frozen {label} source map is invalid")
        path = (snapshot / relative).resolve()
        if (
            not path.is_relative_to(snapshot)
            or not path.is_file()
            or file_sha256(path) != expected
        ):
            raise ValueError(f"frozen {label} source hash mismatch: {relative}")


def _verify_base_v3_evidence_semantics(target: Path) -> dict:
    """Recheck headline generation and human gates from the frozen copy."""

    result_dir = target / "results"
    human_dir = result_dir / "human_results"
    for name in legacy_freezer.REQUIRED_RESULT_FILES_V3:
        if not (result_dir / name).is_file():
            raise FileNotFoundError(f"frozen v3 result is missing {name}")
    for name in legacy_freezer.REQUIRED_HUMAN_FILES_V3:
        if not (human_dir / name).is_file():
            raise FileNotFoundError(f"frozen v3 human result is missing {name}")

    run_paths = sorted((target / "runs").glob("*.json"))
    if len(run_paths) != 800:
        raise ValueError(f"frozen v3 bundle must contain 800 runs, found {len(run_paths)}")
    coordinates: set[tuple[str, str, str, int]] = set()
    response_ids: set[str] = set()
    dialogues: set[str] = set()
    experiment_ids: set[str] = set()
    for path in run_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        generation = legacy_freezer.validate_v3_run_privacy_schema(payload, path)
        provenance = payload.get("run_provenance")
        coordinate = (
            payload.get("profile"),
            payload.get("scenario"),
            payload.get("condition"),
            payload.get("index"),
        )
        if (
            payload.get("schema_version") != 4
            or not isinstance(coordinate[0], str)
            or not isinstance(coordinate[1], str)
            or coordinate[2] not in {"cefr_only", "graph_targets"}
            or isinstance(coordinate[3], bool)
            or not isinstance(coordinate[3], int)
            or not 0 <= coordinate[3] < 5
            or coordinate in coordinates
            or generation.get("finish_reason") != "stop"
            or not isinstance(provenance, dict)
            or not isinstance(payload.get("run_fingerprint"), str)
            or not payload["run_fingerprint"]
        ):
            raise ValueError(f"invalid frozen v3 run record: {path.name}")
        expected_provenance_coordinate = {
            "experiment_id": payload.get("experiment_id"),
            "profile": coordinate[0],
            "scenario": coordinate[1],
            "condition": coordinate[2],
            "index": coordinate[3],
        }
        if provenance.get("coordinate") != expected_provenance_coordinate:
            raise ValueError(f"frozen v3 run has mismatched provenance: {path.name}")
        response_id = generation.get("response_id")
        dialogue = payload.get("dialogue")
        if (
            not isinstance(response_id, str)
            or not response_id
            or response_id in response_ids
            or not isinstance(dialogue, str)
            or not dialogue.strip()
            or dialogue.strip() in dialogues
        ):
            raise ValueError(f"frozen v3 run has duplicate/empty output: {path.name}")
        coordinates.add(coordinate)
        response_ids.add(response_id)
        dialogues.add(dialogue.strip())
        experiment_ids.add(str(payload.get("experiment_id")))
    profiles = {coordinate[0] for coordinate in coordinates}
    scenarios = {coordinate[1] for coordinate in coordinates}
    expected_coordinates = {
        (profile, scenario, condition, index)
        for profile in profiles
        for scenario in scenarios
        for condition in ("cefr_only", "graph_targets")
        for index in range(5)
    }
    if (
        len(profiles) != 8
        or len(scenarios) != 10
        or coordinates != expected_coordinates
        or len(experiment_ids) != 1
    ):
        raise ValueError("frozen v3 runs do not form the complete 8x10x2x5 grid")

    metadata = json.loads((result_dir / "run_metadata.json").read_text(encoding="utf-8"))
    automatic = json.loads((result_dir / "v3_summary.json").read_text(encoding="utf-8"))
    analysis_protocol = json.loads(
        (result_dir / "analysis_protocol.json").read_text(encoding="utf-8")
    )
    _verify_frozen_source_map(
        target, metadata.get("source_sha256"), "generation"
    )
    _verify_frozen_source_map(
        target,
        analysis_protocol.get("analysis_source_sha256"),
        "automatic analysis",
    )
    actual_run_manifest = {path.name: file_sha256(path) for path in run_paths}
    actual_run_manifest_sha256 = sha256_json(actual_run_manifest)
    expected_automatic_artifacts = {
        name: file_sha256(result_dir / name)
        for name in (
            "v3_summary.json",
            "condition_summary.csv",
            "automatic_comparisons.csv",
        )
    }
    raw_rows = _csv_rows(result_dir / "raw.csv")
    exact_values = [int(row["format_exact_12_turn"]) for row in raw_rows]
    if (
        metadata.get("completed_files") != 800
        or metadata.get("total_grid_calls") != 800
        or metadata.get("error_count") != 0
        or metadata.get("experiment_id") not in experiment_ids
        or metadata.get("run_record_manifest") != actual_run_manifest
        or metadata.get("run_record_manifest_sha256")
        != actual_run_manifest_sha256
        or automatic.get("row_count") != 800
        or automatic.get("expected_row_count") != 800
        or automatic.get("format_gate_pass") is not True
        or automatic.get("truncation_gate_pass") is not True
        or automatic.get("run_record_manifest_sha256")
        != actual_run_manifest_sha256
        or analysis_protocol.get("config_sha256")
        != file_sha256(target / "config.yaml")
        or analysis_protocol.get("analysis_artifacts")
        != expected_automatic_artifacts
        or len(raw_rows) != 800
        or sum(exact_values) / len(exact_values) < 0.95
    ):
        raise ValueError("frozen v3 automatic/generation evidence gate failed")

    runtime = json.loads(
        (result_dir / "runtime_cache_duplicate_audit.json").read_text(encoding="utf-8")
    )
    audit_source = target / "source_snapshot" / "experiments" / "audit_v3_runtime.py"
    if (
        runtime.get("status") != "passed"
        or runtime.get("record_count") != 800
        or runtime.get("response_id_duplicates", {}).get("duplicate_excess_count") != 0
        or runtime.get("exact_dialogue_duplicates", {}).get("duplicate_excess_count") != 0
        or runtime.get("normalized_dialogue_duplicates", {}).get("duplicate_excess_count") != 0
        or runtime.get("within_prompt_exact_duplicate_excess_count") != 0
        or runtime.get("cache_accounting_failure_count") != 0
        or runtime.get("finish_reasons") != {"stop": 800}
        or runtime.get("config_sha256") != file_sha256(target / "config.yaml")
        or runtime.get("run_record_manifest_sha256")
        != actual_run_manifest_sha256
        or runtime.get("raw_csv_sha256") != file_sha256(result_dir / "raw.csv")
        or runtime.get("run_metadata_sha256")
        != file_sha256(result_dir / "run_metadata.json")
        or not audit_source.is_file()
        or runtime.get("audit_source_sha256") != file_sha256(audit_source)
    ):
        raise ValueError("frozen v3 runtime/cache/duplicate audit failed")

    review_manifest = legacy_freezer.validate_v3_public_review_manifest(target)
    human_summary = json.loads(
        (human_dir / "human_summary.json").read_text(encoding="utf-8")
    )
    _verify_frozen_source_map(
        target,
        human_summary.get("analysis_source_sha256"),
        "human analysis",
    )
    if review_manifest.get("source_sha256") != human_summary.get(
        "analysis_source_sha256"
    ):
        raise ValueError("frozen review manifest has mismatched analysis sources")

    review_dir = result_dir / "plain_dialogue_review"
    reviews = {
        reviewer_id: parse_completed_v3_markdown_against_template(
            review_dir / "completed" / f"review_{reviewer_id}_completed.md",
            reviewer_id=reviewer_id,
            template_path=review_dir / f"review_{reviewer_id}.md",
        )
        for reviewer_id in ("R1", "R2")
    }
    if reviews["R1"]["public_items"] != reviews["R2"]["public_items"]:
        raise ValueError("frozen R1/R2 Markdown instruments differ in blinded content")
    computed_agreement = legacy_freezer.build_v3_agreement(
        reviews["R1"], reviews["R2"]
    )
    legacy_freezer._validate_csv_rows(
        human_dir / "agreement.csv", computed_agreement, "agreement.csv"
    )
    naturalness_qwk = next(
        float(row["quadratic_weighted_kappa"])
        for row in computed_agreement
        if row["metric"] == "naturalness_rating_1to5"
    )
    target_ac1 = next(
        float(row["gwet_ac1"])
        for row in computed_agreement
        if row["metric"] == "human_target_indicator"
    )
    legacy_freezer._validate_v3_reliability_summary(
        human_summary, naturalness_qwk, target_ac1
    )
    public_items = reviews["R1"]["public_items"]
    item_by_id = {item["annotation_id"]: item for item in public_items}
    target_by_id: dict[str, dict] = {}
    key_by_target: dict[str, dict[str, str]] = {}
    for item in public_items:
        for target_row in item["targets"]:
            target_id = target_row["target_annotation_id"]
            if target_id in target_by_id:
                raise ValueError("frozen Markdown instrument has duplicate target IDs")
            target_by_id[target_id] = target_row
            key_by_target[target_id] = {"annotation_id": item["annotation_id"]}
    if len(item_by_id) != 80 or len(target_by_id) != 480:
        raise ValueError("frozen Markdown instrument has incorrect review coverage")
    recomputed_queue = legacy_freezer.build_v3_adjudication_queue(
        reviews["R1"],
        reviews["R2"],
        {
            "item_by_id": item_by_id,
            "target_by_id": target_by_id,
            "key_by_target": key_by_target,
        },
    )
    queue = json.loads(
        (human_dir / "adjudication_queue.json").read_text(encoding="utf-8")
    )
    if not isinstance(queue, list) or queue != recomputed_queue:
        raise ValueError("frozen v3 adjudication queue differs from public ratings")
    if queue:
        validate_v3_adjudication_markdown(
            review_dir / "completed" / "adjudication_completed.md",
            queue,
            next(iter(experiment_ids)),
        )
    comparisons = {
        row["metric"]: row
        for row in _csv_rows(human_dir / "confirmatory_comparisons.csv")
    }
    outcomes_rows = _csv_rows(human_dir / "human_outcomes.csv")
    target_decision_rows = _csv_rows(human_dir / "human_target_decisions.csv")
    condition_summary_rows = _csv_rows(human_dir / "human_condition_summary.csv")
    secondary_rows = _csv_rows(human_dir / "secondary_comparisons.csv")
    proxy_rows = _csv_rows(human_dir / "automatic_proxy_comparison.csv")
    cs = comparisons.get("human_same_cefr_counterfactual_selectivity")
    naturalness = comparisons.get("naturalness_rating_1to5")
    if not isinstance(cs, dict) or not isinstance(naturalness, dict):
        raise ValueError("frozen v3 confirmatory comparisons are incomplete")
    if (
        cs.get("bootstrap_iterations") != "10000"
        or naturalness.get("bootstrap_iterations") != "10000"
    ):
        raise ValueError("frozen v3 confirmatory bootstrap contract is invalid")
    analysis_seed = human_summary.get("seed")
    if isinstance(analysis_seed, bool) or not isinstance(analysis_seed, int):
        raise ValueError("frozen v3 human analysis seed is invalid")
    recomputed_cs = legacy_freezer.paired_unit_bootstrap(
        outcomes_rows,
        "human_same_cefr_counterfactual_selectivity",
        seed=analysis_seed,
        iterations=int(cs["bootstrap_iterations"]),
    )
    recomputed_cs.update(
        {
            "analysis_role": "confirmatory",
            "decision_rule": "ci95_low_gt_0",
            "gate_pass": recomputed_cs["cluster_bootstrap_ci95_low"] > 0,
        }
    )
    recomputed_naturalness = legacy_freezer.paired_unit_bootstrap(
        outcomes_rows,
        "naturalness_rating_1to5",
        seed=analysis_seed ^ 0x5A17,
        iterations=int(naturalness["bootstrap_iterations"]),
    )
    recomputed_naturalness.update(
        {
            "analysis_role": "confirmatory_guardrail",
            "noninferiority_margin": -0.5,
            "decision_rule": "ci95_low_gt_margin",
            "gate_pass": (
                recomputed_naturalness["cluster_bootstrap_ci95_low"] > -0.5
            ),
        }
    )
    legacy_freezer._validate_csv_rows(
        human_dir / "confirmatory_comparisons.csv",
        [recomputed_cs, recomputed_naturalness],
        "confirmatory_comparisons.csv",
    )
    cs = recomputed_cs
    naturalness = recomputed_naturalness
    if (
        human_summary.get("schema_version") != 4
        or human_summary.get("analysis_complete") is not True
        or human_summary.get("sampled_outputs") != 80
        or human_summary.get("sampled_target_decisions") != 480
        or len(outcomes_rows) != 80
        or len(target_decision_rows) != 480
        or len(computed_agreement) != 5
        or any(
            row.get(TARGET_JUDGMENT_FIELD) not in {"0", "1"}
            for row in target_decision_rows
        )
        or any(
            legacy in row
            for row in target_decision_rows
            for legacy in ("human_realized", "human_correct", "human_natural")
        )
        or len(condition_summary_rows) != 15
        or len(secondary_rows) != 3
        or len(proxy_rows) != 3
        or {row.get("target_kind") for row in proxy_rows}
        != {"overall", "lexical", "grammatical"}
        or any(
            row.get("analysis_role")
            != "automatic_occurrence_vs_combined_human_proxy"
            or row.get("reference_definition")
            != "combined_correct_and_natural"
            or row.get("interpretation")
            != "proxy_concordance_not_matcher_error"
            for row in proxy_rows
        )
        or any(row.get("analysis_role") != "secondary" for row in secondary_rows)
        or any(row.get("claim_role") != "exploratory" for row in secondary_rows)
        or human_summary.get("headline_gate_count") != 2
        or human_summary.get("human_target_decision_count") != 480
        or human_summary.get("human_condition_summary_count") != 15
        or human_summary.get("secondary_comparison_count") != 3
        or human_summary.get("automatic_proxy_comparison_count") != 3
        or human_summary.get("adjudication_queue_count") != len(queue)
        or human_summary.get("unresolved_adjudication_count") != 0
        or human_summary.get("evidence_gate_pass") is not True
        or float(cs["cluster_bootstrap_ci95_low"]) <= 0
        or float(naturalness["cluster_bootstrap_ci95_low"]) <= -0.5
        or human_summary.get("config_sha256")
        != file_sha256(target / "config.yaml")
        or human_summary.get("review_source_format") != PLAIN_REVIEW_FORMAT
        or human_summary.get("review_source_version") != PLAIN_REVIEW_VERSION
        or human_summary.get("review_manifest_sha256")
        != file_sha256(review_dir / legacy_freezer.V3_REVIEW_MANIFEST_FILENAME)
        or any(
            human_summary.get("review_templates", {}).get(reviewer_id)
            != file_sha256(reviews[reviewer_id]["template_path"])
            or human_summary.get("completed_reviews", {}).get(reviewer_id)
            != file_sha256(reviews[reviewer_id]["path"])
            for reviewer_id in ("R1", "R2")
        )
    ):
        raise ValueError("frozen v3 human headline evidence gate failed")
    expected_human_artifacts = {
        name: file_sha256(human_dir / name)
        for name in (
            "agreement.csv",
            "adjudication_queue.json",
            "human_outcomes.csv",
            "human_target_decisions.csv",
            "human_condition_summary.csv",
            "confirmatory_comparisons.csv",
            "secondary_comparisons.csv",
            "automatic_proxy_comparison.csv",
        )
    }
    expected_human_artifacts[legacy_freezer.V3_REVIEW_MANIFEST_FILENAME] = (
        file_sha256(review_dir / legacy_freezer.V3_REVIEW_MANIFEST_FILENAME)
    )
    expected_human_counts = {
        "agreement.csv": len(_csv_rows(human_dir / "agreement.csv")),
        "adjudication_queue.json": len(queue),
        "human_outcomes.csv": len(outcomes_rows),
        "human_target_decisions.csv": len(target_decision_rows),
        "human_condition_summary.csv": len(condition_summary_rows),
        "confirmatory_comparisons.csv": len(comparisons),
        "secondary_comparisons.csv": len(secondary_rows),
        "automatic_proxy_comparison.csv": len(proxy_rows),
        legacy_freezer.V3_REVIEW_MANIFEST_FILENAME: 1,
    }
    if (
        human_summary.get("human_artifacts") != expected_human_artifacts
        or human_summary.get("human_artifact_counts") != expected_human_counts
    ):
        raise ValueError("frozen v3 human artifact hashes are inconsistent")
    return {
        "run_count": len(run_paths),
        "sampled_outputs": human_summary["sampled_outputs"],
        "adjudication_queue_count": len(queue),
        "counterfactual_selectivity_ci95_low": float(
            cs["cluster_bootstrap_ci95_low"]
        ),
        "naturalness_ci95_low": float(naturalness["cluster_bootstrap_ci95_low"]),
    }


def verify_v3_round2_frozen_bundle(target: Path) -> dict:
    """Reject legacy or incomplete frozen bundles lacking the round-2 receipt."""

    target = target.resolve()
    manifest_path = target / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("round2_selector_gate_attached") is not True:
        raise ValueError("frozen bundle has no authoritative round-2 gate marker")
    discovered = [path for path in target.rglob("*") if path != manifest_path]
    if any(path.is_symlink() for path in discovered):
        raise ValueError("frozen round-2 bundle must not contain symbolic links")
    actual_files = {
        path.relative_to(target).as_posix(): file_sha256(path)
        for path in discovered
        if path.is_file()
    }
    if manifest.get("files") != actual_files:
        raise ValueError("frozen round-2 manifest differs from actual files")
    review_manifest_path = (
        target / "results" / "plain_dialogue_review" / "review_manifest.json"
    )
    human_summary_path = (
        target / "results" / "human_results" / "human_summary.json"
    )
    if (
        manifest.get("schema_version") != 4
        or manifest.get("review_manifest")
        != {
            "path": "results/plain_dialogue_review/review_manifest.json",
            "sha256": file_sha256(review_manifest_path),
        }
        or manifest.get("human_summary")
        != {
            "path": "results/human_results/human_summary.json",
            "sha256": file_sha256(human_summary_path),
        }
        or manifest.get("excluded_artifacts")
        != [
            "abandoned dialogue-review HTML applications",
            "duplicated reviewer rubric copies",
            "private pre-review annotation key",
            "reviewer identity/private keys",
            "raw reasoning content",
        ]
    ):
        raise ValueError("frozen v3 top-level manifest lacks public-evidence bindings")

    summary_path = target / "selector_review" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    referenced_optional: set[str] = set()
    adjudication = summary.get("round2_adjudication_input")
    if isinstance(adjudication, dict):
        referenced_optional.add(str(adjudication.get("path")))
    safety = summary.get("round2_safety_confirmation")
    if isinstance(safety, dict) and safety.get("confirmation_path") is not None:
        referenced_optional.add(str(safety["confirmation_path"]))
    expected_selector_files = {
        *(f"round2/{relative}" for relative in ROUND2_PACKAGE_FILES),
        *ROUND2_ANALYSIS_FILES,
        *referenced_optional,
    }
    actual_selector_files = {
        path.relative_to(target / "selector_review").as_posix()
        for path in (target / "selector_review").rglob("*")
        if path.is_file()
    }
    if actual_selector_files != expected_selector_files:
        raise ValueError("frozen selector-review directory is not round-2-only")
    if (
        summary.get("review_round") != 2
        or summary.get("evidence_role")
        != "confirmatory_independent_blinded_review"
        or summary.get("freeze_ready") is not True
    ):
        raise ValueError("frozen selector summary is not valid round-2 evidence")
    verify_v3_frontier_final_manifest(
        target / "selector_review" / "final_manifest.json"
    )

    receipt_path = target / "decisions" / LAUNCH_RECEIPT_FILENAME
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    metadata = json.loads(
        (target / "results" / "run_metadata.json").read_text(encoding="utf-8")
    )
    binding = metadata.get("round2_selector_gate")
    gate = receipt.get("gate")
    if (
        receipt.get("schema_version") != 1
        or receipt.get("status") != "passed"
        or receipt.get("experiment_id") != metadata.get("experiment_id")
        or receipt.get("git_revision") != metadata.get("git_revision")
        or receipt.get("config_sha256") != file_sha256(target / "config.yaml")
        or not isinstance(gate, dict)
        or gate.get("status") != "passed"
        or gate.get("review_round") != 2
        or gate.get("evidence_role")
        != "confirmatory_independent_blinded_review"
        or not isinstance(binding, dict)
        or binding.get("status") != "passed"
        or binding.get("receipt_path") != receipt_path.name
        or binding.get("receipt_sha256") != file_sha256(receipt_path)
        or manifest.get("run_record_manifest_sha256")
        != metadata.get("run_record_manifest_sha256")
    ):
        raise ValueError("frozen run metadata is not bound to its round-2 receipt")

    validation_path = target / "selector_review" / "round2_completion_validation.json"
    safety_queue_path = (
        target / "selector_review" / "round2_safety_confirmation_queue.json"
    )
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    round2_package = target / "selector_review" / "round2"
    completed_hashes = validation.get("completed_review_sha256")
    if (
        validation.get("manifest_sha256")
        != file_sha256(
            round2_package / "v3_frontier_comparison_round2_manifest.json"
        )
        or not isinstance(completed_hashes, dict)
        or any(
            completed_hashes.get(reviewer_id)
            != file_sha256(
                round2_package
                / "completed"
                / f"v3_frontier_comparison_round2_{reviewer_id}_complete.json"
            )
            for reviewer_id in ("R1", "R2")
        )
    ):
        raise ValueError("frozen round-2 package differs from completion validation")
    final_manifest_path = target / "selector_review" / "final_manifest.json"
    expected_gate_hashes = {
        "selector_summary_sha256": file_sha256(summary_path),
        "selector_final_manifest_sha256": file_sha256(final_manifest_path),
        "round2_completion_validation_sha256": file_sha256(validation_path),
        "round2_safety_queue_sha256": file_sha256(safety_queue_path),
        "selector_inventory_sha256": validation.get("selector_inventory_sha256"),
        "rubric": validation.get("rubric"),
    }
    if any(gate.get(field) != value for field, value in expected_gate_hashes.items()):
        raise ValueError("frozen selector evidence differs from its launch receipt")
    safety_confirmation_hash = gate.get("round2_safety_confirmation_sha256")
    safety_confirmation_path = summary.get("round2_safety_confirmation", {}).get(
        "confirmation_path"
    )
    if safety_confirmation_hash is None:
        if safety_confirmation_path is not None:
            raise ValueError("frozen safety confirmation is absent from launch receipt")
    else:
        if (
            not isinstance(safety_confirmation_path, str)
            or Path(safety_confirmation_path).name != safety_confirmation_path
            or file_sha256(target / "selector_review" / safety_confirmation_path)
            != safety_confirmation_hash
        ):
            raise ValueError("frozen safety confirmation differs from launch receipt")
    if summary.get("rubric") != gate.get("rubric"):
        raise ValueError("frozen summary rubric differs from launch receipt")

    sources = gate.get("round2_source_sha256")
    expected_source_keys = {
        "experiments/prepare_v3_selector_round2.py",
        "experiments/analyze_v3_selector_round2.py",
        "experiments/run_v3_round2.py",
    }
    if not isinstance(sources, dict) or set(sources) != expected_source_keys:
        raise ValueError("frozen round-2 receipt has no source hashes")
    snapshot_root = (target / "source_snapshot").resolve()
    for relative, expected_hash in sources.items():
        source = (snapshot_root / relative).resolve()
        if (
            not source.is_relative_to(snapshot_root)
            or not source.is_file()
            or file_sha256(source) != expected_hash
        ):
            raise ValueError(f"frozen round-2 source hash mismatch: {relative}")
    _verify_base_v3_evidence_semantics(target)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config-v3.yaml"))
    parser.add_argument("--destination", default=str(ROOT / "results" / "frozen"))
    parser.add_argument("--verify")
    args = parser.parse_args()
    if args.verify:
        verify_v3_round2_frozen_bundle(Path(args.verify))
        print(f"Verified authoritative v3 round-2 evidence: {Path(args.verify).resolve()}")
        return
    target = freeze_v3_round2(Path(args.config), Path(args.destination))
    print(f"Frozen v3 round-2 evidence: {target}")


if __name__ == "__main__":
    main()
