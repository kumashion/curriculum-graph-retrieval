"""Validate, reconcile, and analyze the two v3 dialogue-review apps."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from experiments.analyze_annotations import (
    cohen_kappa_binary,
    gwet_ac1_binary,
    quadratic_weighted_kappa,
    raw_agreement,
)
from experiments.export_annotations_v3 import (
    DIALOGUE_REVIEW_RUBRIC_FILENAME,
    DIALOGUE_REVIEW_RUBRIC_VERSION,
    _packet_hash,
    v3_annotation_export_source_sha256s,
    v3_dialogue_rubric_metadata,
)
from experiments.run_v3 import file_sha256, load_v3_config
from experiments.review_markdown_v3 import (
    PLAIN_REVIEW_FORMAT,
    PLAIN_REVIEW_VERSION,
    TARGET_JUDGMENT_FIELD,
    adjudication_queue_sha256,
    render_v3_adjudication_markdown,
    validate_completed_v3_markdown_review,
    validate_v3_adjudication_markdown,
)


ROOT = Path(__file__).resolve().parents[1]
ORDINAL_FIELDS = (
    "naturalness_rating_1to5",
    "coherence_rating_1to5",
    "scenario_fit_rating_1to5",
    "level_appropriateness_rating_1to5",
)
DESCRIPTIVE_HUMAN_METRICS = (
    *ORDINAL_FIELDS,
    "human_intended_frontier_recall",
    "human_counterfactual_frontier_recall",
    "human_same_cefr_counterfactual_selectivity",
)
SECONDARY_EXPLORATORY_METRICS = (
    "coherence_rating_1to5",
    "scenario_fit_rating_1to5",
    "level_appropriateness_rating_1to5",
)
NATURALNESS_MARGIN = -0.5
NATURALNESS_QWK_GATE = 0.60
TARGET_AC1_GATE = 0.80
HUMAN_ANALYSIS_SOURCE_FILES_V3 = (
    "experiments/analyze_annotations_v3.py",
    "experiments/export_annotations_v3.py",
    "experiments/analyze_annotations.py",
    "experiments/review_markdown_v3.py",
)


def human_analysis_source_sha256s_v3() -> dict[str, str]:
    return {relative: file_sha256(ROOT / relative) for relative in HUMAN_ANALYSIS_SOURCE_FILES_V3}


def _git_revision() -> str:
    value = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    if not value:
        raise RuntimeError("v3 human analysis Git revision is empty")
    return value


def plain_review_repo_path_v3(config: dict[str, Any]) -> str:
    """Return the public, repository-relative path for the plain instrument."""

    results_raw = config.get("results_raw")
    if not isinstance(results_raw, str) or not results_raw.strip():
        raise ValueError("v3 config results_raw is missing")
    path = Path(results_raw)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("v3 config results_raw must be repository-relative")
    return (path.parent / "plain_dialogue_review").as_posix()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON: {path}") from error


def _index(rows: list[dict[str, Any]], field: str, label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = row.get(field)
        if not isinstance(key, str) or not key or key in indexed:
            raise ValueError(f"{label} has invalid or duplicate {field}: {key!r}")
        indexed[key] = row
    return indexed


def validate_v3_annotation_inputs(
    config_path: Path, annotation_dir: Path
) -> dict[str, Any]:
    config = load_v3_config(config_path)
    if config["stage"] != "full":
        raise ValueError("v3 dialogue annotation requires the full config")
    manifest_path = annotation_dir / "private" / "annotation_manifest.json"
    key_path = annotation_dir / "private" / "annotation_key.json"
    manifest = _read_json(manifest_path)
    key_rows = _read_json(key_path)
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 3
        or manifest.get("experiment_id") != config["experiment_id"]
        or manifest.get("config_sha256") != file_sha256(config_path)
        or manifest.get("seed") != config["seed"]
    ):
        raise ValueError("v3 annotation manifest is not bound to the full config")
    if manifest.get("reviewer_ids") != ["R1", "R2"]:
        raise ValueError("v3 annotation requires distinct R1 and R2 packets")
    if (
        not isinstance(manifest.get("export_git_revision"), str)
        or not manifest["export_git_revision"].strip()
        or manifest.get("export_source_sha256")
        != v3_annotation_export_source_sha256s()
    ):
        raise ValueError("v3 annotation export provenance is invalid")
    if manifest.get("sampled_profile_pair_scenario_units") != 40 or manifest.get("sampled_outputs") != 80:
        raise ValueError("v3 annotation manifest must cover 40 units and 80 outputs")
    if not isinstance(key_rows, list) or len(key_rows) != manifest.get("sampled_target_decisions"):
        raise ValueError("v3 private key count mismatch")
    if file_sha256(key_path) != manifest.get("annotation_key_sha256"):
        raise ValueError("v3 private annotation key changed after export")
    expected_rubric = v3_dialogue_rubric_metadata()
    shared_rubric_path = annotation_dir / DIALOGUE_REVIEW_RUBRIC_FILENAME
    if (
        manifest.get("rubric") != expected_rubric
        or not shared_rubric_path.is_file()
        or file_sha256(shared_rubric_path) != expected_rubric["guide_sha256"]
    ):
        raise ValueError("v3 annotation rubric is not bound to the frozen guide")

    packets: dict[str, dict[str, Any]] = {}
    item_by_id: dict[str, dict[str, Any]] = {}
    target_by_id: dict[str, dict[str, Any]] = {}
    for reviewer_id in manifest["reviewer_ids"]:
        packet_path = annotation_dir / f"reviewer_{reviewer_id}" / "review_packet.json"
        packet = _read_json(packet_path)
        if (
            not isinstance(packet, dict)
            or packet.get("schema_version") != 3
            or packet.get("experiment_id") != config["experiment_id"]
            or packet.get("reviewer_id") != reviewer_id
            or packet.get("instructions_version") != DIALOGUE_REVIEW_RUBRIC_VERSION
            or packet.get("rubric") != expected_rubric
            or packet.get("packet_sha256") != _packet_hash(packet)
        ):
            raise ValueError(f"v3 reviewer packet is invalid: {reviewer_id}")
        declared = manifest["reviewer_files"][reviewer_id]
        app_path = annotation_dir / f"reviewer_{reviewer_id}" / "review_app.html"
        reviewer_rubric_path = (
            annotation_dir / f"reviewer_{reviewer_id}" / DIALOGUE_REVIEW_RUBRIC_FILENAME
        )
        if (
            declared.get("packet")
            != f"reviewer_{reviewer_id}/review_packet.json"
            or declared.get("app") != f"reviewer_{reviewer_id}/review_app.html"
            or declared.get("rubric")
            != f"reviewer_{reviewer_id}/{DIALOGUE_REVIEW_RUBRIC_FILENAME}"
            or file_sha256(packet_path) != declared.get("packet_sha256")
            or not app_path.is_file()
            or file_sha256(app_path) != declared.get("app_sha256")
            or not reviewer_rubric_path.is_file()
            or file_sha256(reviewer_rubric_path) != declared.get("rubric_sha256")
            or declared.get("rubric_sha256") != expected_rubric["guide_sha256"]
        ):
            raise ValueError(f"v3 reviewer packet changed after export: {reviewer_id}")
        if len(packet.get("items", [])) != 80:
            raise ValueError(f"v3 reviewer packet has wrong output count: {reviewer_id}")
        packets[reviewer_id] = packet
        current_items = _index(packet["items"], "annotation_id", f"{reviewer_id} packet")
        if not item_by_id:
            item_by_id = current_items
            target_by_id = _index(
                [target for item in packet["items"] for target in item["targets"]],
                "target_annotation_id",
                f"{reviewer_id} targets",
            )
        elif packet["items"] != packets["R1"]["items"]:
            raise ValueError("R1 and R2 must receive byte-equivalent blinded item content")
    key_by_target = _index(key_rows, "target_annotation_id", "v3 private key")
    if set(key_by_target) != set(target_by_id):
        raise ValueError("v3 private key and reviewer target ids differ")
    if {row.get("annotation_id") for row in key_rows} != set(item_by_id):
        raise ValueError("v3 private key and reviewer output ids differ")
    for row in key_rows:
        roles = (row.get("intended_role"), row.get("counterfactual_role"))
        if roles not in ((1, 0), (0, 1)):
            raise ValueError("v3 target roles must be disjoint and exhaustive")
        if row.get("visible_role") not in (0, 1):
            raise ValueError("v3 visible target role must be binary")
        if (
            type(row.get("automatic_matcher_hit")) is not int
            or row["automatic_matcher_hit"] not in (0, 1)
        ):
            raise ValueError("v3 automatic matcher hit must be binary")
        if (
            row.get("target_kind") not in {"lexical", "grammatical"}
            or row["target_kind"]
            != target_by_id[row["target_annotation_id"]].get("target_kind")
        ):
            raise ValueError("v3 private key target kind is invalid")
    return {
        "config": config,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "key_path": key_path,
        "key_rows": key_rows,
        "key_by_target": key_by_target,
        "packets": packets,
        "item_by_id": item_by_id,
        "target_by_id": target_by_id,
        "rubric": expected_rubric,
        "rubric_path": shared_rubric_path,
    }


def build_v3_agreement(
    first: dict[str, Any], second: dict[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field in ORDINAL_FIELDS:
        ids = sorted(first["outputs"])
        left = [first["outputs"][item][field] for item in ids]
        right = [second["outputs"][item][field] for item in ids]
        value = quadratic_weighted_kappa(left, right)
        seed = int.from_bytes(hashlib.sha256(field.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        estimates = []
        for _ in range(5000):
            indices = [rng.randrange(len(ids)) for _ in ids]
            estimate = quadratic_weighted_kappa(
                [left[index] for index in indices],
                [right[index] for index in indices],
            )
            if math.isfinite(estimate):
                estimates.append(estimate)
        rows.append(
            {
                "scope": "output",
                "metric": field,
                "n": len(ids),
                "raw_agreement": raw_agreement(left, right),
                "within_one_agreement": sum(
                    abs(first_value - second_value) <= 1
                    for first_value, second_value in zip(left, right)
                )
                / len(ids),
                "quadratic_weighted_kappa": value,
                "qwk_bootstrap_ci95_low": (
                    _percentile(estimates, 0.025) if estimates else ""
                ),
                "qwk_bootstrap_ci95_high": (
                    _percentile(estimates, 0.975) if estimates else ""
                ),
                "bootstrap_iterations": 5000,
                "cohen_kappa": "",
                "gwet_ac1": "",
                "positive_rate": "",
            }
        )
    ids = sorted(first["targets"])
    left = [first["targets"][item][TARGET_JUDGMENT_FIELD] for item in ids]
    right = [second["targets"][item][TARGET_JUDGMENT_FIELD] for item in ids]
    kappa = cohen_kappa_binary(left, right)
    rows.append(
        {
            "scope": "target",
            "metric": TARGET_JUDGMENT_FIELD,
            "n": len(ids),
            "raw_agreement": raw_agreement(left, right),
            "within_one_agreement": "",
            "quadratic_weighted_kappa": "",
            "qwk_bootstrap_ci95_low": "",
            "qwk_bootstrap_ci95_high": "",
            "bootstrap_iterations": "",
            "cohen_kappa": "" if math.isnan(kappa) else kappa,
            "gwet_ac1": gwet_ac1_binary(left, right),
            "positive_rate": (sum(left) + sum(right)) / (2 * len(ids)),
        }
    )
    return rows


def build_v3_adjudication_queue(
    first: dict[str, Any],
    second: dict[str, Any],
    validated: dict[str, Any],
) -> list[dict[str, Any]]:
    queue: list[dict[str, Any]] = []
    for annotation_id in sorted(first["outputs"]):
        item = validated["item_by_id"][annotation_id]
        for field in ORDINAL_FIELDS:
            left, right = first["outputs"][annotation_id][field], second["outputs"][annotation_id][field]
            if abs(left - right) >= 2:
                queue.append(
                    {
                        "queue_id": f"output::{annotation_id}::{field}",
                        "scope": "output",
                        "item_id": annotation_id,
                        "metric": field,
                        "r1_value": left,
                        "r2_value": right,
                        "lower": 1,
                        "upper": 5,
                        "context": {"scenario": item["scenario"], "dialogue": item["dialogue"]},
                    }
                )
    for target_id in sorted(first["targets"]):
        target = validated["target_by_id"][target_id]
        annotation_id = validated["key_by_target"][target_id]["annotation_id"]
        item = validated["item_by_id"][annotation_id]
        left = first["targets"][target_id][TARGET_JUDGMENT_FIELD]
        right = second["targets"][target_id][TARGET_JUDGMENT_FIELD]
        if left != right:
            queue.append(
                {
                    "queue_id": f"target::{target_id}::{TARGET_JUDGMENT_FIELD}",
                    "scope": "target",
                    "item_id": target_id,
                    "metric": TARGET_JUDGMENT_FIELD,
                    "r1_value": left,
                    "r2_value": right,
                    "lower": 0,
                    "upper": 1,
                    "context": {
                        "scenario": item["scenario"],
                        "dialogue": item["dialogue"],
                        "target_label": target["target_label"],
                        "target_gloss": target.get("target_gloss", ""),
                    },
                }
            )
    return queue


def _final_value(
    scope: str,
    item_id: str,
    metric: str,
    first: int,
    second: int,
    resolutions: dict[str, dict[str, Any]],
) -> float:
    queue_id = f"{scope}::{item_id}::{metric}"
    if queue_id in resolutions:
        return float(resolutions[queue_id]["adjudicated_value"])
    return (first + second) / 2


def build_v3_human_target_decisions(
    validated: dict[str, Any],
    first: dict[str, Any],
    second: dict[str, Any],
    resolutions: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return one provenance-rich final human decision per blinded target."""

    decisions: list[dict[str, Any]] = []
    for key in sorted(
        validated["key_rows"], key=lambda row: row["target_annotation_id"]
    ):
        target_id = key["target_annotation_id"]
        public = validated["target_by_id"][target_id]
        value = _final_value(
            "target",
            target_id,
            TARGET_JUDGMENT_FIELD,
            first["targets"][target_id][TARGET_JUDGMENT_FIELD],
            second["targets"][target_id][TARGET_JUDGMENT_FIELD],
            resolutions,
        )
        if value not in (0, 1):
            raise ValueError(
                f"{target_id}/{TARGET_JUDGMENT_FIELD} is an unresolved binary disagreement"
            )
        decisions.append(
            {
                "target_annotation_id": target_id,
                "annotation_id": key["annotation_id"],
                "experiment_id": key["experiment_id"],
                "pair_id": key["pair_id"],
                "unit_id": key["unit_id"],
                "profile": key["profile"],
                "counterfactual_profile": key["counterfactual_profile"],
                "scenario": key["scenario"],
                "condition": key["condition"],
                "index": key["index"],
                "run_file": key["run_file"],
                "target_id": key["target_id"],
                "target_kind": key["target_kind"],
                "target_label": public["target_label"],
                "target_gloss": public.get("target_gloss", ""),
                "intended_role": key["intended_role"],
                "counterfactual_role": key["counterfactual_role"],
                "visible_role": key["visible_role"],
                "automatic_matcher_hit": key["automatic_matcher_hit"],
                TARGET_JUDGMENT_FIELD: int(value),
            }
        )
    return decisions


def build_v3_human_outcomes(
    validated: dict[str, Any],
    first: dict[str, Any],
    second: dict[str, Any],
    resolutions: dict[str, dict[str, Any]],
    *,
    target_decisions: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    decisions = target_decisions or build_v3_human_target_decisions(
        validated, first, second, resolutions
    )
    key_by_output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in decisions:
        key_by_output[row["annotation_id"]].append(row)
    outcomes = []
    for annotation_id in sorted(validated["item_by_id"]):
        targets = key_by_output[annotation_id]
        metadata = targets[0]
        intended = mean(row["human_target_indicator"] for row in targets if row["intended_role"] == 1)
        counterfactual = mean(row["human_target_indicator"] for row in targets if row["counterfactual_role"] == 1)
        visible_values = [row["human_target_indicator"] for row in targets if row["visible_role"] == 1]
        ordinal = {
            field: _final_value(
                "output",
                annotation_id,
                field,
                first["outputs"][annotation_id][field],
                second["outputs"][annotation_id][field],
                resolutions,
            )
            for field in ORDINAL_FIELDS
        }
        outcomes.append(
            {
                "annotation_id": annotation_id,
                "pair_id": metadata["pair_id"],
                "unit_id": metadata["unit_id"],
                "profile": metadata["profile"],
                "counterfactual_profile": metadata["counterfactual_profile"],
                "scenario": metadata["scenario"],
                "condition": metadata["condition"],
                "index": metadata["index"],
                **ordinal,
                "human_intended_frontier_recall": intended,
                "human_counterfactual_frontier_recall": counterfactual,
                "human_same_cefr_counterfactual_selectivity": intended - counterfactual,
                "human_correct_natural_target_realization": (
                    mean(visible_values) if visible_values else None
                ),
            }
        )
    return outcomes


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def paired_unit_bootstrap(
    outcomes: list[dict[str, Any]], metric: str, *, seed: int, iterations: int = 10000
) -> dict[str, Any]:
    by_unit: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in outcomes:
        by_unit[row["unit_id"]][row["condition"]] = row
    effects: dict[tuple[str, str], float] = {}
    for unit_id, conditions in by_unit.items():
        if set(conditions) != {"cefr_only", "graph_targets"}:
            raise ValueError(f"v3 human unit is not condition-paired: {unit_id}")
        graph_row = conditions["graph_targets"]
        baseline_row = conditions["cefr_only"]
        if (
            graph_row["pair_id"] != baseline_row["pair_id"]
            or graph_row["scenario"] != baseline_row["scenario"]
        ):
            raise ValueError(f"v3 human unit metadata differs by condition: {unit_id}")
        coordinate = (graph_row["pair_id"], graph_row["scenario"])
        if coordinate in effects:
            raise ValueError(f"duplicate v3 human pair-scenario unit: {coordinate}")
        effects[coordinate] = (
            float(conditions["graph_targets"][metric])
            - float(conditions["cefr_only"][metric])
        )
    if len(effects) != 40:
        raise ValueError(f"v3 human contrast requires 40 pair-scenario units, found {len(effects)}")
    pair_ids = sorted({pair_id for pair_id, _ in effects})
    scenarios = sorted({scenario for _, scenario in effects})
    if len(pair_ids) != 4 or len(scenarios) != 10 or set(effects) != {
        (pair_id, scenario) for pair_id in pair_ids for scenario in scenarios
    }:
        raise ValueError("v3 human contrast must form a complete 4-pair by 10-scenario design")
    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        sampled_pairs = [rng.choice(pair_ids) for _ in pair_ids]
        sampled_scenarios = [rng.choice(scenarios) for _ in scenarios]
        estimates.append(
            mean(
                effects[(pair_id, scenario)]
                for pair_id in sampled_pairs
                for scenario in sampled_scenarios
            )
        )
    return {
        "contrast": "graph_targets_minus_cefr_only",
        "metric": metric,
        "mean_difference_first_minus_second": mean(effects.values()),
        "cluster_bootstrap_ci95_low": _percentile(estimates, 0.025),
        "cluster_bootstrap_ci95_high": _percentile(estimates, 0.975),
        "cluster_count": len(effects),
        "pair_cluster_count": len(pair_ids),
        "scenario_cluster_count": len(scenarios),
        "bootstrap_design": "crossed_pair_and_scenario_cluster_resampling",
        "bootstrap_iterations": iterations,
        "seed": seed,
    }


def _stable_seed(seed: int, *parts: str) -> int:
    digest = hashlib.sha256(
        "::".join((str(seed), *parts)).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _crossed_condition_bootstrap(
    outcomes: list[dict[str, Any]],
    condition: str,
    metric: str,
    *,
    seed: int,
    iterations: int,
) -> dict[str, Any]:
    values: dict[tuple[str, str], float] = {}
    for row in outcomes:
        if row["condition"] != condition or row.get(metric) is None:
            continue
        coordinate = (row["pair_id"], row["scenario"])
        if coordinate in values:
            raise ValueError(f"duplicate v3 human condition coordinate: {coordinate}")
        values[coordinate] = float(row[metric])
    pair_ids = sorted({pair_id for pair_id, _ in values})
    scenarios = sorted({scenario for _, scenario in values})
    if len(pair_ids) != 4 or len(scenarios) != 10 or set(values) != {
        (pair_id, scenario) for pair_id in pair_ids for scenario in scenarios
    }:
        raise ValueError(
            f"v3 human condition summary must form a complete 4-by-10 design: "
            f"{condition}/{metric}"
        )
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(iterations):
        sampled_pairs = [rng.choice(pair_ids) for _ in pair_ids]
        sampled_scenarios = [rng.choice(scenarios) for _ in scenarios]
        estimates.append(
            mean(
                values[(pair_id, scenario)]
                for pair_id in sampled_pairs
                for scenario in sampled_scenarios
            )
        )
    return {
        "condition": condition,
        "metric": metric,
        "mean": mean(values.values()),
        "cluster_bootstrap_ci95_low": _percentile(estimates, 0.025),
        "cluster_bootstrap_ci95_high": _percentile(estimates, 0.975),
        "n_outputs": len(values),
        "pair_cluster_count": len(pair_ids),
        "scenario_cluster_count": len(scenarios),
        "bootstrap_design": "crossed_pair_and_scenario_cluster_resampling",
        "bootstrap_iterations": iterations,
        "seed": seed,
        "analysis_role": "descriptive_human",
    }


def build_v3_human_condition_summary(
    outcomes: list[dict[str, Any]],
    *,
    seed: int,
    iterations: int = 10000,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for condition in ("cefr_only", "graph_targets"):
        metrics = list(DESCRIPTIVE_HUMAN_METRICS)
        if condition == "graph_targets":
            metrics.append("human_correct_natural_target_realization")
        for metric in metrics:
            metric_seed = _stable_seed(seed, "condition_summary", condition, metric)
            rows.append(
                _crossed_condition_bootstrap(
                    outcomes,
                    condition,
                    metric,
                    seed=metric_seed,
                    iterations=iterations,
                )
            )
    return rows


def build_v3_secondary_comparisons(
    outcomes: list[dict[str, Any]],
    *,
    seed: int,
    iterations: int = 10000,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in SECONDARY_EXPLORATORY_METRICS:
        row = paired_unit_bootstrap(
            outcomes,
            metric,
            seed=_stable_seed(seed, "secondary", metric),
            iterations=iterations,
        )
        row.update(
            {
                "analysis_role": "secondary",
                "claim_role": "exploratory",
                "evidence_gate": False,
                "decision_rule": "none_exploratory",
            }
        )
        rows.append(row)
    return rows


def build_v3_automatic_proxy_comparison(
    target_decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    observations: list[tuple[str, int, int]] = []
    for row in target_decisions:
        automatic = row.get("automatic_matcher_hit")
        human = row.get("human_target_indicator")
        if (
            type(automatic) is not int
            or automatic not in (0, 1)
            or type(human) is not int
            or human not in (0, 1)
        ):
            raise ValueError(
                "automatic proxy comparison requires binary automatic and human hits"
            )
        kind = row.get("target_kind")
        if kind not in {"lexical", "grammatical"}:
            raise ValueError("automatic proxy comparison target kind is invalid")
        observations.append((kind, automatic, human))

    def ratio(numerator: int, denominator: int) -> float | str:
        return "" if denominator == 0 else numerator / denominator

    rows: list[dict[str, Any]] = []
    for kind in ("overall", "lexical", "grammatical"):
        selected = (
            observations
            if kind == "overall"
            else [row for row in observations if row[0] == kind]
        )
        if not selected:
            raise ValueError(
                f"automatic proxy comparison has no {kind} target decisions"
            )
        tp = sum(auto == 1 and human == 1 for _, auto, human in selected)
        fp = sum(auto == 1 and human == 0 for _, auto, human in selected)
        fn = sum(auto == 0 and human == 1 for _, auto, human in selected)
        tn = sum(auto == 0 and human == 0 for _, auto, human in selected)
        precision = ratio(tp, tp + fp)
        recall = ratio(tp, tp + fn)
        f1 = (
            ""
            if precision == "" or recall == "" or precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )
        rows.append(
            {
                "target_kind": kind,
                "analysis_role": "automatic_occurrence_vs_combined_human_proxy",
                "reference_definition": "combined_correct_and_natural",
                "interpretation": "proxy_concordance_not_matcher_error",
                "n": len(selected),
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "true_negative": tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "raw_agreement": (tp + tn) / len(selected),
            }
        )
    return rows


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError(f"cannot write empty v3 human result: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_v3_review_manifest(
    *,
    validated: dict[str, Any],
    config_path: Path,
    annotation_dir: Path,
    reviews: dict[str, dict[str, Any]],
    queue: list[dict[str, Any]],
    adjudication_template_path: Path | None,
    adjudication_completed_path: Path | None,
) -> dict[str, Any]:
    """Build the compact public review-instrument/provenance manifest."""

    return {
        "schema_version": 1,
        "experiment_id": validated["config"]["experiment_id"],
        "instrument_format": PLAIN_REVIEW_FORMAT,
        "instrument_version": PLAIN_REVIEW_VERSION,
        "target_judgment": {
            "field": TARGET_JUDGMENT_FIELD,
            "type": "binary",
            "positive_definition": "present_correct_and_natural_in_context",
            "component_judgments_collected": False,
        },
        "reviewer_attestation_required": False,
        "verification_scope": {
            "raw_review_to_condition_mapping_requires_private_key": True,
            "published_adjudicated_outcomes_include_unblinded_mapping": True,
            "aggregate_statistics_recomputable_from_published_outcomes": True,
        },
        "reviewer_ids": ["R1", "R2"],
        "reviewed_item_count_per_reviewer": 80,
        "reviewed_target_count_per_reviewer": 480,
        "review_templates": {
            reviewer_id: file_sha256(reviews[reviewer_id]["template_path"])
            for reviewer_id in ("R1", "R2")
        },
        "completed_reviews": {
            reviewer_id: file_sha256(reviews[reviewer_id]["path"])
            for reviewer_id in ("R1", "R2")
        },
        "adjudication": {
            "queue_count": len(queue),
            "queue_sha256": adjudication_queue_sha256(queue),
            "template_sha256": (
                file_sha256(adjudication_template_path)
                if adjudication_template_path is not None
                else None
            ),
            "completed_sha256": (
                file_sha256(adjudication_completed_path)
                if adjudication_completed_path is not None
                else None
            ),
        },
        "internal_provenance_binding": {
            "config_sha256": file_sha256(config_path),
            "annotation_manifest_sha256": file_sha256(validated["manifest_path"]),
            "annotation_key_sha256": file_sha256(validated["key_path"]),
            "review_packet_file_sha256": {
                reviewer_id: file_sha256(
                    annotation_dir
                    / f"reviewer_{reviewer_id}"
                    / "review_packet.json"
                )
                for reviewer_id in ("R1", "R2")
            },
            "review_packet_payload_sha256": {
                reviewer_id: validated["packets"][reviewer_id]["packet_sha256"]
                for reviewer_id in ("R1", "R2")
            },
        },
        "source_git_revision": _git_revision(),
        "source_sha256": human_analysis_source_sha256s_v3(),
    }


def analyze_v3_annotations(
    config_path: Path,
    annotation_dir: Path,
    *,
    result_dir: Path | None = None,
    plain_review_dir: Path | None = None,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    annotation_dir = annotation_dir.resolve()
    resolved_plain_reviews = (
        plain_review_dir.resolve()
        if plain_review_dir is not None
        else annotation_dir.parent / "plain_dialogue_review"
    )
    validated = validate_v3_annotation_inputs(config_path, annotation_dir)
    public_plain_review_dir = plain_review_repo_path_v3(validated["config"])
    completed = resolved_plain_reviews / "completed"
    reviews = {
        reviewer_id: validate_completed_v3_markdown_review(
            completed / f"review_{reviewer_id}_completed.md",
            reviewer_id=reviewer_id,
            template_path=resolved_plain_reviews / f"review_{reviewer_id}.md",
            packet=validated["packets"][reviewer_id],
        )
        for reviewer_id in ("R1", "R2")
    }
    agreement = build_v3_agreement(reviews["R1"], reviews["R2"])
    queue = build_v3_adjudication_queue(
        reviews["R1"], reviews["R2"], validated
    )
    output = (
        result_dir.resolve()
        if result_dir is not None
        else (ROOT / validated["config"]["results_raw"]).parent / "human_results"
    )
    output.mkdir(parents=True, exist_ok=True)
    # Remove only fixed, schema-superseded outputs from earlier local runs.
    for obsolete_name in (
        "matcher_validation.csv",
        "adjudication_app.html",
        "v3_adjudication_completed.json",
    ):
        (output / obsolete_name).unlink(missing_ok=True)
    _write_csv(agreement, output / "agreement.csv")
    (output / "adjudication_queue.json").write_text(
        json.dumps(queue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    queue_hash = adjudication_queue_sha256(queue)
    adjudication_template_path = output / "adjudication.md" if queue else None
    if adjudication_template_path is not None:
        adjudication_template_path.write_text(
            render_v3_adjudication_markdown(
                queue, validated["config"]["experiment_id"], queue_hash
            ),
            encoding="utf-8",
        )
    adjudication_path = completed / "adjudication_completed.md"
    if queue and not adjudication_path.is_file():
        review_manifest = build_v3_review_manifest(
            validated=validated,
            config_path=config_path,
            annotation_dir=annotation_dir,
            reviews=reviews,
            queue=queue,
            adjudication_template_path=adjudication_template_path,
            adjudication_completed_path=None,
        )
        review_manifest_path = output / "review_manifest.json"
        review_manifest_path.write_text(
            json.dumps(review_manifest, indent=2) + "\n", encoding="utf-8"
        )
        summary = {
            "schema_version": 4,
            "experiment_id": validated["config"]["experiment_id"],
            "analysis_complete": False,
            "review_source_format": PLAIN_REVIEW_FORMAT,
            "review_source_version": PLAIN_REVIEW_VERSION,
            "plain_review_dir": public_plain_review_dir,
            "review_templates": review_manifest["review_templates"],
            "completed_reviews": review_manifest["completed_reviews"],
            "agreement_row_count": len(agreement),
            "adjudication_queue_count": len(queue),
            "unresolved_adjudication_count": len(queue),
            "adjudication_queue_sha256": queue_hash,
            "adjudication_markdown": (
                Path(validated["config"]["results_raw"]).parent
                / "human_results"
                / "adjudication.md"
            ).as_posix(),
            "review_manifest_sha256": file_sha256(review_manifest_path),
            "analysis_git_revision": review_manifest["source_git_revision"],
            "human_artifact_counts": {
                "agreement.csv": len(agreement),
                "adjudication_queue.json": len(queue),
                "adjudication.md": len(queue),
                "review_manifest.json": 1,
            },
            "human_artifacts": {
                name: file_sha256(output / name)
                for name in (
                    "agreement.csv",
                    "adjudication_queue.json",
                    "adjudication.md",
                    "review_manifest.json",
                )
            },
        }
        (output / "human_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary
    resolutions = (
        validate_v3_adjudication_markdown(
            adjudication_path, queue, validated["config"]["experiment_id"]
        )
        if queue
        else {}
    )
    target_decisions = build_v3_human_target_decisions(
        validated, reviews["R1"], reviews["R2"], resolutions
    )
    outcomes = build_v3_human_outcomes(
        validated,
        reviews["R1"],
        reviews["R2"],
        resolutions,
        target_decisions=target_decisions,
    )
    cs = paired_unit_bootstrap(
        outcomes,
        "human_same_cefr_counterfactual_selectivity",
        seed=int(validated["manifest"]["seed"]),
    )
    naturalness = paired_unit_bootstrap(
        outcomes,
        "naturalness_rating_1to5",
        seed=int(validated["manifest"]["seed"]) ^ 0x5A17,
    )
    cs.update(
        {
            "analysis_role": "confirmatory",
            "decision_rule": "ci95_low_gt_0",
            "gate_pass": cs["cluster_bootstrap_ci95_low"] > 0,
        }
    )
    naturalness.update(
        {
            "analysis_role": "confirmatory_guardrail",
            "noninferiority_margin": NATURALNESS_MARGIN,
            "decision_rule": "ci95_low_gt_margin",
            "gate_pass": naturalness["cluster_bootstrap_ci95_low"] > NATURALNESS_MARGIN,
        }
    )
    comparisons = [cs, naturalness]
    condition_summary = build_v3_human_condition_summary(
        outcomes, seed=int(validated["manifest"]["seed"])
    )
    secondary_comparisons = build_v3_secondary_comparisons(
        outcomes, seed=int(validated["manifest"]["seed"])
    )
    automatic_proxy_comparison = build_v3_automatic_proxy_comparison(
        target_decisions
    )
    _write_csv(outcomes, output / "human_outcomes.csv")
    _write_csv(target_decisions, output / "human_target_decisions.csv")
    _write_csv(condition_summary, output / "human_condition_summary.csv")
    _write_csv(comparisons, output / "confirmatory_comparisons.csv")
    _write_csv(secondary_comparisons, output / "secondary_comparisons.csv")
    _write_csv(
        automatic_proxy_comparison, output / "automatic_proxy_comparison.csv"
    )
    naturalness_row = next(
        row for row in agreement if row["metric"] == "naturalness_rating_1to5"
    )
    target_row = next(
        row for row in agreement if row["metric"] == "human_target_indicator"
    )
    naturalness_qwk = float(naturalness_row["quadratic_weighted_kappa"])
    target_ac1 = float(target_row["gwet_ac1"])
    reviewer_benchmarks_met = (
        math.isfinite(naturalness_qwk)
        and naturalness_qwk >= NATURALNESS_QWK_GATE
        and target_ac1 >= TARGET_AC1_GATE
    )
    review_manifest = build_v3_review_manifest(
        validated=validated,
        config_path=config_path,
        annotation_dir=annotation_dir,
        reviews=reviews,
        queue=queue,
        adjudication_template_path=adjudication_template_path,
        adjudication_completed_path=(adjudication_path if queue else None),
    )
    review_manifest_path = output / "review_manifest.json"
    review_manifest_path.write_text(
        json.dumps(review_manifest, indent=2) + "\n", encoding="utf-8"
    )
    human_artifact_names = [
        "agreement.csv",
        "adjudication_queue.json",
        "human_outcomes.csv",
        "human_target_decisions.csv",
        "human_condition_summary.csv",
        "confirmatory_comparisons.csv",
        "secondary_comparisons.csv",
        "automatic_proxy_comparison.csv",
        "review_manifest.json",
    ]
    summary = {
        "schema_version": 4,
        "experiment_id": validated["config"]["experiment_id"],
        "seed": validated["config"]["seed"],
        "analysis_complete": True,
        "review_source_format": PLAIN_REVIEW_FORMAT,
        "review_source_version": PLAIN_REVIEW_VERSION,
        "plain_review_dir": public_plain_review_dir,
        "reviewer_ids": ["R1", "R2"],
        "sampled_profile_pair_scenario_units": 40,
        "sampled_outputs": len(outcomes),
        "sampled_target_decisions": len(validated["key_rows"]),
        "agreement_row_count": len(agreement),
        "adjudication_queue_count": len(queue),
        "unresolved_adjudication_count": 0,
        "human_outcome_count": len(outcomes),
        "human_target_decision_count": len(target_decisions),
        "human_condition_summary_count": len(condition_summary),
        "confirmatory_comparison_count": len(comparisons),
        "secondary_comparison_count": len(secondary_comparisons),
        "automatic_proxy_comparison_count": len(automatic_proxy_comparison),
        "headline_gate_count": 2,
        "naturalness_qwk": naturalness_qwk,
        "naturalness_qwk_gate": NATURALNESS_QWK_GATE,
        "target_indicator_ac1": target_ac1,
        "target_indicator_ac1_gate": TARGET_AC1_GATE,
        "reviewer_agreement_benchmarks_met": reviewer_benchmarks_met,
        "reviewer_repeat_review_required": False,
        "counterfactual_selectivity_gate_pass": cs["gate_pass"],
        "naturalness_noninferiority_gate_pass": naturalness["gate_pass"],
        "evidence_gate_pass": bool(
            cs["gate_pass"] and naturalness["gate_pass"]
        ),
        "annotation_manifest_sha256": file_sha256(validated["manifest_path"]),
        "annotation_key_sha256": file_sha256(validated["key_path"]),
        "review_templates": review_manifest["review_templates"],
        "completed_reviews": review_manifest["completed_reviews"],
        "review_manifest_sha256": file_sha256(review_manifest_path),
        "adjudication_queue_sha256": queue_hash,
        "adjudication_sha256": (
            file_sha256(adjudication_path) if queue else None
        ),
        "config_sha256": file_sha256(config_path),
        "analysis_git_revision": review_manifest["source_git_revision"],
        "analysis_source_sha256": human_analysis_source_sha256s_v3(),
        "human_artifact_counts": {
            "agreement.csv": len(agreement),
            "adjudication_queue.json": len(queue),
            "human_outcomes.csv": len(outcomes),
            "human_target_decisions.csv": len(target_decisions),
            "human_condition_summary.csv": len(condition_summary),
            "confirmatory_comparisons.csv": len(comparisons),
            "secondary_comparisons.csv": len(secondary_comparisons),
            "automatic_proxy_comparison.csv": len(automatic_proxy_comparison),
            "review_manifest.json": 1,
        },
        "human_artifacts": {
            name: file_sha256(output / name)
            for name in human_artifact_names
        },
    }
    (output / "human_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config-v3.yaml"))
    parser.add_argument("--annotations")
    parser.add_argument("--plain-reviews")
    parser.add_argument("--result-dir")
    args = parser.parse_args()
    config = load_v3_config(Path(args.config))
    annotations = Path(args.annotations) if args.annotations else (ROOT / config["results_raw"]).parent / "annotations"
    summary = analyze_v3_annotations(
        Path(args.config),
        annotations,
        result_dir=Path(args.result_dir) if args.result_dir else None,
        plain_review_dir=(
            Path(args.plain_reviews) if args.plain_reviews else None
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
