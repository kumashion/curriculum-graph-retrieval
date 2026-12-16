"""Validate, reconcile, and analyze two blinded human-annotation packets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Iterable

from experiments.analyze import (
    CONFIRMATORY_CONTRASTS,
    HUMAN_GUARDRAIL_NONINFERIORITY_MARGIN,
    HUMAN_CS_METRIC,
    HUMAN_TARGET_REALIZATION_METRIC,
    analysis_git_revision,
    bootstrap_p_two_sided,
    clustered_condition_bootstrap,
    clustered_difference_bootstrap,
    holm_adjust,
    matched_profile_pairs,
    paired_rows,
    percentile,
)
from experiments.export_annotations import (
    OUTPUT_FIELDS,
    OUTPUT_IMMUTABLE_FIELDS,
    TARGET_FIELDS,
    TARGET_IMMUTABLE_FIELDS,
    blinded_content_sha256,
    load_config,
)


ROOT = Path(__file__).resolve().parents[1]
HUMAN_ANALYSIS_SOURCE_FILES = [
    "experiments/analyze_annotations.py",
    "experiments/export_annotations.py",
    "experiments/analyze.py",
    "paper_output/ANNOTATION_GUIDE.md",
    "paper_output/REVIEWER_QUALIFICATIONS.md",
    "paper_output/ANNOTATION_CALIBRATION_LOG.md",
    "paper_output/human_guardrail_role_lock.json",
]
GUARDRAIL_ROLE_LOCK_PATH = ROOT / "paper_output" / "human_guardrail_role_lock.json"
ORDINAL_FIELDS = [
    "naturalness_rating_1to5",
    "coherence_rating_1to5",
    "scenario_fit_rating_1to5",
    "level_appropriateness_rating_1to5",
]
BINARY_FIELDS = ["realized", "correct", "natural"]
DERIVED_BINARY_FIELD = "human_target_indicator"

AGREEMENT_FIELDS = [
    "scope",
    "metric",
    "scale",
    "n",
    "positive_prevalence",
    "raw_agreement",
    "cohen_kappa",
    "gwet_ac1",
    "quadratic_weighted_kappa",
    "primary_statistic",
    "primary_estimate",
    "ci_low",
    "ci_high",
    "bootstrap_iterations",
]
QUEUE_FIELDS = [
    "queue_id",
    "scope",
    "item_id",
    "annotation_id",
    "metric",
    "scenario",
    "evaluation_cefr",
    "dialogue",
    "target_id",
    "target_kind",
    "target_label",
    "target_gloss",
    "reviewer_1_id",
    "reviewer_1_value",
    "reviewer_1_notes",
    "reviewer_2_id",
    "reviewer_2_value",
    "reviewer_2_notes",
    "adjudicated_value",
    "adjudication_reason",
    "adjudicator_id",
    "status",
]
HUMAN_OUTPUT_FIELDS = [
    "annotation_id",
    "profile",
    "source_profile",
    "counterfactual_profile",
    "scenario",
    "condition",
    "index",
    "evaluation_cefr",
    *ORDINAL_FIELDS,
    "intended_frontier_recall",
    "counterfactual_frontier_recall",
    "same_cefr_counterfactual_selectivity",
    HUMAN_CS_METRIC,
    HUMAN_TARGET_REALIZATION_METRIC,
    "visible_target_recall",
]
HUMAN_TARGET_FIELDS = [
    "target_annotation_id",
    "annotation_id",
    "profile",
    "counterfactual_profile",
    "scenario",
    "condition",
    "index",
    "target_id",
    "target_kind",
    "intended_role",
    "counterfactual_role",
    "visible_role",
    *BINARY_FIELDS,
    DERIVED_BINARY_FIELD,
]
CONDITION_SUMMARY_FIELDS = [
    "condition",
    "metric",
    "mean",
    "ci_low",
    "ci_high",
    "n_outputs",
    "n_matched_profile_pairs",
    "n_scenarios",
    "bootstrap_iterations",
]
COMPARISON_FIELDS = [
    "contrast",
    "family",
    "adjustment",
    "analysis_role",
    "claim_role",
    "noninferiority_margin",
    "guardrail_status",
    "first_condition",
    "second_condition",
    "metric",
    "mean_difference_first_minus_second",
    "cluster_bootstrap_ci95_low",
    "cluster_bootstrap_ci95_high",
    "bootstrap_p",
    "holm_adjusted_p",
    "n_outputs_per_condition",
    "n_paired_cells",
    "n_matched_profile_pairs",
    "bootstrap_resampling_units",
    "comparison_pairing_unit",
    "bootstrap_p_method",
    "protocol_seed",
]
MATCHER_FIELDS = [
    "target_kind",
    "n",
    "true_positive",
    "false_positive",
    "false_negative",
    "true_negative",
    "precision",
    "recall",
    "f1",
    "specificity",
    "accuracy",
]

SECONDARY_HUMAN_CONTRASTS = [
    (
        "full_kg_minus_target_list_human_cs",
        "full_kg",
        "target_list",
        HUMAN_CS_METRIC,
    ),
    (
        "full_kg_minus_target_list_visible_target_recall",
        "full_kg",
        "target_list",
        "visible_target_recall",
    ),
    *[
        (
            f"full_kg_minus_target_list_{metric}",
            "full_kg",
            "target_list",
            metric,
        )
        for metric in ORDINAL_FIELDS
    ],
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def human_analysis_source_sha256s() -> dict[str, str]:
    return {
        relative: file_sha256(ROOT / relative)
        for relative in HUMAN_ANALYSIS_SOURCE_FILES
    }


def load_guardrail_role_lock() -> dict[str, Any]:
    lock = json.loads(GUARDRAIL_ROLE_LOCK_PATH.read_text(encoding="utf-8"))
    if lock.get("schema_version") != 1 or lock.get("status") != "LOCKED":
        raise ValueError("human guardrail role lock must be schema v1 and LOCKED")
    if lock.get("decision_type") != "roles_may_only_be_restricted_not_promoted":
        raise ValueError("human guardrail role lock has an invalid decision type")
    if lock.get("adjudicated_human_effects_inspected") is not False:
        raise ValueError(
            "human guardrail role lock must precede adjudicated-human effect inspection"
        )
    metrics = lock.get("ordinal_metrics")
    if not isinstance(metrics, dict) or set(metrics) != set(ORDINAL_FIELDS):
        raise ValueError("human guardrail role lock has an invalid ordinal metric set")
    roles = {metric: values.get("claim_role") for metric, values in metrics.items()}
    if not set(roles.values()) <= {"guardrail", "exploratory"}:
        raise ValueError("human guardrail role lock contains an invalid claim role")
    margin = lock.get("guardrail_noninferiority_margin_points")
    if margin != HUMAN_GUARDRAIL_NONINFERIORITY_MARGIN:
        raise ValueError("human guardrail role lock margin differs from protocol")
    ordinal_gate = lock.get("ordinal_agreement_gate", {})
    if ordinal_gate.get("statistic") != "quadratic_weighted_cohen_kappa":
        raise ValueError("human guardrail role lock has an invalid ordinal statistic")
    if ordinal_gate.get("bootstrap_iterations") != 2000 or ordinal_gate.get(
        "seed"
    ) != 20260710:
        raise ValueError("human guardrail role lock has an invalid bootstrap protocol")
    threshold = ordinal_gate.get("threshold")
    if threshold != 0.6:
        raise ValueError("human guardrail role lock agreement threshold must equal 0.6")
    for metric, values in metrics.items():
        estimate = values.get("quadratic_weighted_kappa")
        if not isinstance(estimate, (int, float)):
            raise ValueError(f"human guardrail role lock lacks kappa for {metric}")
        release_role = values.get("calibration_release_role")
        if release_role not in {"guardrail_candidate", "exploratory"}:
            raise ValueError(
                f"human guardrail role lock has an invalid calibration role for {metric}"
            )
        expected_role = (
            "guardrail"
            if release_role == "guardrail_candidate" and estimate >= threshold
            else "exploratory"
        )
        if values.get("claim_role") != expected_role:
            raise ValueError(f"human guardrail role lock role disagrees with kappa for {metric}")
    target_gate = lock.get("target_agreement_gate", {})
    if target_gate != {"statistic": "gwet_ac1", "threshold": 0.8}:
        raise ValueError("human guardrail role lock has an invalid target gate")
    target_metrics = lock.get("target_metrics")
    if not isinstance(target_metrics, dict) or set(target_metrics) != {
        *BINARY_FIELDS,
        DERIVED_BINARY_FIELD,
    }:
        raise ValueError("human guardrail role lock has an invalid target metric set")
    for metric, values in target_metrics.items():
        for statistic in ("raw_agreement", "cohen_kappa", "gwet_ac1"):
            if not isinstance(values.get(statistic), (int, float)):
                raise ValueError(
                    f"human guardrail role lock lacks {statistic} for {metric}"
                )
        if values["gwet_ac1"] < target_gate["threshold"]:
            raise ValueError(
                f"human guardrail role lock target agreement is below gate for {metric}"
            )
    if lock.get("target_binary_role") != "confirmatory_outcome_input":
        raise ValueError("human guardrail role lock has an invalid target role")
    return lock


def _validate_guardrail_role_lock_binding(
    lock: dict[str, Any],
    validated: dict[str, Any],
    annotation_inputs: dict[str, str],
    *,
    bootstrap_iterations: int,
    seed: int,
) -> bool:
    """Bind the canonical full study to its immutable first-pass inputs."""
    if validated["config"]["experiment_id"] != lock.get("experiment_id"):
        return False
    manifest = validated["manifest"]
    if manifest.get("sampled_outputs") != lock.get("sampled_outputs"):
        raise ValueError("human guardrail role lock output count mismatch")
    if manifest.get("sampled_target_decisions") != lock.get(
        "sampled_target_decisions_per_reviewer"
    ):
        raise ValueError("human guardrail role lock target count mismatch")
    if annotation_inputs != lock.get("annotation_inputs"):
        raise ValueError(
            "canonical annotation inputs differ from the locked first-pass evidence"
        )
    gate = lock["ordinal_agreement_gate"]
    if bootstrap_iterations != gate.get("bootstrap_iterations") or seed != gate.get(
        "seed"
    ):
        raise ValueError(
            "canonical human analysis must use the locked bootstrap iterations and seed"
        )
    return True


def _validate_guardrail_role_lock_estimates(
    lock: dict[str, Any], agreement_rows: list[dict[str, Any]]
) -> None:
    output_agreement = {
        row["metric"]: row
        for row in agreement_rows
        if row["scope"] == "output" and row["metric"] in ORDINAL_FIELDS
    }
    if set(output_agreement) != set(ORDINAL_FIELDS):
        raise ValueError("canonical ordinal agreement rows are incomplete")
    for metric, values in lock["ordinal_metrics"].items():
        actual = output_agreement[metric]["quadratic_weighted_kappa"]
        expected = values["quadratic_weighted_kappa"]
        if not isinstance(actual, (int, float)) or not math.isclose(
            actual, expected, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                f"canonical first-pass agreement differs from the role lock for {metric}"
            )
    target_agreement = {
        row["metric"]: row
        for row in agreement_rows
        if row["scope"] == "target_overall"
        and row["metric"] in {*BINARY_FIELDS, DERIVED_BINARY_FIELD}
    }
    if set(target_agreement) != {*BINARY_FIELDS, DERIVED_BINARY_FIELD}:
        raise ValueError("canonical target agreement rows are incomplete")
    for metric, values in lock["target_metrics"].items():
        for statistic in ("raw_agreement", "cohen_kappa", "gwet_ac1"):
            actual = target_agreement[metric][statistic]
            expected = values[statistic]
            if not isinstance(actual, (int, float)) or not math.isclose(
                actual, expected, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(
                    "canonical first-pass target agreement differs from the role "
                    f"lock for {metric}/{statistic}"
                )


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def _write_csv(rows: list[dict[str, Any]], fields: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _require_fields(actual: Iterable[str], expected: Iterable[str], path: Path) -> None:
    missing = sorted(set(expected) - set(actual))
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")


def _require_exact_header(
    actual: Iterable[str], expected: Iterable[str], path: Path
) -> None:
    actual_fields = list(actual)
    expected_fields = list(expected)
    if actual_fields != expected_fields:
        raise ValueError(
            f"{path}: header must exactly match the required columns in order; "
            f"expected {expected_fields}, got {actual_fields}"
        )


def _index_unique(
    rows: list[dict[str, str]], field: str, label: str
) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        value = row.get(field, "")
        if not value:
            raise ValueError(f"{label}: empty {field}")
        if value in indexed:
            raise ValueError(f"{label}: duplicate {field} {value!r}")
        indexed[value] = row
    return indexed


def _parse_int(value: str, *, lower: int, upper: int, label: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be an integer in [{lower}, {upper}]") from error
    if str(parsed) != str(value).strip() or not lower <= parsed <= upper:
        raise ValueError(f"{label} must be an integer in [{lower}, {upper}]")
    return parsed


def _validate_packet(
    annotation_dir: Path,
    reviewer_id: str,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    packet_dir = annotation_dir / f"reviewer_{reviewer_id}"
    output_path = packet_dir / "annotation_outputs.csv"
    target_path = packet_dir / "annotation_targets.csv"
    output_header, outputs = _read_csv(output_path)
    target_header, targets = _read_csv(target_path)
    _require_exact_header(output_header, OUTPUT_FIELDS, output_path)
    _require_exact_header(target_header, TARGET_FIELDS, target_path)
    if len(outputs) != int(manifest["sampled_outputs"]):
        raise ValueError(f"{output_path}: output count does not match manifest")
    if len(targets) != int(manifest["sampled_target_decisions"]):
        raise ValueError(f"{target_path}: target count does not match manifest")
    if blinded_content_sha256(outputs, OUTPUT_IMMUTABLE_FIELDS) != manifest.get(
        "output_blinded_content_sha256"
    ):
        raise ValueError(f"{output_path}: blinded content hash changed")
    if blinded_content_sha256(targets, TARGET_IMMUTABLE_FIELDS) != manifest.get(
        "target_blinded_content_sha256"
    ):
        raise ValueError(f"{target_path}: blinded content hash changed")

    output_by_id = _index_unique(outputs, "annotation_id", str(output_path))
    target_by_id = _index_unique(
        targets, "target_annotation_id", str(target_path)
    )
    reviewer_values = {
        row.get("reviewer_id", "") for row in [*outputs, *targets]
    }
    if reviewer_values != {reviewer_id}:
        raise ValueError(
            f"{packet_dir}: reviewer_id must be consistently {reviewer_id!r}"
        )
    for row in outputs:
        for field in ORDINAL_FIELDS:
            _parse_int(
                row.get(field, ""),
                lower=1,
                upper=5,
                label=f"{reviewer_id}/{row['annotation_id']}/{field}",
            )
    for row in targets:
        if row.get("annotation_id") not in output_by_id:
            raise ValueError(
                f"{target_path}: target references unknown annotation_id "
                f"{row.get('annotation_id')!r}"
            )
        for field in BINARY_FIELDS:
            _parse_int(
                row.get(field, ""),
                lower=0,
                upper=1,
                label=f"{reviewer_id}/{row['target_annotation_id']}/{field}",
            )
    if {row["annotation_id"] for row in targets} != set(output_by_id):
        raise ValueError(f"{target_path}: target rows do not cover every output")
    return {
        "reviewer_id": reviewer_id,
        "output_path": output_path,
        "target_path": target_path,
        "outputs": outputs,
        "targets": targets,
        "output_by_id": output_by_id,
        "target_by_id": target_by_id,
    }


def validate_annotation_inputs(
    config_path: Path, annotation_dir: Path
) -> dict[str, Any]:
    config = load_config(config_path)
    manifest_path = annotation_dir / "private" / "annotation_manifest.json"
    key_path = annotation_dir / "private" / "annotation_key.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("annotation manifest schema_version must equal 1")
    if manifest.get("experiment_id") != config["experiment_id"]:
        raise ValueError("annotation manifest experiment_id mismatch")
    if manifest.get("config_sha256") != file_sha256(config_path):
        raise ValueError("annotation manifest config hash mismatch")
    reviewer_ids = manifest.get("reviewer_ids")
    if (
        not isinstance(reviewer_ids, list)
        or len(reviewer_ids) != 2
        or len(set(reviewer_ids)) != 2
        or not all(isinstance(value, str) and value for value in reviewer_ids)
    ):
        raise ValueError("annotation manifest requires two distinct reviewer ids")
    if not key_path.is_file() or file_sha256(key_path) != manifest.get(
        "annotation_key_sha256"
    ):
        raise ValueError("private annotation key is missing or changed")

    key_header, key_rows = _read_csv(key_path)
    _require_fields(
        key_header,
        [
            "target_annotation_id",
            "annotation_id",
            "experiment_id",
            "profile",
            "counterfactual_profile",
            "condition",
            "index",
            "scenario",
            "run_file",
            "target_id",
            "intended_role",
            "counterfactual_role",
            "visible_role",
        ],
        key_path,
    )
    key_by_id = _index_unique(key_rows, "target_annotation_id", str(key_path))
    if len(key_rows) != int(manifest["sampled_target_decisions"]):
        raise ValueError("private annotation key count does not match manifest")
    if {row.get("experiment_id") for row in key_rows} != {config["experiment_id"]}:
        raise ValueError("private annotation key experiment_id mismatch")
    for row in key_rows:
        for field in ("intended_role", "counterfactual_role", "visible_role"):
            _parse_int(
                row.get(field, ""),
                lower=0,
                upper=1,
                label=f"key/{row['target_annotation_id']}/{field}",
            )
        if row["intended_role"] == "1" and row["counterfactual_role"] == "1":
            raise ValueError(
                f"key/{row['target_annotation_id']}: matched frontiers must be disjoint"
            )

    packets = [
        _validate_packet(annotation_dir, reviewer_id, manifest)
        for reviewer_id in reviewer_ids
    ]
    if set(packets[0]["output_by_id"]) != set(packets[1]["output_by_id"]):
        raise ValueError("reviewer output ids differ")
    if set(packets[0]["target_by_id"]) != set(packets[1]["target_by_id"]):
        raise ValueError("reviewer target ids differ")
    if set(key_by_id) != set(packets[0]["target_by_id"]):
        raise ValueError("private key and reviewer target ids differ")
    if {row["annotation_id"] for row in key_rows} != set(
        packets[0]["output_by_id"]
    ):
        raise ValueError("private key and reviewer output ids differ")
    return {
        "config": config,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "key_path": key_path,
        "key_rows": key_rows,
        "key_by_id": key_by_id,
        "packets": packets,
        "reviewer_ids": reviewer_ids,
    }


def _annotation_input_sha256s(
    validated: dict[str, Any], annotation_dir: Path
) -> dict[str, str]:
    inputs = {
        path.relative_to(annotation_dir).as_posix(): file_sha256(path)
        for packet in validated["packets"]
        for path in (packet["output_path"], packet["target_path"])
    }
    inputs.update(
        {
            validated["manifest_path"].relative_to(
                annotation_dir
            ).as_posix(): file_sha256(validated["manifest_path"]),
            validated["key_path"].relative_to(annotation_dir).as_posix(): file_sha256(
                validated["key_path"]
            ),
        }
    )
    return inputs


def _validate_first_pass_annotation_inputs(
    summary_path: Path, annotation_inputs: dict[str, str]
) -> None:
    if not summary_path.is_file():
        return
    existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if "annotation_inputs" not in existing_summary:
        return
    if existing_summary["annotation_inputs"] != annotation_inputs:
        raise ValueError(
            "annotation inputs changed since the first human-analysis pass; "
            "refusing to reuse adjudication or recompute results"
        )


def raw_agreement(first: list[int], second: list[int]) -> float:
    if len(first) != len(second) or not first:
        raise ValueError("agreement requires equal non-empty vectors")
    return sum(left == right for left, right in zip(first, second)) / len(first)


def cohen_kappa_binary(first: list[int], second: list[int]) -> float:
    observed = raw_agreement(first, second)
    first_positive = mean(first)
    second_positive = mean(second)
    expected = first_positive * second_positive + (1 - first_positive) * (
        1 - second_positive
    )
    if math.isclose(expected, 1.0):
        return math.nan
    return (observed - expected) / (1 - expected)


def gwet_ac1_binary(first: list[int], second: list[int]) -> float:
    observed = raw_agreement(first, second)
    prevalence = (sum(first) + sum(second)) / (2 * len(first))
    expected = 2 * prevalence * (1 - prevalence)
    return (observed - expected) / (1 - expected)


def quadratic_weighted_kappa(first: list[int], second: list[int]) -> float:
    if len(first) != len(second) or not first:
        raise ValueError("weighted kappa requires equal non-empty vectors")
    categories = list(range(1, 6))
    observed_counts = {(left, right): 0 for left in categories for right in categories}
    first_counts = {value: 0 for value in categories}
    second_counts = {value: 0 for value in categories}
    for left, right in zip(first, second):
        if left not in first_counts or right not in second_counts:
            raise ValueError("quadratic weighted kappa expects ratings 1 through 5")
        observed_counts[(left, right)] += 1
        first_counts[left] += 1
        second_counts[right] += 1
    count = len(first)
    observed_disagreement = 0.0
    expected_disagreement = 0.0
    for left in categories:
        for right in categories:
            weight = ((left - right) / 4) ** 2
            observed_disagreement += weight * observed_counts[(left, right)] / count
            expected_disagreement += (
                weight * first_counts[left] * second_counts[right] / (count * count)
            )
    if math.isclose(expected_disagreement, 0.0):
        return math.nan
    return 1 - observed_disagreement / expected_disagreement


def _stable_seed(seed: int, *parts: str) -> int:
    payload = "|".join([str(seed), *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _bootstrap_ci(
    first: list[int],
    second: list[int],
    groups: list[str],
    estimator: Callable[[list[int], list[int]], float],
    *,
    iterations: int,
    seed: int,
) -> tuple[float | None, float | None]:
    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    if not (len(first) == len(second) == len(groups)) or not first:
        raise ValueError("bootstrap inputs must be equal and non-empty")
    indices_by_group: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        indices_by_group[group].append(index)
    unique_groups = sorted(indices_by_group)
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(iterations):
        sampled_groups = rng.choices(unique_groups, k=len(unique_groups))
        indices = [
            index for group in sampled_groups for index in indices_by_group[group]
        ]
        estimate = estimator(
            [first[index] for index in indices],
            [second[index] for index in indices],
        )
        if math.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        return None, None
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def _maybe_float(value: float | None) -> float | str:
    return "" if value is None or not math.isfinite(value) else value


def build_agreement_rows(
    packets: list[dict[str, Any]], *, iterations: int, seed: int
) -> list[dict[str, Any]]:
    first, second = packets
    rows: list[dict[str, Any]] = []
    output_ids = sorted(first["output_by_id"])
    for metric in ORDINAL_FIELDS:
        left = [int(first["output_by_id"][item][metric]) for item in output_ids]
        right = [int(second["output_by_id"][item][metric]) for item in output_ids]
        estimate = quadratic_weighted_kappa(left, right)
        low, high = _bootstrap_ci(
            left,
            right,
            output_ids,
            quadratic_weighted_kappa,
            iterations=iterations,
            seed=_stable_seed(seed, "output", metric),
        )
        rows.append(
            {
                "scope": "output",
                "metric": metric,
                "scale": "ordinal_1to5",
                "n": len(left),
                "positive_prevalence": "",
                "raw_agreement": raw_agreement(left, right),
                "cohen_kappa": "",
                "gwet_ac1": "",
                "quadratic_weighted_kappa": _maybe_float(estimate),
                "primary_statistic": "quadratic_weighted_cohen_kappa",
                "primary_estimate": _maybe_float(estimate),
                "ci_low": _maybe_float(low),
                "ci_high": _maybe_float(high),
                "bootstrap_iterations": iterations,
            }
        )

    all_target_ids = sorted(first["target_by_id"])
    for target_scope, target_ids in (
        ("target_overall", all_target_ids),
        (
            "target_lexical",
            [
                item
                for item in all_target_ids
                if first["target_by_id"][item]["target_kind"] == "lexical"
            ],
        ),
        (
            "target_grammatical",
            [
                item
                for item in all_target_ids
                if first["target_by_id"][item]["target_kind"] == "grammatical"
            ],
        ),
    ):
        if not target_ids:
            continue
        for metric in [*BINARY_FIELDS, DERIVED_BINARY_FIELD]:
            if metric == DERIVED_BINARY_FIELD:
                left = [
                    int(
                        all(
                            int(first["target_by_id"][item][field]) == 1
                            for field in BINARY_FIELDS
                        )
                    )
                    for item in target_ids
                ]
                right = [
                    int(
                        all(
                            int(second["target_by_id"][item][field]) == 1
                            for field in BINARY_FIELDS
                        )
                    )
                    for item in target_ids
                ]
            else:
                left = [
                    int(first["target_by_id"][item][metric]) for item in target_ids
                ]
                right = [
                    int(second["target_by_id"][item][metric]) for item in target_ids
                ]
            groups = [
                first["target_by_id"][item]["annotation_id"] for item in target_ids
            ]
            prevalence = (sum(left) + sum(right)) / (2 * len(left))
            kappa = cohen_kappa_binary(left, right)
            ac1 = gwet_ac1_binary(left, right)
            use_ac1 = prevalence < 0.10 or prevalence > 0.90
            estimator = gwet_ac1_binary if use_ac1 else cohen_kappa_binary
            primary_name = "gwet_ac1" if use_ac1 else "cohen_kappa"
            primary = ac1 if use_ac1 else kappa
            low, high = _bootstrap_ci(
                left,
                right,
                groups,
                estimator,
                iterations=iterations,
                seed=_stable_seed(seed, target_scope, metric),
            )
            rows.append(
                {
                    "scope": target_scope,
                    "metric": metric,
                    "scale": "binary",
                    "n": len(left),
                    "positive_prevalence": prevalence,
                    "raw_agreement": raw_agreement(left, right),
                    "cohen_kappa": _maybe_float(kappa),
                    "gwet_ac1": _maybe_float(ac1),
                    "quadratic_weighted_kappa": "",
                    "primary_statistic": primary_name,
                    "primary_estimate": _maybe_float(primary),
                    "ci_low": _maybe_float(low),
                    "ci_high": _maybe_float(high),
                    "bootstrap_iterations": iterations,
                }
            )
    return rows


def _queue_id(scope: str, item_id: str, metric: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", f"{scope}-{item_id}-{metric}")
    return f"Q-{normalized}"


def _existing_resolutions(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    header, rows = _read_csv(path)
    _require_exact_header(header, QUEUE_FIELDS, path)
    return _index_unique(rows, "queue_id", str(path))


def _resolution_status(row: dict[str, Any], lower: int, upper: int) -> str:
    value = str(row.get("adjudicated_value", "")).strip()
    reason = str(row.get("adjudication_reason", "")).strip()
    adjudicator = str(row.get("adjudicator_id", "")).strip()
    if not value and not reason and not adjudicator:
        return "open"
    if not value or not reason or not adjudicator:
        return "partial"
    _parse_int(value, lower=lower, upper=upper, label=row["queue_id"])
    return "resolved"


def build_adjudication_queue(
    packets: list[dict[str, Any]], existing: dict[str, dict[str, str]]
) -> list[dict[str, Any]]:
    first, second = packets
    rows: list[dict[str, Any]] = []
    for item_id in sorted(first["output_by_id"]):
        left = first["output_by_id"][item_id]
        right = second["output_by_id"][item_id]
        for metric in ORDINAL_FIELDS:
            if abs(int(left[metric]) - int(right[metric])) < 2:
                continue
            queue_id = _queue_id("output", item_id, metric)
            previous = existing.get(queue_id, {})
            row = {
                "queue_id": queue_id,
                "scope": "output",
                "item_id": item_id,
                "annotation_id": item_id,
                "metric": metric,
                "scenario": left["scenario"],
                "evaluation_cefr": left["evaluation_cefr"],
                "dialogue": left["dialogue"],
                "target_id": "",
                "target_kind": "",
                "target_label": "",
                "target_gloss": "",
                "reviewer_1_id": first["reviewer_id"],
                "reviewer_1_value": left[metric],
                "reviewer_1_notes": left.get("reviewer_notes", ""),
                "reviewer_2_id": second["reviewer_id"],
                "reviewer_2_value": right[metric],
                "reviewer_2_notes": right.get("reviewer_notes", ""),
                "adjudicated_value": previous.get("adjudicated_value", ""),
                "adjudication_reason": previous.get("adjudication_reason", ""),
                "adjudicator_id": previous.get("adjudicator_id", ""),
            }
            row["status"] = _resolution_status(row, 1, 5)
            rows.append(row)

    for item_id in sorted(first["target_by_id"]):
        left = first["target_by_id"][item_id]
        right = second["target_by_id"][item_id]
        for metric in BINARY_FIELDS:
            if int(left[metric]) == int(right[metric]):
                continue
            queue_id = _queue_id("target", item_id, metric)
            previous = existing.get(queue_id, {})
            row = {
                "queue_id": queue_id,
                "scope": "target",
                "item_id": item_id,
                "annotation_id": left["annotation_id"],
                "metric": metric,
                "scenario": left["scenario"],
                "evaluation_cefr": left["evaluation_cefr"],
                "dialogue": left["dialogue"],
                "target_id": left["target_id"],
                "target_kind": left["target_kind"],
                "target_label": left["target_label"],
                "target_gloss": left["target_gloss"],
                "reviewer_1_id": first["reviewer_id"],
                "reviewer_1_value": left[metric],
                "reviewer_1_notes": left.get("reviewer_notes", ""),
                "reviewer_2_id": second["reviewer_id"],
                "reviewer_2_value": right[metric],
                "reviewer_2_notes": right.get("reviewer_notes", ""),
                "adjudicated_value": previous.get("adjudicated_value", ""),
                "adjudication_reason": previous.get("adjudication_reason", ""),
                "adjudicator_id": previous.get("adjudicator_id", ""),
            }
            row["status"] = _resolution_status(row, 0, 1)
            rows.append(row)
    return rows


def _queue_lookup(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["queue_id"]): row for row in rows}


def _final_ordinal(
    first: dict[str, str],
    second: dict[str, str],
    metric: str,
    queue: dict[str, dict[str, Any]],
) -> float | None:
    left, right = int(first[metric]), int(second[metric])
    if abs(left - right) < 2:
        return (left + right) / 2
    row = queue[_queue_id("output", first["annotation_id"], metric)]
    if row["status"] != "resolved":
        return None
    return float(int(row["adjudicated_value"]))


def _final_binary(
    first: dict[str, str],
    second: dict[str, str],
    metric: str,
    queue: dict[str, dict[str, Any]],
) -> int | None:
    left, right = int(first[metric]), int(second[metric])
    if left == right:
        return left
    row = queue[_queue_id("target", first["target_annotation_id"], metric)]
    if row["status"] != "resolved":
        return None
    return int(row["adjudicated_value"])


def _role_mean(rows: list[dict[str, Any]], role: str) -> float | None:
    values = [
        row[DERIVED_BINARY_FIELD]
        for row in rows
        if int(row[role]) == 1
    ]
    if not values or any(value is None for value in values):
        return None
    return mean(float(value) for value in values)


def build_human_results(
    packets: list[dict[str, Any]],
    key_by_id: dict[str, dict[str, str]],
    queue_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    first, second = packets
    queue = _queue_lookup(queue_rows)
    target_rows: list[dict[str, Any]] = []
    targets_by_output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item_id in sorted(first["target_by_id"]):
        left = first["target_by_id"][item_id]
        right = second["target_by_id"][item_id]
        key = key_by_id[item_id]
        decisions = {
            field: _final_binary(left, right, field, queue)
            for field in BINARY_FIELDS
        }
        indicator = (
            None
            if any(value is None for value in decisions.values())
            else int(all(value == 1 for value in decisions.values()))
        )
        row: dict[str, Any] = {
            "target_annotation_id": item_id,
            "annotation_id": left["annotation_id"],
            "profile": key["profile"],
            "counterfactual_profile": key["counterfactual_profile"],
            "scenario": key["scenario"],
            "condition": key["condition"],
            "index": int(key["index"]),
            "target_id": key["target_id"],
            "target_kind": left["target_kind"],
            "intended_role": int(key["intended_role"]),
            "counterfactual_role": int(key["counterfactual_role"]),
            "visible_role": int(key["visible_role"]),
            **decisions,
            DERIVED_BINARY_FIELD: indicator,
        }
        target_rows.append(row)
        targets_by_output[row["annotation_id"]].append(row)

    output_rows: list[dict[str, Any]] = []
    key_rows_by_output: dict[str, list[dict[str, str]]] = defaultdict(list)
    for key in key_by_id.values():
        key_rows_by_output[key["annotation_id"]].append(key)
    for annotation_id in sorted(first["output_by_id"]):
        left = first["output_by_id"][annotation_id]
        right = second["output_by_id"][annotation_id]
        keys = key_rows_by_output[annotation_id]
        metadata_fields = (
            "profile",
            "source_profile",
            "counterfactual_profile",
            "scenario",
            "condition",
            "index",
        )
        for field in metadata_fields:
            if len({key[field] for key in keys}) != 1:
                raise ValueError(f"private key has inconsistent {field} for {annotation_id}")
        metadata = keys[0]
        targets = targets_by_output[annotation_id]
        intended = _role_mean(targets, "intended_role")
        counterfactual = _role_mean(targets, "counterfactual_role")
        visible = _role_mean(targets, "visible_role")
        row = {
            "annotation_id": annotation_id,
            "profile": metadata["profile"],
            "source_profile": metadata["source_profile"],
            "counterfactual_profile": metadata["counterfactual_profile"],
            "scenario": metadata["scenario"],
            "condition": metadata["condition"],
            "index": int(metadata["index"]),
            "evaluation_cefr": left["evaluation_cefr"],
            **{
                metric: _final_ordinal(left, right, metric, queue)
                for metric in ORDINAL_FIELDS
            },
            "intended_frontier_recall": intended,
            "counterfactual_frontier_recall": counterfactual,
            "same_cefr_counterfactual_selectivity": (
                None
                if intended is None or counterfactual is None
                else intended - counterfactual
            ),
            HUMAN_CS_METRIC: (
                None
                if intended is None or counterfactual is None
                else intended - counterfactual
            ),
            HUMAN_TARGET_REALIZATION_METRIC: intended,
            "visible_target_recall": visible,
        }
        output_rows.append(row)
    return output_rows, target_rows


def _serializable_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            key: "" if value is None else value
            for key, value in row.items()
        }
        for row in rows
    ]


def build_condition_summaries(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    metrics = [
        "same_cefr_counterfactual_selectivity",
        HUMAN_CS_METRIC,
        HUMAN_TARGET_REALIZATION_METRIC,
        "intended_frontier_recall",
        "counterfactual_frontier_recall",
        "visible_target_recall",
        *ORDINAL_FIELDS,
    ]
    pair_by_profile = matched_profile_pairs(rows)
    summaries: list[dict[str, Any]] = []
    for condition in config["conditions"]:
        for metric in metrics:
            values = [
                float(row[metric])
                for row in rows
                if row["condition"] == condition and row.get(metric) is not None
            ]
            if not values:
                continue
            estimates = clustered_condition_bootstrap(
                rows,
                condition,
                metric,
                iterations=iterations,
                seed=_stable_seed(seed, "summary", condition, metric),
            )
            summaries.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "mean": mean(values),
                    "ci_low": percentile(estimates, 0.025),
                    "ci_high": percentile(estimates, 0.975),
                    "n_outputs": len(values),
                    "n_matched_profile_pairs": len(set(pair_by_profile.values())),
                    "n_scenarios": len({
                        row["scenario"]
                        for row in rows
                        if row["condition"] == condition
                    }),
                    "bootstrap_iterations": iterations,
                }
            )
    return summaries


def _comparison_rows(
    rows: list[dict[str, Any]],
    contrasts: list[tuple[str, str, str, str]],
    *,
    iterations: int,
    seed: int,
    confirmatory: bool,
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    for offset, (name, first, second, metric) in enumerate(contrasts):
        cells = paired_rows(rows, first, second, metric)
        observed = mean(
            mean(first_values) - mean(second_values)
            for first_values, second_values in cells.values()
        )
        estimates = clustered_difference_bootstrap(
            cells,
            iterations=iterations,
            seed=seed + offset,
        )
        first_count = sum(len(values) for values, _ in cells.values())
        second_count = sum(len(values) for _, values in cells.values())
        if first_count != second_count:
            raise ValueError(f"contrast {name} has unequal output counts")
        comparisons.append(
            {
                "contrast": name,
                "family": "confirmatory_human" if confirmatory else "secondary_human",
                "adjustment": "holm" if confirmatory else "none",
                "analysis_role": "confirmatory" if confirmatory else "secondary",
                "claim_role": "confirmatory" if confirmatory else "secondary",
                "noninferiority_margin": "",
                "guardrail_status": "",
                "first_condition": first,
                "second_condition": second,
                "metric": metric,
                "mean_difference_first_minus_second": observed,
                "cluster_bootstrap_ci95_low": percentile(estimates, 0.025),
                "cluster_bootstrap_ci95_high": percentile(estimates, 0.975),
                "bootstrap_p": bootstrap_p_two_sided(estimates, observed),
                "holm_adjusted_p": "",
                "n_outputs_per_condition": first_count,
                "n_paired_cells": len(cells),
                "n_matched_profile_pairs": len({pair for pair, _, _ in cells}),
                "bootstrap_resampling_units": "matched_profile_pair,scenario",
                "comparison_pairing_unit": "profile,scenario cell",
                "bootstrap_p_method": "two-sided centered hierarchical bootstrap",
                "protocol_seed": seed,
            }
        )
    if confirmatory:
        holm_adjust(comparisons)
    return comparisons


def build_comparisons(
    rows: list[dict[str, Any]], *, iterations: int, seed: int
) -> list[dict[str, Any]]:
    """Return the sole four-test confirmatory adjudicated-human family."""

    return _comparison_rows(
        rows,
        CONFIRMATORY_CONTRASTS,
        iterations=iterations,
        seed=seed,
        confirmatory=True,
    )


def guardrail_noninferiority_status(ci_low: float, margin: float) -> str:
    return "noninferior" if float(ci_low) > float(margin) else "not_established"


def build_secondary_comparisons(
    rows: list[dict[str, Any]], *, iterations: int, seed: int
) -> list[dict[str, Any]]:
    comparisons = _comparison_rows(
        rows,
        SECONDARY_HUMAN_CONTRASTS,
        iterations=iterations,
        seed=seed,
        confirmatory=False,
    )
    lock = load_guardrail_role_lock()
    ordinal_roles = lock["ordinal_metrics"]
    for row in comparisons:
        metric = row["metric"]
        if metric not in ordinal_roles:
            continue
        role = ordinal_roles[metric]["claim_role"]
        row["claim_role"] = role
        if role == "guardrail":
            margin = float(lock["guardrail_noninferiority_margin_points"])
            row["noninferiority_margin"] = margin
            row["guardrail_status"] = guardrail_noninferiority_status(
                float(row["cluster_bootstrap_ci95_low"]), margin
            )
        else:
            row["guardrail_status"] = "exploratory"
    return comparisons


def _selected_run_records_digest(
    key_rows: list[dict[str, str]], runs_dir: Path
) -> str:
    relative_paths = sorted({row["run_file"] for row in key_rows})
    records = []
    for relative in relative_paths:
        path = runs_dir / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append((relative, file_sha256(path)))
    payload = json.dumps(records, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_matcher_validation(
    target_rows: list[dict[str, Any]],
    key_by_id: dict[str, dict[str, str]],
    runs_dir: Path,
) -> list[dict[str, Any]]:
    payloads: dict[str, dict[str, Any]] = {}
    observations: list[tuple[str, int, int]] = []
    for row in target_rows:
        human = row[DERIVED_BINARY_FIELD]
        if human is None:
            raise ValueError("matcher validation requires adjudicated target decisions")
        key = key_by_id[row["target_annotation_id"]]
        relative = key["run_file"]
        if relative not in payloads:
            path = runs_dir / relative
            payloads[relative] = json.loads(path.read_text(encoding="utf-8"))
        metrics = payloads[relative].get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError(f"{relative}: missing automatic metrics")
        prefix = "intended" if int(key["intended_role"]) == 1 else "counterfactual"
        kind = row["target_kind"]
        suffix = "lex_hits" if kind == "lexical" else "gram_hits"
        hits = metrics.get(f"{prefix}_{suffix}")
        if not isinstance(hits, dict) or row["target_id"] not in hits:
            raise ValueError(
                f"{relative}: missing automatic hit for {prefix}/{row['target_id']}"
            )
        automatic = hits[row["target_id"]]
        if automatic not in {True, False, 0, 1}:
            raise ValueError(f"{relative}: automatic target hit must be binary")
        observations.append((kind, int(bool(automatic)), int(human)))

    rows: list[dict[str, Any]] = []
    for kind in ("overall", "lexical", "grammatical"):
        selected = observations if kind == "overall" else [
            observation for observation in observations if observation[0] == kind
        ]
        if not selected:
            continue
        tp = sum(auto == 1 and human == 1 for _, auto, human in selected)
        fp = sum(auto == 1 and human == 0 for _, auto, human in selected)
        fn = sum(auto == 0 and human == 1 for _, auto, human in selected)
        tn = sum(auto == 0 and human == 0 for _, auto, human in selected)

        def ratio(numerator: int, denominator: int) -> float | str:
            return "" if denominator == 0 else numerator / denominator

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
                "n": len(selected),
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "true_negative": tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "specificity": ratio(tn, tn + fp),
                "accuracy": (tp + tn) / len(selected),
            }
        )
    return rows


def analyze_annotations(
    config_path: Path,
    annotation_dir: Path,
    *,
    output_dir: Path | None = None,
    runs_dir: Path | None = None,
    bootstrap_iterations: int = 2000,
    seed: int = 20260710,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    annotation_dir = annotation_dir.resolve()
    validated = validate_annotation_inputs(config_path, annotation_dir)
    config = validated["config"]
    resolved_runs = (
        runs_dir.resolve()
        if runs_dir is not None
        else (ROOT / config.get("runs_dir", "runs")).resolve()
    )
    resolved_output = (
        output_dir.resolve()
        if output_dir is not None
        else annotation_dir.parent / "human_results"
    )
    summary_path = resolved_output / "human_summary.json"
    annotation_inputs = _annotation_input_sha256s(validated, annotation_dir)
    _validate_first_pass_annotation_inputs(summary_path, annotation_inputs)
    guardrail_role_lock = load_guardrail_role_lock()
    canonical_role_lock = _validate_guardrail_role_lock_binding(
        guardrail_role_lock,
        validated,
        annotation_inputs,
        bootstrap_iterations=bootstrap_iterations,
        seed=seed,
    )
    resolved_output.mkdir(parents=True, exist_ok=True)

    agreement_rows = build_agreement_rows(
        validated["packets"], iterations=bootstrap_iterations, seed=seed
    )
    if canonical_role_lock:
        _validate_guardrail_role_lock_estimates(
            guardrail_role_lock, agreement_rows
        )
    queue_path = resolved_output / "adjudication_queue.csv"
    queue_rows = build_adjudication_queue(
        validated["packets"], _existing_resolutions(queue_path)
    )
    unresolved = sum(row["status"] != "resolved" for row in queue_rows)
    output_rows, target_rows = build_human_results(
        validated["packets"], validated["key_by_id"], queue_rows
    )
    analysis_complete = unresolved == 0 and all(
        all(row.get(metric) is not None for metric in ORDINAL_FIELDS)
        and row.get("same_cefr_counterfactual_selectivity") is not None
        for row in output_rows
    )

    condition_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    secondary_comparison_rows: list[dict[str, Any]] = []
    matcher_rows: list[dict[str, Any]] = []
    if analysis_complete:
        condition_rows = build_condition_summaries(
            output_rows,
            config,
            iterations=bootstrap_iterations,
            seed=seed,
        )
        comparison_rows = build_comparisons(
            output_rows, iterations=bootstrap_iterations, seed=seed
        )
        secondary_comparison_rows = build_secondary_comparisons(
            output_rows, iterations=bootstrap_iterations, seed=seed
        )
        matcher_rows = build_matcher_validation(
            target_rows, validated["key_by_id"], resolved_runs
        )

    paths = {
        "agreement.csv": resolved_output / "agreement.csv",
        "adjudication_queue.csv": queue_path,
        "output_ratings.csv": resolved_output / "output_ratings.csv",
        "target_decisions.csv": resolved_output / "target_decisions.csv",
        "condition_summary.csv": resolved_output / "condition_summary.csv",
        "comparisons.csv": resolved_output / "comparisons.csv",
        "secondary_comparisons.csv": resolved_output / "secondary_comparisons.csv",
        "matcher_validation.csv": resolved_output / "matcher_validation.csv",
    }
    if canonical_role_lock:
        agreement_temp = paths["agreement.csv"].with_name(".agreement.csv.tmp")
        _write_csv(agreement_rows, AGREEMENT_FIELDS, agreement_temp)
        if file_sha256(agreement_temp) != guardrail_role_lock.get(
            "agreement_csv_sha256"
        ):
            agreement_temp.unlink(missing_ok=True)
            raise ValueError(
                "canonical first-pass agreement artifact differs from the role lock"
            )
        agreement_temp.replace(paths["agreement.csv"])
    else:
        _write_csv(agreement_rows, AGREEMENT_FIELDS, paths["agreement.csv"])
    _write_csv(queue_rows, QUEUE_FIELDS, queue_path)
    _write_csv(
        _serializable_rows(output_rows),
        HUMAN_OUTPUT_FIELDS,
        paths["output_ratings.csv"],
    )
    _write_csv(
        _serializable_rows(target_rows),
        HUMAN_TARGET_FIELDS,
        paths["target_decisions.csv"],
    )
    _write_csv(condition_rows, CONDITION_SUMMARY_FIELDS, paths["condition_summary.csv"])
    _write_csv(comparison_rows, COMPARISON_FIELDS, paths["comparisons.csv"])
    _write_csv(
        secondary_comparison_rows,
        COMPARISON_FIELDS,
        paths["secondary_comparisons.csv"],
    )
    _write_csv(matcher_rows, MATCHER_FIELDS, paths["matcher_validation.csv"])

    manifest = validated["manifest"]
    selected_digest = _selected_run_records_digest(
        validated["key_rows"], resolved_runs
    )
    if selected_digest != manifest.get("selected_run_records_sha256"):
        raise ValueError("selected run records changed after annotation export")
    summary = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "analysis_git_revision": analysis_git_revision(),
        "analysis_source_sha256": human_analysis_source_sha256s(),
        "guardrail_role_lock_sha256": file_sha256(GUARDRAIL_ROLE_LOCK_PATH),
        "ordinal_claim_roles": {
            metric: values["claim_role"]
            for metric, values in guardrail_role_lock["ordinal_metrics"].items()
        },
        "guardrail_decision_type": guardrail_role_lock["decision_type"],
        "target_binary_role": guardrail_role_lock["target_binary_role"],
        "analysis_complete": analysis_complete,
        "reviewer_ids": validated["reviewer_ids"],
        "sample_per_cell": int(manifest["sample_per_cell"]),
        "sampled_outputs": int(manifest["sampled_outputs"]),
        "sampled_target_decisions_per_reviewer": int(
            manifest["sampled_target_decisions"]
        ),
        "completed_outputs_per_reviewer": {
            packet["reviewer_id"]: len(packet["outputs"])
            for packet in validated["packets"]
        },
        "completed_target_decisions_per_reviewer": {
            packet["reviewer_id"]: len(packet["targets"])
            for packet in validated["packets"]
        },
        "adjudication_queue_count": len(queue_rows),
        "unresolved_adjudication_count": unresolved,
        "agreement_row_count": len(agreement_rows),
        "human_output_count": len(output_rows),
        "human_target_count": len(target_rows),
        "condition_summary_count": len(condition_rows),
        "comparison_count": len(comparison_rows),
        "secondary_comparison_count": len(secondary_comparison_rows),
        "matcher_validation_count": len(matcher_rows),
        "bootstrap_iterations": bootstrap_iterations,
        "bootstrap_seed": seed,
        "config_sha256": file_sha256(config_path),
        "selected_run_records_sha256": selected_digest,
        "annotation_inputs": annotation_inputs,
        "human_artifacts": {
            name: file_sha256(path) for name, path in paths.items()
        },
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "summary": summary,
        "summary_path": summary_path,
        "output_dir": resolved_output,
        **paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config.yaml"))
    parser.add_argument("--annotations", default=None)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260710)
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    raw_path = ROOT / config.get("results_raw", "results/raw.csv")
    annotation_dir = (
        Path(args.annotations)
        if args.annotations
        else raw_path.parent / "annotations"
    )
    result = analyze_annotations(
        config_path,
        annotation_dir,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        runs_dir=Path(args.runs_dir) if args.runs_dir else None,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    status = "complete" if result["summary"]["analysis_complete"] else "needs adjudication"
    print(f"Human annotation analysis: {status}")
    print(f"Summary: {result['summary_path']}")
    print(f"Adjudication queue: {result['adjudication_queue.csv']}")


if __name__ == "__main__":
    main()
