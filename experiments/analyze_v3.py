"""Analyze automatic v3 generation metrics without changing v2 protocol files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from experiments.run_v3 import (
    RAW_FIELDS_V3,
    load_v3_config,
    validate_v3_run_bundle,
    v3_grid_items,
)
from learner.profiles_v3 import V3_PROFILES


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_SEED = 20260710
ANALYSIS_SOURCE_FILES_V3 = [
    "experiments/analyze_v3.py",
    "experiments/run_v3.py",
]
V3_AUTOMATIC_METRICS = [
    "format_exact_12_turn",
    "format_relaxed_10to14_alternating",
    "same_cefr_counterfactual_selectivity",
    "intended_frontier_recall",
    "counterfactual_frontier_recall",
    "visible_target_recall",
    "in_level_rate_lower_bound",
    "above_level_violation_rate_upper_bound",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision() -> str:
    value = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    if not value:
        raise RuntimeError("analysis Git revision is empty")
    return value


def read_v3_raw(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != RAW_FIELDS_V3:
            raise ValueError("v3 raw.csv header differs from the frozen runner contract")
        rows = list(reader)
    for row in rows:
        row["i"] = int(row["i"])
        for field in V3_AUTOMATIC_METRICS:
            value = row.get(field, "")
            row[field] = None if value == "" else float(value)
    return rows


def validate_v3_raw_grid(rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    expected = set(v3_grid_items(config))
    actual: set[tuple[str, str, str, int]] = set()
    for row in rows:
        if row.get("experiment_id") != config["experiment_id"]:
            raise ValueError("v3 raw row experiment_id mismatch")
        coordinate = (row["profile"], row["scenario"], row["condition"], row["i"])
        if coordinate in actual:
            raise ValueError(f"duplicate v3 raw coordinate: {coordinate}")
        actual.add(coordinate)
    if actual != expected:
        raise ValueError(
            f"v3 raw grid mismatch: expected={len(expected)} actual={len(actual)} "
            f"missing={len(expected - actual)} unexpected={len(actual - expected)}"
        )


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def paired_cluster_bootstrap(
    rows: list[dict[str, Any]],
    metric: str,
    *,
    first: str = "graph_targets",
    second: str = "cefr_only",
    seed: int = PROTOCOL_SEED,
    iterations: int = 10000,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        value = row.get(metric)
        if value is not None:
            grouped[(row["profile"], row["scenario"])][row["condition"]].append(
                float(value)
            )
    profile_effects: dict[tuple[str, str], float] = {}
    for coordinate, by_condition in grouped.items():
        if not by_condition[first] or not by_condition[second]:
            raise ValueError(f"unpaired v3 analysis cell for {metric}: {coordinate}")
        profile_effects[coordinate] = mean(by_condition[first]) - mean(by_condition[second])
    if not profile_effects:
        raise ValueError(f"no paired v3 values for {metric}")
    pair_scenario_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (profile, scenario), effect in profile_effects.items():
        pair_scenario_values[(V3_PROFILES[profile]["pair_id"], scenario)].append(effect)
    effects = {
        coordinate: mean(values)
        for coordinate, values in pair_scenario_values.items()
    }
    rng = random.Random(seed)
    pair_ids = sorted({pair_id for pair_id, _ in effects})
    scenarios = sorted({scenario for _, scenario in effects})
    complete_cross = (
        len(pair_ids) == 4
        and len(scenarios) == 10
        and set(effects)
        == {(pair_id, scenario) for pair_id in pair_ids for scenario in scenarios}
    )
    if complete_cross:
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
        design = "crossed_pair_and_scenario_cluster_resampling"
    else:
        # The fixed 20-call development check intentionally does not contain a
        # complete factorial grid, so it receives a descriptive iid bootstrap.
        values = list(profile_effects.values())
        estimates = [mean(rng.choice(values) for _ in values) for _ in range(iterations)]
        design = "development_profile_scenario_iid"
    return {
        "contrast": f"{first}_minus_{second}",
        "metric": metric,
        "first_condition": first,
        "second_condition": second,
        "mean_difference_first_minus_second": mean(effects.values()),
        "cluster_bootstrap_ci95_low": _percentile(estimates, 0.025),
        "cluster_bootstrap_ci95_high": _percentile(estimates, 0.975),
        "cluster_count": len(effects),
        "pair_cluster_count": len(pair_ids),
        "scenario_cluster_count": len(scenarios),
        "bootstrap_design": design,
        "bootstrap_iterations": iterations,
        "seed": seed,
        "analysis_role": "secondary_automatic",
    }


def summarize_v3(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    condition_rows = []
    for condition in config["conditions"]:
        members = [row for row in rows if row["condition"] == condition]
        for metric in V3_AUTOMATIC_METRICS:
            values = [float(row[metric]) for row in members if row.get(metric) is not None]
            condition_rows.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "n": len(values),
                    "mean": mean(values) if values else None,
                }
            )
    comparisons = [
        paired_cluster_bootstrap(rows, "same_cefr_counterfactual_selectivity"),
        paired_cluster_bootstrap(rows, "in_level_rate_lower_bound"),
    ]
    exact_rate = mean(float(row["format_exact_12_turn"]) for row in rows)
    relaxed_rate = mean(
        float(row["format_relaxed_10to14_alternating"]) for row in rows
    )
    return {
        "schema_version": 4,
        "experiment_id": config["experiment_id"],
        "stage": config["stage"],
        "row_count": len(rows),
        "expected_row_count": config["expected_calls"],
        "exact_12_turn_rate": exact_rate,
        "relaxed_10to14_alternating_rate": relaxed_rate,
        "format_gate_pass": exact_rate >= 0.95,
        "condition_rows": condition_rows,
        "automatic_comparisons": comparisons,
    }


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError(f"cannot write empty v3 analysis table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_v3(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_v3_config(config_path)
    result_dir = (ROOT / config["results_raw"]).parent
    bundle = validate_v3_run_bundle(config, config_path)
    rows = read_v3_raw(ROOT / config["results_raw"])
    validate_v3_raw_grid(rows, config)
    summary = summarize_v3(rows, config)
    summary["accepted_exact_12_turn_rate"] = bundle[
        "accepted_exact_12_turn_rate"
    ]
    summary["attempt_level_output_contract_rate"] = bundle[
        "attempt_level_output_contract_rate"
    ]
    summary["attempt_level_output_contract_rate_by_condition"] = bundle[
        "attempt_level_output_contract_rate_by_condition"
    ]
    summary["format_gate_pass"] = bundle["format_gate_pass"]
    summary["format_gate_scope"] = bundle["format_gate_scope"]
    summary["attempt_level_output_contract_role"] = bundle[
        "attempt_level_output_contract_role"
    ]
    summary["retry_audit"] = bundle["retry_audit"]
    summary["truncation_gate_pass"] = bundle["truncation_gate_pass"]
    summary["run_record_manifest_sha256"] = bundle[
        "run_record_manifest_sha256"
    ]
    summary_path = result_dir / "v3_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_csv(summary["condition_rows"], result_dir / "condition_summary.csv")
    _write_csv(
        summary["automatic_comparisons"], result_dir / "automatic_comparisons.csv"
    )
    protocol = {
        "schema_version": 4,
        "experiment_id": config["experiment_id"],
        "analysis_role": "secondary_automatic",
        "protocol_seed": PROTOCOL_SEED,
        "bootstrap_iterations": 10000,
        "config_sha256": _sha256(config_path),
        "analysis_git_revision": _git_revision(),
        "analysis_source_sha256": {
            relative: _sha256(ROOT / relative)
            for relative in ANALYSIS_SOURCE_FILES_V3
        },
        "analysis_artifacts": {
            name: _sha256(result_dir / name)
            for name in (
                "v3_summary.json",
                "condition_summary.csv",
                "automatic_comparisons.csv",
            )
        },
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    (result_dir / "analysis_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    if config["stage"] == "development":
        metadata_path = result_dir / "run_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError("v3 development run_metadata.json is missing")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        graph_rows = [row for row in rows if row["condition"] == "graph_targets"]
        visible_values = [
            float(row["visible_target_recall"])
            for row in graph_rows
            if row.get("visible_target_recall") is not None
        ]
        technical_checks = (
            len(rows) == 20
            and metadata.get("completed_files") == 20
            and metadata.get("error_count") == 0
            and summary["format_gate_pass"]
            and bundle["truncation_gate_pass"]
            and len(visible_values) == 10
        )
        validation = {
            "schema_version": 1,
            "experiment_id": config["experiment_id"],
            "status": (
                "ready_for_author_approval" if technical_checks else "failed"
            ),
            "technical_checks_pass": technical_checks,
            "completed": len(rows),
            "expected": 20,
            "error_count": metadata.get("error_count"),
            "exact_12_turn_rate": summary["exact_12_turn_rate"],
            "accepted_exact_12_turn_rate": bundle[
                "accepted_exact_12_turn_rate"
            ],
            "attempt_level_output_contract_rate": bundle[
                "attempt_level_output_contract_rate"
            ],
            "attempt_level_output_contract_rate_by_condition": bundle[
                "attempt_level_output_contract_rate_by_condition"
            ],
            "format_gate_pass": summary["format_gate_pass"],
            "format_gate_scope": bundle["format_gate_scope"],
            "attempt_level_output_contract_role": bundle[
                "attempt_level_output_contract_role"
            ],
            "truncation_gate_pass": bundle["truncation_gate_pass"],
            "graph_targets_mean_visible_target_recall": (
                mean(visible_values) if visible_values else None
            ),
            "target_density_role": "reported_for_author_review_no_automatic_threshold",
            "config_sha256": _sha256(config_path),
            "run_metadata_sha256": bundle["run_metadata_sha256"],
            "run_record_manifest_sha256": bundle[
                "run_record_manifest_sha256"
            ],
            "raw_csv_sha256": bundle["raw_csv_sha256"],
            "response_models": bundle["response_models"],
            "system_fingerprints": bundle["system_fingerprints"],
            "retry_audit_by_condition": bundle["retry_audit"]["by_condition"],
            "retry_audit_all": bundle["retry_audit"]["all"],
        }
        (result_dir / "dev_validation.json").write_text(
            json.dumps(validation, indent=2) + "\n", encoding="utf-8"
        )
        summary["development_validation"] = validation
    if config["stage"] == "pilot":
        metadata_path = result_dir / "run_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError("v3 pilot run_metadata.json is missing")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        validation = {
            "schema_version": 1,
            "experiment_id": config["experiment_id"],
            "status": "passed" if (
                len(rows) == 160
                and metadata.get("completed_files") == 160
                and metadata.get("error_count") == 0
                and summary["format_gate_pass"]
                and bundle["truncation_gate_pass"]
            ) else "failed",
            "completed": len(rows),
            "expected": 160,
            "error_count": metadata.get("error_count"),
            "exact_12_turn_rate": summary["exact_12_turn_rate"],
            "accepted_exact_12_turn_rate": bundle[
                "accepted_exact_12_turn_rate"
            ],
            "attempt_level_output_contract_rate": bundle[
                "attempt_level_output_contract_rate"
            ],
            "attempt_level_output_contract_rate_by_condition": bundle[
                "attempt_level_output_contract_rate_by_condition"
            ],
            "format_gate_pass": summary["format_gate_pass"],
            "format_gate_scope": bundle["format_gate_scope"],
            "attempt_level_output_contract_role": bundle[
                "attempt_level_output_contract_role"
            ],
            "truncation_gate_pass": bundle["truncation_gate_pass"],
            "config_sha256": _sha256(config_path),
            "run_metadata_sha256": bundle["run_metadata_sha256"],
            "run_record_manifest_sha256": bundle[
                "run_record_manifest_sha256"
            ],
            "raw_csv_sha256": bundle["raw_csv_sha256"],
            "response_models": bundle["response_models"],
            "system_fingerprints": bundle["system_fingerprints"],
            "retry_audit_by_condition": bundle["retry_audit"]["by_condition"],
            "retry_audit_all": bundle["retry_audit"]["all"],
        }
        (result_dir / "pilot_validation.json").write_text(
            json.dumps(validation, indent=2) + "\n", encoding="utf-8"
        )
        summary["pilot_validation"] = validation
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config-v3.yaml"))
    args = parser.parse_args()
    summary = analyze_v3(Path(args.config))
    print(json.dumps({key: summary[key] for key in ("experiment_id", "stage", "row_count", "exact_12_turn_rate", "format_gate_pass")}, indent=2))


if __name__ == "__main__":
    main()
