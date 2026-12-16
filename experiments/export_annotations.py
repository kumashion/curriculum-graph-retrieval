"""Export balanced, blinded human-annotation packets from v2 run records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
V2_CONDITIONS = {
    "cefr_only",
    "profile_prompt",
    "target_list",
    "full_kg",
    "wrong_profile",
}
TARGET_BEARING_CONDITIONS = {"target_list", "full_kg", "wrong_profile"}

OUTPUT_FIELDS = [
    "annotation_id",
    "scenario",
    "evaluation_cefr",
    "dialogue",
    "reviewer_id",
    "naturalness_rating_1to5",
    "coherence_rating_1to5",
    "scenario_fit_rating_1to5",
    "level_appropriateness_rating_1to5",
    "reviewer_notes",
]
TARGET_FIELDS = [
    "target_annotation_id",
    "annotation_id",
    "scenario",
    "evaluation_cefr",
    "dialogue",
    "target_id",
    "target_kind",
    "target_label",
    "construction_cefr",
    "target_gloss",
    "reviewer_id",
    "realized",
    "correct",
    "natural",
    "reviewer_notes",
]
KEY_FIELDS = [
    "target_annotation_id",
    "annotation_id",
    "experiment_id",
    "profile",
    "source_profile",
    "counterfactual_profile",
    "condition",
    "index",
    "scenario",
    "run_file",
    "target_id",
    "intended_role",
    "counterfactual_role",
    "visible_role",
    "visible_lesson_role",
]

OUTPUT_IMMUTABLE_FIELDS = [
    "annotation_id",
    "scenario",
    "evaluation_cefr",
    "dialogue",
]
TARGET_IMMUTABLE_FIELDS = [
    "target_annotation_id",
    "annotation_id",
    "scenario",
    "evaluation_cefr",
    "dialogue",
    "target_id",
    "target_kind",
    "target_label",
    "construction_cefr",
    "target_gloss",
]
DEFAULT_REVIEWER_IDS = ("R1", "R2")

Coordinate = tuple[str, str, str, int]
Cell = tuple[str, str, str]


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("config must be a mapping")
    required = {
        "experiment_id",
        "profiles",
        "scenarios",
        "conditions",
        "n_per_cell",
        "runs_dir",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"config missing required fields: {missing}")
    for field in ("profiles", "scenarios", "conditions"):
        values = payload[field]
        if (
            not isinstance(values, list)
            or not values
            or not all(isinstance(value, str) and value for value in values)
            or len(values) != len(set(values))
        ):
            raise ValueError(f"config {field} must be a non-empty unique list")
    if set(payload["conditions"]) != V2_CONDITIONS:
        raise ValueError(
            f"v2 annotation export requires conditions {sorted(V2_CONDITIONS)}"
        )
    if not isinstance(payload["experiment_id"], str) or not payload["experiment_id"]:
        raise ValueError("config experiment_id must be a non-empty string")
    if not isinstance(payload["n_per_cell"], int) or payload["n_per_cell"] <= 0:
        raise ValueError("config n_per_cell must be a positive integer")
    return payload


def _target_map(lesson: Any, role: str, path: Path) -> dict[str, dict[str, Any]]:
    if not isinstance(lesson, dict) or not isinstance(lesson.get("targets"), list):
        raise ValueError(f"{path}: {role}_lesson must contain a targets list")
    targets: dict[str, dict[str, Any]] = {}
    for node in lesson["targets"]:
        if not isinstance(node, dict):
            raise ValueError(f"{path}: {role} target must be a mapping")
        node_id = node.get("id")
        kind = node.get("kind")
        if not isinstance(node_id, str) or not node_id:
            raise ValueError(f"{path}: {role} target has no valid id")
        if kind not in {"lexical", "grammatical"}:
            raise ValueError(f"{path}: target {node_id} has invalid kind {kind!r}")
        if node_id in targets:
            raise ValueError(f"{path}: duplicate {role} target id {node_id}")
        targets[node_id] = dict(node)
    if not targets:
        raise ValueError(f"{path}: {role} lesson has no targets")
    return targets


def _merge_target_metadata(
    intended: dict[str, dict[str, Any]],
    counterfactual: dict[str, dict[str, Any]],
    path: Path,
) -> dict[str, dict[str, Any]]:
    merged = {node_id: dict(node) for node_id, node in intended.items()}
    for node_id, node in counterfactual.items():
        if node_id in merged:
            for field in ("kind", "label", "cefr", "pos", "gloss"):
                left = merged[node_id].get(field)
                right = node.get(field)
                if (
                    left is not None
                    and left != ""
                    and right is not None
                    and right != ""
                    and left != right
                ):
                    raise ValueError(
                        f"{path}: conflicting metadata for target {node_id}/{field}"
                    )
            merged[node_id].update(
                {
                    key: value
                    for key, value in node.items()
                    if value is not None and value != ""
                }
            )
        else:
            merged[node_id] = dict(node)
    return merged


def _validate_run(
    payload: Any,
    path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: run payload must be a mapping")
    required = {
        "schema_version",
        "experiment_id",
        "profile",
        "source_profile",
        "counterfactual_profile",
        "scenario",
        "condition",
        "index",
        "target_cefr",
        "dialogue",
        "intended_lesson",
        "counterfactual_lesson",
        "visible_lesson",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"{path}: v2 run missing required fields: {missing}")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 2:
        raise ValueError(f"{path}: schema_version must equal 2")
    if payload["experiment_id"] != config["experiment_id"]:
        raise ValueError(
            f"{path}: experiment_id mismatch: expected {config['experiment_id']!r}, "
            f"got {payload['experiment_id']!r}"
        )
    profile = payload["profile"]
    counterpart = payload["counterfactual_profile"]
    condition = payload["condition"]
    if profile not in config["profiles"]:
        raise ValueError(f"{path}: profile outside configured grid: {profile!r}")
    if counterpart not in config["profiles"] or counterpart == profile:
        raise ValueError(f"{path}: invalid counterfactual_profile {counterpart!r}")
    if payload["scenario"] not in config["scenarios"]:
        raise ValueError(f"{path}: scenario outside configured grid")
    if condition not in config["conditions"]:
        raise ValueError(f"{path}: condition outside configured grid: {condition!r}")
    if type(payload["index"]) is not int or not 0 <= payload["index"] < int(
        config["n_per_cell"]
    ):
        raise ValueError(f"{path}: index outside configured grid")
    if not isinstance(payload["target_cefr"], str) or not payload["target_cefr"]:
        raise ValueError(f"{path}: target_cefr must be a non-empty string")
    if not isinstance(payload["dialogue"], str) or not payload["dialogue"].strip():
        raise ValueError(f"{path}: dialogue must be non-empty")

    expected_source = counterpart if condition == "wrong_profile" else profile
    if payload["source_profile"] != expected_source:
        raise ValueError(
            f"{path}: source_profile must be {expected_source!r} for {condition}"
        )

    intended = _target_map(payload["intended_lesson"], "intended", path)
    counterfactual = _target_map(
        payload["counterfactual_lesson"], "counterfactual", path
    )
    union = _merge_target_metadata(intended, counterfactual, path)

    if condition not in TARGET_BEARING_CONDITIONS:
        if payload["visible_lesson"] is not None:
            raise ValueError(f"{path}: {condition} must have visible_lesson=null")
        visible: dict[str, dict[str, Any]] = {}
        visible_lesson_role = "none"
    else:
        visible = _target_map(payload["visible_lesson"], "visible", path)
        visible_lesson_role = (
            "counterfactual" if condition == "wrong_profile" else "intended"
        )
        expected_visible = (
            counterfactual if visible_lesson_role == "counterfactual" else intended
        )
        if set(visible) != set(expected_visible):
            raise ValueError(
                f"{path}: visible targets do not match {visible_lesson_role} lesson"
            )

    return {
        "payload": payload,
        "path": path,
        "intended": intended,
        "counterfactual": counterfactual,
        "visible": visible,
        "union": union,
        "visible_lesson_role": visible_lesson_role,
    }


def load_run_grid(
    config: dict[str, Any], runs_dir: Path
) -> dict[Coordinate, dict[str, Any]]:
    """Load and strictly validate one complete v2 experiment grid."""

    if not runs_dir.is_dir():
        raise FileNotFoundError(f"runs directory not found: {runs_dir}")
    paths = sorted(runs_dir.rglob("*.json"))
    if not paths:
        raise ValueError(f"runs directory contains no JSON records: {runs_dir}")

    expected = {
        (profile, scenario, condition, index)
        for profile in config["profiles"]
        for scenario in config["scenarios"]
        for condition in config["conditions"]
        for index in range(int(config["n_per_cell"]))
    }
    indexed: dict[Coordinate, dict[str, Any]] = {}
    counterparts_by_profile: dict[str, set[str]] = defaultdict(set)
    levels_by_profile: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid run JSON {path}: {error}") from error
        record = _validate_run(payload, path, config)
        coordinate: Coordinate = (
            payload["profile"],
            payload["scenario"],
            payload["condition"],
            payload["index"],
        )
        if coordinate in indexed:
            raise ValueError(f"duplicate run coordinate: {coordinate}")
        if coordinate not in expected:
            raise ValueError(f"run coordinate outside configured grid: {coordinate}")
        indexed[coordinate] = record
        counterparts_by_profile[payload["profile"]].add(
            payload["counterfactual_profile"]
        )
        levels_by_profile[payload["profile"]].add(payload["target_cefr"])

    missing = sorted(expected - set(indexed))
    if missing:
        raise ValueError(
            f"incomplete v2 run grid: missing={len(missing)} first_missing={missing[:3]}"
        )
    for profile in config["profiles"]:
        counterparts = counterparts_by_profile[profile]
        if len(counterparts) != 1:
            raise ValueError(
                f"profile {profile} must have exactly one counterfactual profile"
            )
        counterpart = next(iter(counterparts))
        if counterparts_by_profile.get(counterpart) != {profile}:
            raise ValueError(
                f"counterfactual profile mapping is not reciprocal: "
                f"{profile}->{counterpart}"
            )
        if levels_by_profile[profile] != levels_by_profile[counterpart]:
            raise ValueError(
                f"matched profiles {profile}/{counterpart} must share target_cefr"
            )
        if len(levels_by_profile[profile]) != 1:
            raise ValueError(f"profile {profile} has inconsistent target_cefr values")
    return indexed


def sample_balanced(
    indexed: dict[Coordinate, dict[str, Any]],
    config: dict[str, Any],
    *,
    sample_per_cell: int = 1,
    seed: int = 20260710,
) -> list[dict[str, Any]]:
    """Sample equally within each profile × scenario × condition cell."""

    if sample_per_cell <= 0:
        raise ValueError("sample_per_cell must be positive")
    if sample_per_cell > int(config["n_per_cell"]):
        raise ValueError("sample_per_cell exceeds configured n_per_cell")
    rng = random.Random(seed)
    selected = []
    for profile in config["profiles"]:
        for scenario in config["scenarios"]:
            for condition in config["conditions"]:
                members = [
                    indexed[(profile, scenario, condition, index)]
                    for index in range(int(config["n_per_cell"]))
                ]
                selected.extend(rng.sample(members, k=sample_per_cell))
    rng.shuffle(selected)
    return selected


def build_annotation_tables(
    selected: list[dict[str, Any]],
    *,
    experiment_id: str,
    runs_dir: Path,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build two blinded reviewer tables and one private target-role key."""

    output_rows = []
    target_items = []
    for number, record in enumerate(selected, start=1):
        payload = record["payload"]
        annotation_id = f"A{number:04d}"
        output_rows.append(
            {
                "annotation_id": annotation_id,
                "scenario": payload["scenario"],
                "evaluation_cefr": payload["target_cefr"],
                "dialogue": payload["dialogue"],
                "reviewer_id": "",
                "naturalness_rating_1to5": "",
                "coherence_rating_1to5": "",
                "scenario_fit_rating_1to5": "",
                "level_appropriateness_rating_1to5": "",
                "reviewer_notes": "",
            }
        )
        for target_id in sorted(record["union"]):
            target_items.append(
                {
                    "annotation_id": annotation_id,
                    "record": record,
                    "target_id": target_id,
                    "target": record["union"][target_id],
                }
            )

    random.Random(seed ^ 0xA770).shuffle(target_items)
    target_rows = []
    key_rows = []
    for number, item in enumerate(target_items, start=1):
        target_annotation_id = f"T{number:06d}"
        record = item["record"]
        payload = record["payload"]
        target_id = item["target_id"]
        target = item["target"]
        target_rows.append(
            {
                "target_annotation_id": target_annotation_id,
                "annotation_id": item["annotation_id"],
                "scenario": payload["scenario"],
                "evaluation_cefr": payload["target_cefr"],
                "dialogue": payload["dialogue"],
                "target_id": target_id,
                "target_kind": target.get("kind", ""),
                "target_label": target.get("label", target_id),
                "construction_cefr": target.get("cefr") or "",
                "target_gloss": target.get("gloss") or "",
                "reviewer_id": "",
                "realized": "",
                "correct": "",
                "natural": "",
                "reviewer_notes": "",
            }
        )
        key_rows.append(
            {
                "target_annotation_id": target_annotation_id,
                "annotation_id": item["annotation_id"],
                "experiment_id": experiment_id,
                "profile": payload["profile"],
                "source_profile": payload["source_profile"],
                "counterfactual_profile": payload["counterfactual_profile"],
                "condition": payload["condition"],
                "index": payload["index"],
                "scenario": payload["scenario"],
                "run_file": record["path"].relative_to(runs_dir).as_posix(),
                "target_id": target_id,
                "intended_role": int(target_id in record["intended"]),
                "counterfactual_role": int(target_id in record["counterfactual"]),
                "visible_role": int(target_id in record["visible"]),
                "visible_lesson_role": record["visible_lesson_role"],
            }
        )
    return output_rows, target_rows, key_rows


def _write_csv(rows: list[dict[str, Any]], fields: list[str], path: Path) -> None:
    if not rows:
        raise ValueError(f"cannot write empty annotation table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def blinded_content_sha256(
    rows: list[dict[str, Any]], fields: list[str]
) -> str:
    """Hash only immutable blinded content, independent of reviewer responses."""

    normalized = [
        {field: "" if row.get(field) is None else str(row.get(field, "")) for field in fields}
        for row in rows
    ]
    payload = json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_records_digest(selected: list[dict[str, Any]], runs_dir: Path) -> str:
    records = sorted(
        {
            record["path"].relative_to(runs_dir).as_posix(): _file_sha256(
                record["path"]
            )
            for record in selected
        }.items()
    )
    payload = json.dumps(records, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _reviewer_rows(
    rows: list[dict[str, Any]], reviewer_id: str
) -> list[dict[str, Any]]:
    return [{**row, "reviewer_id": reviewer_id} for row in rows]


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def export_annotations(
    config_path: Path,
    *,
    runs_dir: Path | None = None,
    output_dir: Path | None = None,
    sample_per_cell: int = 1,
    seed: int = 20260710,
    reviewer_ids: tuple[str, str] = DEFAULT_REVIEWER_IDS,
) -> dict[str, Any]:
    if (
        len(reviewer_ids) != 2
        or any(not isinstance(value, str) or not value.strip() for value in reviewer_ids)
        or len(set(reviewer_ids)) != 2
        or any(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value.strip()) is None
            for value in reviewer_ids
        )
    ):
        raise ValueError(
            "exactly two distinct filesystem-safe reviewer ids are required"
        )
    reviewer_ids = tuple(value.strip() for value in reviewer_ids)
    config = load_config(config_path)
    resolved_runs = runs_dir or _project_path(config["runs_dir"])
    default_result_path = _project_path(
        config.get("results_raw", "results/raw.csv")
    )
    resolved_output = output_dir or default_result_path.parent / "annotations"
    indexed = load_run_grid(config, resolved_runs)
    selected = sample_balanced(
        indexed,
        config,
        sample_per_cell=sample_per_cell,
        seed=seed,
    )
    outputs, targets, key = build_annotation_tables(
        selected,
        experiment_id=config["experiment_id"],
        runs_dir=resolved_runs,
        seed=seed,
    )
    reviewer_paths: dict[str, dict[str, Path]] = {}
    for reviewer_id in reviewer_ids:
        reviewer_dir = resolved_output / f"reviewer_{reviewer_id}"
        output_path = reviewer_dir / "annotation_outputs.csv"
        target_path = reviewer_dir / "annotation_targets.csv"
        _write_csv(_reviewer_rows(outputs, reviewer_id), OUTPUT_FIELDS, output_path)
        _write_csv(_reviewer_rows(targets, reviewer_id), TARGET_FIELDS, target_path)
        reviewer_paths[reviewer_id] = {
            "annotation_outputs": output_path,
            "annotation_targets": target_path,
        }

    private_dir = resolved_output / "private"
    key_path = private_dir / "annotation_key.csv"
    _write_csv(key, KEY_FIELDS, key_path)
    manifest = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "reviewer_ids": list(reviewer_ids),
        "seed": seed,
        "sample_per_cell": sample_per_cell,
        "sampled_outputs": len(outputs),
        "sampled_target_decisions": len(targets),
        "output_immutable_fields": OUTPUT_IMMUTABLE_FIELDS,
        "target_immutable_fields": TARGET_IMMUTABLE_FIELDS,
        "output_blinded_content_sha256": blinded_content_sha256(
            outputs, OUTPUT_IMMUTABLE_FIELDS
        ),
        "target_blinded_content_sha256": blinded_content_sha256(
            targets, TARGET_IMMUTABLE_FIELDS
        ),
        "annotation_key_sha256": _file_sha256(key_path),
        "config_sha256": _file_sha256(config_path),
        "selected_run_records_sha256": _run_records_digest(selected, resolved_runs),
    }
    manifest_path = private_dir / "annotation_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    first_reviewer = reviewer_ids[0]
    return {
        # Preserve the legacy keys by pointing them at the first reviewer's
        # independent packet. New consumers should use reviewer_packets.
        "annotation_outputs": reviewer_paths[first_reviewer]["annotation_outputs"],
        "annotation_targets": reviewer_paths[first_reviewer]["annotation_targets"],
        "annotation_key": key_path,
        "annotation_manifest": manifest_path,
        "reviewer_packets": reviewer_paths,
        "sampled_outputs": len(outputs),
        "sampled_target_decisions": len(targets),
        "sample_per_cell": sample_per_cell,
        "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config.yaml"))
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--sample-per-cell", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--reviewer-id",
        action="append",
        dest="reviewer_ids",
        help="reviewer id; pass exactly twice (defaults: R1 and R2)",
    )
    args = parser.parse_args()

    result = export_annotations(
        Path(args.config),
        runs_dir=Path(args.runs_dir) if args.runs_dir else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        sample_per_cell=args.sample_per_cell,
        seed=args.seed,
        reviewer_ids=tuple(args.reviewer_ids or DEFAULT_REVIEWER_IDS),
    )
    print(
        f"Exported {result['sampled_outputs']} blinded outputs and "
        f"{result['sampled_target_decisions']} target decisions"
    )
    for reviewer_id, paths in result["reviewer_packets"].items():
        print(f"Reviewer {reviewer_id} output ratings: {paths['annotation_outputs']}")
        print(f"Reviewer {reviewer_id} target ratings: {paths['annotation_targets']}")
    print(f"PRIVATE unblinding key: {result['annotation_key']}")
    print(f"PRIVATE annotation manifest: {result['annotation_manifest']}")


if __name__ == "__main__":
    main()
