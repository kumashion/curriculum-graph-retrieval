"""Export deterministic, blinded v3 review packets as local HTML apps."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

from experiments.review_app_v3 import render_v3_review_app
from experiments.run_v3 import file_sha256, load_v3_config, v3_grid_items
from generation.generate import sha256_json
from generation.generate_v3 import v3_profile_pairs


ROOT = Path(__file__).resolve().parents[1]
REVIEWER_IDS = ("R1", "R2")
DIALOGUE_REVIEW_RUBRIC_VERSION = "v3-dialogue-review-2"
DIALOGUE_REVIEW_RUBRIC_SOURCE = (
    ROOT / "paper_output" / "V3_DIALOGUE_REVIEW_RUBRIC.md"
)
DIALOGUE_REVIEW_RUBRIC_FILENAME = "DIALOGUE_REVIEW_RUBRIC.md"
V3_ANNOTATION_EXPORT_SOURCE_FILES = (
    "experiments/export_annotations_v3.py",
    "experiments/review_app_v3.py",
    "paper_output/V3_DIALOGUE_REVIEW_RUBRIC.md",
)


def v3_annotation_export_source_sha256s() -> dict[str, str]:
    return {
        relative: file_sha256(ROOT / relative)
        for relative in V3_ANNOTATION_EXPORT_SOURCE_FILES
    }


def annotation_export_git_revision() -> str:
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    if not revision:
        raise RuntimeError("v3 annotation export Git revision is empty")
    return revision


def v3_dialogue_rubric_metadata() -> dict[str, str]:
    if not DIALOGUE_REVIEW_RUBRIC_SOURCE.is_file():
        raise FileNotFoundError(
            f"v3 dialogue review rubric not found: {DIALOGUE_REVIEW_RUBRIC_SOURCE}"
        )
    return {
        "version": DIALOGUE_REVIEW_RUBRIC_VERSION,
        "guide_file": DIALOGUE_REVIEW_RUBRIC_FILENAME,
        "guide_sha256": file_sha256(DIALOGUE_REVIEW_RUBRIC_SOURCE),
    }


def _ascii_apostrophes(value: Any) -> Any:
    if isinstance(value, str):
        return (
            value.replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u02bc", "'")
        )
    return value


def _target_map(lesson: Any, label: str, path: Path) -> dict[str, dict[str, Any]]:
    if not isinstance(lesson, dict) or not isinstance(lesson.get("targets"), list):
        raise ValueError(f"{path}: {label} lesson has no targets list")
    mapped: dict[str, dict[str, Any]] = {}
    for node in lesson["targets"]:
        if not isinstance(node, dict):
            raise ValueError(f"{path}: {label} target must be an object")
        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id:
            raise ValueError(f"{path}: {label} target is missing id")
        if node.get("kind") not in {"lexical", "grammatical"}:
            raise ValueError(f"{path}: {label} target {node_id} has invalid kind")
        if node_id in mapped:
            raise ValueError(f"{path}: duplicate {label} target {node_id}")
        mapped[node_id] = dict(node)
    kinds = [node.get("kind") for node in mapped.values()]
    if len(mapped) != 3 or kinds.count("lexical") != 2 or kinds.count("grammatical") != 1:
        raise ValueError(f"{path}: {label} lesson must contain exactly 2 lexical + 1 grammar")
    return mapped


def _automatic_matcher_hit(
    payload: dict[str, Any],
    *,
    target_id: str,
    role: str,
    kind: str,
    path: Path,
) -> int:
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"{path}: missing automatic metrics")
    suffix = "lex_hits" if kind == "lexical" else "gram_hits"
    metric = f"{role}_{suffix}"
    hits = metrics.get(metric)
    if not isinstance(hits, dict) or target_id not in hits:
        raise ValueError(f"{path}: missing automatic matcher hit for {role}/{target_id}")
    value = hits[target_id]
    if type(value) not in (bool, int) or value not in (False, True, 0, 1):
        raise ValueError(f"{path}: automatic matcher hit must be binary for {target_id}")
    return int(bool(value))


def validate_v3_run(
    payload: Any,
    path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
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
        "metrics",
    }
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError(f"{path}: incomplete v3 run payload")
    if payload["schema_version"] != 4 or payload["experiment_id"] != config["experiment_id"]:
        raise ValueError(f"{path}: v3 schema/experiment mismatch")
    profile = payload["profile"]
    counterpart = payload["counterfactual_profile"]
    if profile not in config["profiles"] or counterpart not in config["profiles"] or profile == counterpart:
        raise ValueError(f"{path}: invalid v3 profile pair")
    if payload["source_profile"] != profile:
        raise ValueError(f"{path}: v3 source_profile must equal profile")
    if payload["scenario"] not in config["scenarios"] or payload["condition"] not in config["conditions"]:
        raise ValueError(f"{path}: coordinate is outside the v3 grid")
    index = payload["index"]
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < config["n_per_cell"]:
        raise ValueError(f"{path}: v3 index is outside the grid")
    if not isinstance(payload["dialogue"], str) or not payload["dialogue"].strip():
        raise ValueError(f"{path}: dialogue is empty")
    intended = _target_map(payload["intended_lesson"], "intended", path)
    counterfactual = _target_map(payload["counterfactual_lesson"], "counterfactual", path)
    if set(intended) & set(counterfactual):
        raise ValueError(f"{path}: intended and counterfactual frontiers must be disjoint")
    if payload["condition"] == "cefr_only":
        if payload["visible_lesson"] is not None:
            raise ValueError(f"{path}: cefr_only must hide the lesson")
    else:
        visible = _target_map(payload["visible_lesson"], "visible", path)
        if set(visible) != set(intended):
            raise ValueError(f"{path}: graph_targets must expose only the intended frontier")
    automatic_matcher_hits: dict[str, int] = {}
    for role, targets in (("intended", intended), ("counterfactual", counterfactual)):
        for target_id, target in targets.items():
            automatic_matcher_hits[target_id] = _automatic_matcher_hit(
                payload,
                target_id=target_id,
                role=role,
                kind=target["kind"],
                path=path,
            )
    return {
        "payload": payload,
        "path": path,
        "intended": intended,
        "counterfactual": counterfactual,
        "automatic_matcher_hits": automatic_matcher_hits,
    }


def load_v3_run_grid(
    config: dict[str, Any], runs_dir: Path
) -> dict[tuple[str, str, str, int], dict[str, Any]]:
    expected = set(v3_grid_items(config))
    indexed: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"v3 runs directory not found: {runs_dir}")
    for path in sorted(runs_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid v3 run JSON {path}") from error
        record = validate_v3_run(payload, path, config)
        coordinate = (
            payload["profile"],
            payload["scenario"],
            payload["condition"],
            payload["index"],
        )
        if coordinate not in expected:
            raise ValueError(f"unexpected v3 run coordinate: {coordinate}")
        if coordinate in indexed:
            raise ValueError(f"duplicate v3 run coordinate: {coordinate}")
        indexed[coordinate] = record
    if set(indexed) != expected:
        missing = sorted(expected - set(indexed))
        raise ValueError(f"incomplete v3 run grid: missing={len(missing)} first={missing[:3]}")
    return indexed


def select_v3_human_sample(
    indexed: dict[tuple[str, str, str, int], dict[str, Any]],
    config: dict[str, Any],
    *,
    seed: int = 20260710,
) -> list[dict[str, Any]]:
    """Choose one balanced profile per pair-scenario and both matched arms."""

    if config["stage"] != "full" or config["n_per_cell"] != 5:
        raise ValueError("v3 main human sample requires the 800-output full config")
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for pair_index, (left, right) in enumerate(v3_profile_pairs()):
        offset = rng.randrange(2)
        for scenario_index, scenario in enumerate(config["scenarios"]):
            profile = (left, right)[(scenario_index + offset) % 2]
            replicate = rng.randrange(config["n_per_cell"])
            pair_id = f"pair_{pair_index + 1:02d}"
            unit_id = f"{pair_id}_scenario_{scenario_index + 1:02d}"
            for condition in config["conditions"]:
                record = dict(indexed[(profile, scenario, condition, replicate)])
                record["pair_id"] = pair_id
                record["unit_id"] = unit_id
                selected.append(record)
    if len(selected) != 80:
        raise AssertionError(f"v3 human sampling contract produced {len(selected)} outputs")
    random.Random(seed ^ 0xA773).shuffle(selected)
    return selected


def _target_public(node: dict[str, Any]) -> dict[str, Any]:
    return {
        "target_kind": node["kind"],
        "target_label": _ascii_apostrophes(node.get("label", node["id"])),
        "target_gloss": _ascii_apostrophes(node.get("gloss", "")),
        "construction_cefr": node.get("cefr", ""),
    }


def build_v3_annotation_materials(
    selected: list[dict[str, Any]],
    *,
    experiment_id: str,
    runs_dir: Path,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for output_number, record in enumerate(selected, start=1):
        payload = record["payload"]
        annotation_id = f"V3A{output_number:04d}"
        union = {**record["intended"], **record["counterfactual"]}
        public_targets: list[dict[str, Any]] = []
        for target_number, target_id in enumerate(sorted(union), start=1):
            target_annotation_id = f"{annotation_id}T{target_number:02d}"
            public = {
                "target_annotation_id": target_annotation_id,
                **_target_public(union[target_id]),
            }
            public_targets.append(public)
            key_rows.append(
                {
                    "target_annotation_id": target_annotation_id,
                    "annotation_id": annotation_id,
                    "experiment_id": experiment_id,
                    "pair_id": record["pair_id"],
                    "unit_id": record["unit_id"],
                    "profile": payload["profile"],
                    "counterfactual_profile": payload["counterfactual_profile"],
                    "condition": payload["condition"],
                    "index": payload["index"],
                    "scenario": payload["scenario"],
                    "run_file": record["path"].relative_to(runs_dir).as_posix(),
                    "target_id": target_id,
                    "target_kind": union[target_id]["kind"],
                    "intended_role": int(target_id in record["intended"]),
                    "counterfactual_role": int(target_id in record["counterfactual"]),
                    "visible_role": int(
                        payload["condition"] == "graph_targets"
                        and target_id in record["intended"]
                    ),
                    "automatic_matcher_hit": record["automatic_matcher_hits"][
                        target_id
                    ],
                }
            )
        items.append(
            {
                "annotation_id": annotation_id,
                "scenario": payload["scenario"],
                "evaluation_cefr": payload["target_cefr"],
                # Preserve raw model text in the run record while giving both
                # reviewers the same ASCII-normalized typography.
                "dialogue": _ascii_apostrophes(payload["dialogue"]),
                "targets": public_targets,
            }
        )
    random.Random(seed ^ 0x7A63).shuffle(key_rows)
    return items, key_rows


def _packet_hash(packet: dict[str, Any]) -> str:
    unsigned = {key: value for key, value in packet.items() if key != "packet_sha256"}
    return sha256_json(unsigned)


def export_v3_annotations(
    config_path: Path,
    *,
    runs_dir: Path | None = None,
    output_dir: Path | None = None,
    seed: int = 20260710,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_v3_config(config_path)
    if seed != config["seed"]:
        raise ValueError("v3 annotation seed must equal the frozen config seed")
    resolved_runs = (runs_dir or ROOT / config["runs_dir"]).resolve()
    resolved_output = (
        output_dir or (ROOT / config["results_raw"]).parent / "annotations"
    ).resolve()
    if resolved_output.exists() and any(resolved_output.iterdir()):
        raise FileExistsError(f"refusing to replace existing v3 annotations: {resolved_output}")
    indexed = load_v3_run_grid(config, resolved_runs)
    selected = select_v3_human_sample(indexed, config, seed=seed)
    items, key_rows = build_v3_annotation_materials(
        selected,
        experiment_id=config["experiment_id"],
        runs_dir=resolved_runs,
        seed=seed,
    )
    resolved_output.mkdir(parents=True, exist_ok=True)
    rubric = v3_dialogue_rubric_metadata()
    shutil.copy2(
        DIALOGUE_REVIEW_RUBRIC_SOURCE,
        resolved_output / DIALOGUE_REVIEW_RUBRIC_FILENAME,
    )
    reviewer_files: dict[str, dict[str, str]] = {}
    for reviewer_id in REVIEWER_IDS:
        packet = {
            "schema_version": 3,
            "experiment_id": config["experiment_id"],
            "reviewer_id": reviewer_id,
            "instructions_version": DIALOGUE_REVIEW_RUBRIC_VERSION,
            "rubric": rubric,
            "items": items,
        }
        packet["packet_sha256"] = _packet_hash(packet)
        reviewer_dir = resolved_output / f"reviewer_{reviewer_id}"
        reviewer_dir.mkdir(parents=True)
        packet_path = reviewer_dir / "review_packet.json"
        app_path = reviewer_dir / "review_app.html"
        reviewer_rubric_path = reviewer_dir / DIALOGUE_REVIEW_RUBRIC_FILENAME
        shutil.copy2(DIALOGUE_REVIEW_RUBRIC_SOURCE, reviewer_rubric_path)
        packet_path.write_text(
            json.dumps(packet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        app_path.write_text(render_v3_review_app(packet), encoding="utf-8")
        reviewer_files[reviewer_id] = {
            "packet": packet_path.relative_to(resolved_output).as_posix(),
            "app": app_path.relative_to(resolved_output).as_posix(),
            "packet_sha256": file_sha256(packet_path),
            "app_sha256": file_sha256(app_path),
            "rubric": reviewer_rubric_path.relative_to(resolved_output).as_posix(),
            "rubric_sha256": file_sha256(reviewer_rubric_path),
        }
    private_dir = resolved_output / "private"
    private_dir.mkdir()
    key_path = private_dir / "annotation_key.json"
    key_path.write_text(
        json.dumps(key_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    completed_dir = resolved_output / "completed"
    completed_dir.mkdir()
    (completed_dir / "README.txt").write_text(
        "Place v3_review_R1_completed.json and v3_review_R2_completed.json here.\n",
        encoding="ascii",
    )
    run_digest = hashlib.sha256(
        json.dumps(
            sorted(
                (row["run_file"], file_sha256(resolved_runs / row["run_file"]))
                for row in key_rows
            ),
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema_version": 3,
        "experiment_id": config["experiment_id"],
        "seed": config["seed"],
        "config_sha256": file_sha256(config_path),
        "reviewer_ids": list(REVIEWER_IDS),
        "sample_design": "one balanced profile per profile-pair/scenario; matched index for both conditions",
        "sampled_profile_pair_scenario_units": 40,
        "sampled_outputs": len(items),
        "sampled_target_decisions": len(key_rows),
        "rubric": rubric,
        "reviewer_files": reviewer_files,
        "annotation_key_sha256": file_sha256(key_path),
        "selected_run_records_sha256": run_digest,
        "export_git_revision": annotation_export_git_revision(),
        "export_source_sha256": v3_annotation_export_source_sha256s(),
    }
    manifest_path = private_dir / "annotation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "output_dir": resolved_output,
        "manifest": manifest_path,
        "annotation_key": key_path,
        "sampled_outputs": len(items),
        "sampled_target_decisions": len(key_rows),
        "reviewer_files": reviewer_files,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config-v3.yaml"))
    parser.add_argument("--runs-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--seed", type=int, default=20260710)
    args = parser.parse_args()
    result = export_v3_annotations(
        Path(args.config),
        runs_dir=Path(args.runs_dir) if args.runs_dir else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        seed=args.seed,
    )
    print(f"Reviewer apps: {result['output_dir']}")
    print(f"Sampled outputs per reviewer: {result['sampled_outputs']}")
    print(f"Target decisions per reviewer: {result['sampled_target_decisions']}")
    print(f"Private key: {result['annotation_key']}")


if __name__ == "__main__":
    main()
