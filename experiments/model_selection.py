"""Run and blind the development-only DeepSeek mode-selection comparison."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import yaml

from generation.generate import (
    NonRetryableGeneratorError,
    generate_one,
    git_revision,
    load_generator_env,
    normalize_generation_config,
    output_path,
    sha256_json,
)
from generation.prompts import CONDITIONS, SCENARIOS
from learner.profiles import TARGET


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "experiments" / "config-model-selection.yaml"
ORDINAL_FIELDS = (
    "naturalness_rating_1to5",
    "coherence_rating_1to5",
    "scenario_fit_rating_1to5",
    "level_appropriateness_rating_1to5",
)
OUTPUT_FIELDS = (
    "selection_id",
    "scenario",
    "evaluation_cefr",
    "dialogue",
    "reviewer_id",
    *ORDINAL_FIELDS,
    "format_adherent",
    "reviewer_notes",
)
TARGET_FIELDS = (
    "target_selection_id",
    "selection_id",
    "scenario",
    "evaluation_cefr",
    "dialogue",
    "target_id",
    "target_kind",
    "target_label",
    "target_gloss",
    "reviewer_id",
    "realized",
    "correct",
    "natural",
    "reviewer_notes",
)


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fields: Iterable[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_selection_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    validate_selection_config(config)
    return config


def validate_selection_config(config: dict[str, Any]) -> None:
    if not isinstance(config, dict):
        raise ValueError("mode-selection config must be a mapping")
    if not isinstance(config.get("experiment_id"), str) or not config["experiment_id"]:
        raise ValueError("mode selection requires a stable experiment_id")
    if config.get("require_clean_git") is not True:
        raise ValueError("mode selection requires require_clean_git: true")
    if isinstance(config.get("seed"), bool) or not isinstance(config.get("seed"), int):
        raise ValueError("mode selection seed must be an integer")
    if (
        isinstance(config.get("max_workers"), bool)
        or not isinstance(config.get("max_workers"), int)
        or config["max_workers"] <= 0
    ):
        raise ValueError("mode selection max_workers must be a positive integer")
    prompts = config.get("prompts") or []
    if len(prompts) != 10:
        raise ValueError("mode selection requires exactly 10 fixed prompts")
    condition_counts = Counter(str(item.get("condition")) for item in prompts)
    if condition_counts != Counter({condition: 2 for condition in CONDITIONS}):
        raise ValueError("mode selection requires exactly two prompts per condition")
    scenario_counts = Counter(str(item.get("scenario")) for item in prompts)
    if set(scenario_counts) != set(SCENARIOS) or set(scenario_counts.values()) != {2}:
        raise ValueError("the fixed prompts must cover every scenario exactly twice")
    seen = set()
    levels: dict[str, set[str]] = defaultdict(set)
    for item in prompts:
        coordinate = (
            item.get("profile"),
            item.get("scenario"),
            item.get("condition"),
            item.get("index"),
        )
        if coordinate in seen:
            raise ValueError(f"duplicate mode-selection prompt: {coordinate}")
        seen.add(coordinate)
        profile, scenario, condition, index = coordinate
        if profile not in TARGET or scenario not in SCENARIOS or condition not in CONDITIONS:
            raise ValueError(f"invalid mode-selection prompt: {coordinate}")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"mode-selection prompt has invalid index: {coordinate}")
        levels[str(condition)].add(TARGET[str(profile)])
    if any(value != {"A2", "B1"} for value in levels.values()):
        raise ValueError("each condition must include one A2 and one B1 prompt")

    modes = config.get("modes") or {}
    if set(modes) != {"thinking", "nonthinking"}:
        raise ValueError("modes must contain thinking and nonthinking")
    thinking = modes["thinking"]
    nonthinking = modes["nonthinking"]
    for name, settings in modes.items():
        if normalize_generation_config(settings) != settings:
            raise ValueError(f"{name} generation settings must use canonical fields")
    if thinking.get("thinking") != "enabled" or nonthinking.get("thinking") != "disabled":
        raise ValueError("mode thinking flags are not frozen correctly")
    for name, settings in modes.items():
        if int(settings.get("max_tokens", 0)) != 8192:
            raise ValueError(f"{name} must use max_tokens=8192")
        if int(settings.get("max_attempts", 0)) != 5:
            raise ValueError(f"{name} must use max_attempts=5")
    if thinking.get("temperature") is not None or thinking.get("top_p") is not None:
        raise ValueError("thinking mode must omit temperature and top_p")
    if thinking.get("reasoning_effort") != "high":
        raise ValueError("thinking mode must use reasoning_effort=high")
    if (nonthinking.get("temperature"), nonthinking.get("top_p")) != (0.7, 1.0):
        raise ValueError("nonthinking decoding controls must remain frozen")
    if nonthinking.get("reasoning_effort") is not None:
        raise ValueError("nonthinking mode must use reasoning_effort=null")

    rule = config.get("selection_rule")
    if not isinstance(rule, dict):
        raise ValueError("mode selection requires a selection_rule mapping")
    for field in ("ordinal_noninferiority_margin", "correct_natural_rate_margin"):
        value = rule.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"selection_rule.{field} must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError(f"selection_rule.{field} must be finite")
    if rule.get("tie_breaker") not in {"thinking", "nonthinking"}:
        raise ValueError("selection_rule.tie_breaker must name a configured mode")


def expected_coordinates(
    config: dict[str, Any],
) -> set[tuple[str, str, str, str, int]]:
    return {
        (
            mode,
            item["profile"],
            item["scenario"],
            item["condition"],
            int(item["index"]),
        )
        for mode in config["modes"]
        for item in config["prompts"]
    }


def _require_clean_git(config: dict[str, Any]) -> None:
    if not config.get("require_clean_git"):
        return
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=ROOT,
        text=True,
    )
    if status.strip():
        raise RuntimeError(
            "mode selection must start from a clean committed worktree; "
            "commit or remove pending changes first"
        )


def run_mode_selection(
    config_path: Path = DEFAULT_CONFIG,
    *,
    resume: bool = True,
) -> dict[str, Any]:
    """Generate the randomized 10-prompt by 2-mode development comparison."""

    from experiments.run import (
        build_run_provenance,
        expected_prompt_hash,
        file_sha256,
        reusable_run,
        run_fingerprint,
        source_sha256s,
    )

    config_path = config_path.resolve()
    config = load_selection_config(config_path)
    _require_clean_git(config)
    load_generator_env()
    missing = [
        name
        for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "GENERATOR_MODEL")
        if not os.environ.get(name)
    ]
    if missing:
        raise RuntimeError("missing generator environment variables: " + ", ".join(missing))
    revision = git_revision()
    if not revision:
        raise RuntimeError("mode selection requires a Git revision")
    model_name = os.environ["GENERATOR_MODEL"]
    endpoint = os.environ["OPENAI_BASE_URL"]
    config_hash = file_sha256(config_path)
    sources = source_sha256s()
    sources["experiments/model_selection.py"] = file_sha256(Path(__file__))
    runs_dir = _project_path(config["runs_dir"])
    results_dir = _project_path(config["results_dir"])

    tasks = [
        {"mode": mode, "generation": settings, **prompt}
        for mode, settings in config["modes"].items()
        for prompt in config["prompts"]
    ]
    random.Random(int(config["seed"])).shuffle(tasks)

    prepared = []
    skipped = 0
    for task in tasks:
        mode = task["mode"]
        path = output_path(
            runs_dir / mode,
            task["profile"],
            task["scenario"],
            task["condition"],
            int(task["index"]),
        )
        prompt_hash = expected_prompt_hash(
            task["profile"], task["scenario"], task["condition"]
        )
        provenance = build_run_provenance(
            experiment_id=config["experiment_id"],
            profile=task["profile"],
            scenario=task["scenario"],
            condition=task["condition"],
            index=int(task["index"]),
            model_name=model_name,
            endpoint=endpoint,
            generation_config=task["generation"],
            config_sha256=config_hash,
            prompt_sha256=prompt_hash,
            git_revision_value=revision,
            source_sha256=sources,
        )
        if resume and reusable_run(
            path,
            experiment_id=config["experiment_id"],
            profile=task["profile"],
            scenario=task["scenario"],
            condition=task["condition"],
            index=int(task["index"]),
            run_fingerprint_value=run_fingerprint(provenance),
        ):
            skipped += 1
            continue
        prepared.append((task, provenance))

    errors = []
    completed = skipped
    root_error_type: str | None = None
    root_error_status: int | None = None

    def execute(item: tuple[dict[str, Any], dict[str, Any]]) -> Path:
        task, provenance = item
        return generate_one(
            profile=task["profile"],
            scenario=task["scenario"],
            condition=task["condition"],
            index=int(task["index"]),
            out_dir=runs_dir / task["mode"],
            evaluate=True,
            experiment_id=config["experiment_id"],
            generation_config=task["generation"],
            run_provenance=provenance,
        )

    workers = int(config.get("max_workers", 2))
    if prepared:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            prepared_items = iter(prepared)
            futures = {}

            def submit_next() -> bool:
                try:
                    item = next(prepared_items)
                except StopIteration:
                    return False
                futures[executor.submit(execute, item)] = item[0]
                return True

            for _ in range(min(workers, len(prepared))):
                submit_next()

            fatal = False
            while futures and not fatal:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                open_slots = 0
                for future in done:
                    task = futures.pop(future)
                    open_slots += 1
                    try:
                        path = future.result()
                        completed += 1
                        print(
                            f"[{completed}/{len(tasks)}] {task['mode']} complete: "
                            f"{path.name}",
                            flush=True,
                        )
                    except NonRetryableGeneratorError as error:
                        if root_error_type is None:
                            root_error_type = error.root_error_type
                            root_error_status = error.status
                        errors.append(
                            {
                                "mode": task["mode"],
                                "profile": task["profile"],
                                "scenario": task["scenario"],
                                "condition": task["condition"],
                                "index": task["index"],
                                "error_type": type(error).__name__,
                                "root_error_type": error.root_error_type,
                                "status": error.status,
                            }
                        )
                        fatal = True
                    except Exception as error:  # finish recoverable batch failures
                        errors.append(
                            {
                                "mode": task["mode"],
                                "profile": task["profile"],
                                "scenario": task["scenario"],
                                "condition": task["condition"],
                                "index": task["index"],
                                "error_type": type(error).__name__,
                                "error": str(error),
                            }
                        )
                if fatal:
                    for future in futures:
                        future.cancel()
                    break
                for _ in range(open_slots):
                    submit_next()

    if not errors and completed == len(tasks):
        try:
            validated_records = load_completed_records(config, config_path=config_path)
            if len(validated_records) != len(tasks):
                raise RuntimeError(
                    "mode selection records failed strict post-run validation"
                )
        except Exception as error:
            errors.append(
                {
                    "stage": "post_run_validation",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )

    summary = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "development_only": True,
        "paper_evidence": False,
        "written_at": datetime.now(timezone.utc).isoformat(),
        "git_revision": revision,
        "config_sha256": config_hash,
        "source_sha256": dict(sorted(sources.items())),
        "model_name": model_name,
        "endpoint": endpoint,
        "seed": int(config["seed"]),
        "modes": config["modes"],
        "prompt_coordinates": [
            {
                "profile": item["profile"],
                "scenario": item["scenario"],
                "condition": item["condition"],
                "index": int(item["index"]),
            }
            for item in config["prompts"]
        ],
        "max_workers": workers,
        "total_calls": len(tasks),
        "reused_calls": skipped,
        "completed_calls": completed,
        "error_count": len(errors),
        "root_error_type": root_error_type,
        "root_error_status": root_error_status,
        "errors": errors,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if errors or completed != len(tasks):
        raise RuntimeError(
            f"mode selection incomplete: completed={completed}/{len(tasks)} "
            f"errors={len(errors)}"
        )
    return summary


def load_completed_records(
    config: dict[str, Any],
    *,
    config_path: Path = DEFAULT_CONFIG,
) -> list[dict[str, Any]]:
    from experiments.run import file_sha256, reusable_run

    runs_dir = _project_path(config["runs_dir"])
    expected_config_hash = file_sha256(config_path.resolve())
    records = []
    observed = set()
    for mode in config["modes"]:
        mode_dir = runs_dir / mode
        for path in sorted(mode_dir.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            index = payload.get("index")
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError(f"invalid mode-selection prompt index: {path}")
            coordinate = (
                mode,
                payload.get("profile"),
                payload.get("scenario"),
                payload.get("condition"),
                index,
            )
            if coordinate in observed:
                raise ValueError(f"duplicate completed mode-selection record: {coordinate}")
            observed.add(coordinate)
            provenance = payload.get("run_provenance") or {}
            fingerprint = payload.get("run_fingerprint")
            if provenance.get("config_sha256") != expected_config_hash:
                raise ValueError(f"mode-selection config provenance mismatch: {path}")
            if provenance.get("generation") != config["modes"][mode]:
                raise ValueError(f"mode generation provenance mismatch: {path}")
            if not reusable_run(
                path,
                experiment_id=config["experiment_id"],
                profile=str(payload.get("profile") or ""),
                scenario=str(payload.get("scenario") or ""),
                condition=str(payload.get("condition") or ""),
                index=index,
                run_fingerprint_value=fingerprint,
            ):
                raise ValueError(f"incomplete or invalid mode-selection record: {path}")
            records.append({"mode": mode, "path": path, "payload": payload})
    expected = expected_coordinates(config)
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ValueError(
            f"mode-selection grid incomplete: missing={len(missing)} extra={len(extra)} "
            f"first_missing={missing[:2]}"
        )
    return records


def _content_hash(row: dict[str, Any], fields: Iterable[str]) -> str:
    return sha256_json({field: row.get(field, "") for field in fields})


def export_blinded_review(
    config_path: Path = DEFAULT_CONFIG,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    config = load_selection_config(config_path)
    records = load_completed_records(config, config_path=config_path)
    destination = output_dir or _project_path(config["results_dir"]) / "review"
    rng = random.Random(int(config["seed"]))
    rng.shuffle(records)

    outputs: list[dict[str, Any]] = []
    targets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    target_items: list[dict[str, Any]] = []
    for number, record in enumerate(records, start=1):
        payload = record["payload"]
        selection_id = f"D{number:03d}"
        output_row = {
            "selection_id": selection_id,
            "scenario": payload["scenario"],
            "evaluation_cefr": payload["target_cefr"],
            "dialogue": payload["dialogue"],
            "reviewer_id": "",
            **{field: "" for field in ORDINAL_FIELDS},
            "format_adherent": "",
            "reviewer_notes": "",
        }
        outputs.append(output_row)
        key_row = {
            "selection_id": selection_id,
            "mode": record["mode"],
            "profile": payload["profile"],
            "scenario": payload["scenario"],
            "condition": payload["condition"],
            "index": payload["index"],
            "run_file": record["path"].relative_to(_project_path(config["runs_dir"])).as_posix(),
            "run_fingerprint": payload["run_fingerprint"],
            "output_content_sha256": _content_hash(
                output_row, ("scenario", "evaluation_cefr", "dialogue")
            ),
        }
        keys.append(key_row)
        visible = payload.get("visible_lesson") or {}
        for target in visible.get("targets", []):
            target_items.append(
                {
                    "selection_id": selection_id,
                    "scenario": payload["scenario"],
                    "evaluation_cefr": payload["target_cefr"],
                    "dialogue": payload["dialogue"],
                    "target": target,
                    "mode": record["mode"],
                }
            )

    rng.shuffle(target_items)
    target_keys = []
    for number, item in enumerate(target_items, start=1):
        target = item["target"]
        target_id = f"DT{number:04d}"
        target_row = {
            "target_selection_id": target_id,
            "selection_id": item["selection_id"],
            "scenario": item["scenario"],
            "evaluation_cefr": item["evaluation_cefr"],
            "dialogue": item["dialogue"],
            "target_id": target["id"],
            "target_kind": target.get("kind", ""),
            "target_label": target.get("label", target["id"]),
            "target_gloss": target.get("gloss", ""),
            "reviewer_id": "",
            "realized": "",
            "correct": "",
            "natural": "",
            "reviewer_notes": "",
        }
        targets.append(target_row)
        target_keys.append(
            {
                "target_selection_id": target_id,
                "selection_id": item["selection_id"],
                "mode": item["mode"],
                "target_content_sha256": _content_hash(
                    target_row,
                    (
                        "selection_id",
                        "scenario",
                        "evaluation_cefr",
                        "dialogue",
                        "target_id",
                        "target_kind",
                        "target_label",
                        "target_gloss",
                    ),
                ),
            }
        )

    _write_csv(destination / "dev_outputs.csv", OUTPUT_FIELDS, outputs)
    _write_csv(destination / "dev_targets.csv", TARGET_FIELDS, targets)
    _write_csv(destination / "private_output_key.csv", keys[0].keys(), keys)
    _write_csv(destination / "private_target_key.csv", target_keys[0].keys(), target_keys)
    instructions = (
        "# Development mode-selection review\n\n"
        "Complete every rating without opening the private key files. Use one stable "
        "reviewer_id. Ordinal ratings and format_adherent use integers 1-5 and 0/1; "
        "target realized/correct/natural use 0/1. Lock both reviewer CSVs before "
        "unblinding. These development outputs are excluded from paper evidence.\n"
    )
    (destination / "README.md").write_text(instructions, encoding="utf-8")
    return {
        "output_count": len(outputs),
        "target_count": len(targets),
        "review_dir": destination,
    }


def _parse_int(row: dict[str, str], field: str, allowed: set[int]) -> int:
    raw = row.get(field, "").strip()
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{row}: {field} must be an integer") from error
    if value not in allowed:
        raise ValueError(f"{field} must be one of {sorted(allowed)}, got {value}")
    return value


def select_mode(
    quality_difference: float,
    target_difference: float,
    rule: dict[str, Any],
) -> str:
    """Apply the frozen two-margin rule, using the tie-breaker at a boundary."""

    quality_slack = quality_difference - float(
        rule["ordinal_noninferiority_margin"]
    )
    target_slack = target_difference - float(rule["correct_natural_rate_margin"])
    if quality_slack < 0 or target_slack < 0:
        return "nonthinking"
    if quality_slack == 0 or target_slack == 0:
        return str(rule["tie_breaker"])
    return "thinking"


def analyze_review(
    config_path: Path = DEFAULT_CONFIG,
    *,
    review_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    config = load_selection_config(config_path)
    review = review_dir or _project_path(config["results_dir"]) / "review"
    destination = output_dir or _project_path(config["results_dir"])
    outputs = _read_csv(review / "dev_outputs.csv")
    targets = _read_csv(review / "dev_targets.csv")
    output_key_rows = _read_csv(review / "private_output_key.csv")
    target_key_rows = _read_csv(review / "private_target_key.csv")
    output_keys = {row["selection_id"]: row for row in output_key_rows}
    target_keys = {
        row["target_selection_id"]: row
        for row in target_key_rows
    }
    if len(output_key_rows) != len(output_keys):
        raise ValueError("private output key contains duplicate selection ids")
    if len(target_key_rows) != len(target_keys):
        raise ValueError("private target key contains duplicate target ids")
    output_ids = [row["selection_id"] for row in outputs]
    if len(outputs) != 20 or len(set(output_ids)) != 20 or set(output_ids) != set(output_keys):
        raise ValueError("development output review must contain exactly the 20 exported rows")
    target_ids = [row["target_selection_id"] for row in targets]
    if len(target_ids) != len(target_keys) or len(set(target_ids)) != len(target_ids) or set(target_ids) != set(target_keys):
        raise ValueError("development target review does not match its private key")

    reviewer_ids = set()
    output_scores: dict[str, list[float]] = defaultdict(list)
    format_rates: dict[str, list[int]] = defaultdict(list)
    for row in outputs:
        key = output_keys[row["selection_id"]]
        if _content_hash(row, ("scenario", "evaluation_cefr", "dialogue")) != key["output_content_sha256"]:
            raise ValueError(f"blinded content was modified for {row['selection_id']}")
        reviewer = row.get("reviewer_id", "").strip()
        if not reviewer:
            raise ValueError("reviewer_id is required on every development output row")
        reviewer_ids.add(reviewer)
        values = [_parse_int(row, field, {1, 2, 3, 4, 5}) for field in ORDINAL_FIELDS]
        output_scores[key["mode"]].extend(values)
        format_rates[key["mode"]].append(_parse_int(row, "format_adherent", {0, 1}))
    if len(reviewer_ids) != 1:
        raise ValueError("development review must use exactly one reviewer_id")

    target_scores: dict[str, list[int]] = defaultdict(list)
    target_reviewers = set()
    for row in targets:
        key = target_keys[row["target_selection_id"]]
        content_fields = (
            "selection_id",
            "scenario",
            "evaluation_cefr",
            "dialogue",
            "target_id",
            "target_kind",
            "target_label",
            "target_gloss",
        )
        if _content_hash(row, content_fields) != key["target_content_sha256"]:
            raise ValueError(f"blinded target content was modified for {row['target_selection_id']}")
        reviewer = row.get("reviewer_id", "").strip()
        if not reviewer:
            raise ValueError("reviewer_id is required on every development target row")
        target_reviewers.add(reviewer)
        realized = _parse_int(row, "realized", {0, 1})
        correct = _parse_int(row, "correct", {0, 1})
        natural = _parse_int(row, "natural", {0, 1})
        if (correct or natural) and not realized:
            raise ValueError("correct/natural cannot be 1 when realized is 0")
        target_scores[key["mode"]].append(int(realized and correct and natural))
    if target_reviewers != reviewer_ids:
        raise ValueError("the same development reviewer must complete both sheets")

    mode_rows = []
    mode_metrics: dict[str, dict[str, float]] = {}
    for mode in ("thinking", "nonthinking"):
        if not output_scores[mode] or not target_scores[mode]:
            raise ValueError(f"missing review scores for mode {mode}")
        metrics = {
            "mean_guardrail_score": mean(output_scores[mode]),
            "format_adherence_rate": mean(format_rates[mode]),
            "correct_natural_target_rate": mean(target_scores[mode]),
        }
        mode_metrics[mode] = metrics
        mode_rows.append({"mode": mode, **{k: round(v, 6) for k, v in metrics.items()}})

    quality_difference = (
        mode_metrics["thinking"]["mean_guardrail_score"]
        - mode_metrics["nonthinking"]["mean_guardrail_score"]
    )
    target_difference = (
        mode_metrics["thinking"]["correct_natural_target_rate"]
        - mode_metrics["nonthinking"]["correct_natural_target_rate"]
    )
    rule = config["selection_rule"]
    selected_mode = select_mode(quality_difference, target_difference, rule)
    summary = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "seed": int(config["seed"]),
        "reviewer_id": next(iter(reviewer_ids)),
        "development_only": True,
        "paper_evidence": False,
        "mode_metrics": mode_metrics,
        "thinking_minus_nonthinking": {
            "mean_guardrail_score": quality_difference,
            "correct_natural_target_rate": target_difference,
        },
        "selection_rule": rule,
        "selected_mode": selected_mode,
    }
    destination.mkdir(parents=True, exist_ok=True)
    _write_csv(destination / "mode_summary.csv", mode_rows[0].keys(), mode_rows)
    (destination / "selection_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "export", "analyze"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--review-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        result = run_mode_selection(Path(args.config), resume=not args.no_resume)
    elif args.command == "export":
        result = export_blinded_review(
            Path(args.config),
            output_dir=Path(args.output_dir) if args.output_dir else None,
        )
    else:
        result = analyze_review(
            Path(args.config),
            review_dir=Path(args.review_dir) if args.review_dir else None,
            output_dir=Path(args.output_dir) if args.output_dir else None,
        )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
