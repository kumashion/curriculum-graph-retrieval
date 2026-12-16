"""Audit v3 runtime, prompt-cache accounting, and output uniqueness."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from experiments.export_v3_frontier_comparison import file_sha256
from experiments.run_v3 import load_v3_config, validate_v3_run_bundle


ROOT = Path(__file__).resolve().parents[1]


def _dialogue_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalized_dialogue(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'")
    return "\n".join(" ".join(line.split()) for line in text.splitlines()).strip()


def _duplicate_summary(values: Iterable[str]) -> dict[str, int]:
    counts = Counter(values)
    return {
        "duplicate_excess_count": sum(count - 1 for count in counts.values() if count > 1),
        "duplicate_group_count": sum(count > 1 for count in counts.values()),
        "max_multiplicity": max(counts.values(), default=0),
    }


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _pearson(first: list[float], second: list[float]) -> float | None:
    if len(first) != len(second) or len(first) < 2:
        return None
    left = statistics.mean(first)
    right = statistics.mean(second)
    numerator = sum((x - left) * (y - right) for x, y in zip(first, second))
    denominator = math.sqrt(
        sum((x - left) ** 2 for x in first)
        * sum((y - right) ** 2 for y in second)
    )
    return numerator / denominator if denominator else None


def summarize_runtime_records(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("runtime audit requires at least one run record")
    ordered = sorted(
        records,
        key=lambda row: (
            str(row.get("generated_at", "")),
            str(row.get("profile", "")),
            str(row.get("scenario", "")),
            str(row.get("condition", "")),
            int(row.get("index", 0)),
        ),
    )
    response_ids: list[str] = []
    exact_hashes: list[str] = []
    normalized_hashes: list[str] = []
    prompt_groups: dict[str, list[str]] = defaultdict(list)
    cache_accounting_failures: list[str] = []
    retry_counts: Counter[str] = Counter()
    elapsed: list[float] = []
    reasoning_tokens: list[float] = []
    cached_tokens: list[float] = []

    for row in ordered:
        generation = row["generation"]
        usage = generation["usage"]
        details = usage["prompt_tokens_details"]
        response_id = str(generation["response_id"])
        dialogue = str(row["dialogue"])
        exact_hash = _dialogue_hash(dialogue)
        normalized_hash = _dialogue_hash(_normalized_dialogue(dialogue))
        response_ids.append(response_id)
        exact_hashes.append(exact_hash)
        normalized_hashes.append(normalized_hash)
        prompt_groups[str(row["prompt_sha256"])].append(exact_hash)
        cached = int(details["cached_tokens"])
        hit = int(usage["prompt_cache_hit_tokens"])
        miss = int(usage["prompt_cache_miss_tokens"])
        prompt = int(usage["prompt_tokens"])
        if cached != hit or hit + miss != prompt:
            cache_accounting_failures.append(response_id)
        elapsed.append(float(generation["total_call_elapsed_seconds"]))
        reasoning_tokens.append(
            float(usage["completion_tokens_details"]["reasoning_tokens"])
        )
        cached_tokens.append(float(cached))
        retry_counts.update(generation["retry_counts"])

    segments: list[dict[str, Any]] = []
    for segment_index in range(4):
        start = len(ordered) * segment_index // 4
        end = len(ordered) * (segment_index + 1) // 4
        rows = ordered[start:end]
        segment_elapsed = [
            float(row["generation"]["total_call_elapsed_seconds"]) for row in rows
        ]
        segment_reasoning = [
            float(
                row["generation"]["usage"]["completion_tokens_details"][
                    "reasoning_tokens"
                ]
            )
            for row in rows
        ]
        segment_completion = [
            float(row["generation"]["usage"]["completion_tokens"]) for row in rows
        ]
        segment_cache = [
            float(row["generation"]["usage"]["prompt_tokens_details"]["cached_tokens"])
            for row in rows
        ]
        segments.append(
            {
                "segment": segment_index + 1,
                "chronological_positions": [start + 1, end],
                "n": len(rows),
                "mean_elapsed_seconds": _mean(segment_elapsed),
                "median_elapsed_seconds": statistics.median(segment_elapsed),
                "mean_reasoning_tokens": _mean(segment_reasoning),
                "mean_completion_tokens": _mean(segment_completion),
                "mean_cached_prompt_tokens": _mean(segment_cache),
                "min_cached_prompt_tokens": min(segment_cache),
                "max_cached_prompt_tokens": max(segment_cache),
            }
        )

    within_prompt_duplicate_excess = sum(
        _duplicate_summary(hashes)["duplicate_excess_count"]
        for hashes in prompt_groups.values()
    )
    result = {
        "record_count": len(ordered),
        "response_id_duplicates": _duplicate_summary(response_ids),
        "exact_dialogue_duplicates": _duplicate_summary(exact_hashes),
        "normalized_dialogue_duplicates": _duplicate_summary(normalized_hashes),
        "prompt_hash_group_count": len(prompt_groups),
        "max_records_per_prompt_hash": max(map(len, prompt_groups.values())),
        "within_prompt_exact_duplicate_excess_count": within_prompt_duplicate_excess,
        "cache_accounting_failure_count": len(cache_accounting_failures),
        "cache_accounting_failure_response_ids": cache_accounting_failures,
        "cached_prompt_tokens": {
            "mean": _mean(cached_tokens),
            "min": min(cached_tokens),
            "max": max(cached_tokens),
        },
        "retry_counts": dict(sorted(retry_counts.items())),
        "finish_reasons": dict(
            sorted(Counter(row["generation"]["finish_reason"] for row in ordered).items())
        ),
        "response_models": sorted(
            {str(row["generation"]["response_model"]) for row in ordered}
        ),
        "system_fingerprints": sorted(
            {str(row["generation"]["system_fingerprint"]) for row in ordered}
        ),
        "elapsed_reasoning_token_pearson_r": _pearson(elapsed, reasoning_tokens),
        "chronological_quartiles": segments,
    }
    result["status"] = (
        "passed"
        if result["response_id_duplicates"]["duplicate_excess_count"] == 0
        and result["exact_dialogue_duplicates"]["duplicate_excess_count"] == 0
        and result["normalized_dialogue_duplicates"]["duplicate_excess_count"] == 0
        and within_prompt_duplicate_excess == 0
        and not cache_accounting_failures
        and result["finish_reasons"] == {"stop": len(ordered)}
        else "failed"
    )
    return result


def audit_v3_runtime(config_path: Path, output_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_v3_config(config_path)
    validated = validate_v3_run_bundle(config, config_path)
    runs_dir = (ROOT / str(config["runs_dir"])).resolve()
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(runs_dir.glob("*.json"))
    ]
    audit = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "analysis_role": "runtime_cache_and_duplicate_diagnostic",
        **summarize_runtime_records(records),
        "config_sha256": file_sha256(config_path),
        "run_record_manifest_sha256": validated["run_record_manifest_sha256"],
        "raw_csv_sha256": validated["raw_csv_sha256"],
        "run_metadata_sha256": validated["run_metadata_sha256"],
        "audit_source_sha256": file_sha256(Path(__file__).resolve()),
    }
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "experiments" / "config-v3.yaml"))
    parser.add_argument(
        "--output",
        default=str(ROOT / "results" / "v3-full" / "runtime_cache_duplicate_audit.json"),
    )
    args = parser.parse_args()
    audit = audit_v3_runtime(Path(args.config), Path(args.output))
    print(json.dumps(audit, indent=2))
    if audit["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
