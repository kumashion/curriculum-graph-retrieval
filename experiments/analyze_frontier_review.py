"""Validate and summarize the complete two-reviewer frontier review.

Any first-pass disagreement or safety flag enters adjudication.  A frontier
inventory is generation-ready only after both reviewers complete all 20 rows,
every queue item is adjudicated, every final ordinal rating is at least 3, and
no final missing-prerequisite flag remains.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

import networkx as nx

from experiments.export_frontier_review import (
    METADATA_FIELDS,
    REVIEW_FIELDS,
    REVIEWERS,
    ROOT,
    build_frontier_rows,
    file_sha256,
    verify_review_packet_manifest,
)
from retrieval.frontier import GRAPH_PATH, load_graph


MIN_ACCEPTABLE_RATING = 3
EXPECTED_FRONTIER_COUNT = 20
RATING_FIELDS = (
    "appropriateness_rating_1to5",
    "scenario_fit_rating_1to5",
)
BINARY_FIELD = "missing_prerequisite"

ADJUDICATION_FIELDS = (
    "frontier_review_id",
    "profile",
    "target_cefr",
    "scenario",
    "queue_reasons",
    "r1_appropriateness_rating_1to5",
    "r2_appropriateness_rating_1to5",
    "r1_scenario_fit_rating_1to5",
    "r2_scenario_fit_rating_1to5",
    "r1_missing_prerequisite",
    "r2_missing_prerequisite",
    "r1_notes",
    "r2_notes",
    "adjudicated_appropriateness_rating_1to5",
    "adjudicated_scenario_fit_rating_1to5",
    "adjudicated_missing_prerequisite",
    "adjudicator_id",
    "adjudication_notes",
)

SUMMARY_FIELDS = (
    "frontier_review_id",
    "profile",
    "target_cefr",
    "scenario",
    "first_pass_complete",
    "needs_adjudication",
    "queue_reasons",
    "adjudication_complete",
    "final_appropriateness_rating_1to5",
    "final_scenario_fit_rating_1to5",
    "final_missing_prerequisite",
    "quality_gate_passed",
    "status",
)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header: {path}")
        return list(reader.fieldnames), [dict(row) for row in reader]


def _parse_integer(
    value: str | None,
    *,
    field: str,
    allowed: set[int],
    allow_blank: bool,
) -> int | None:
    text = "" if value is None else value.strip()
    if not text:
        if allow_blank:
            return None
        raise ValueError(f"{field} is required")
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(f"{field} must be an integer, got {value!r}") from exc
    if str(parsed) != text or parsed not in allowed:
        choices = ", ".join(str(item) for item in sorted(allowed))
        raise ValueError(f"{field} must be one of {{{choices}}}, got {value!r}")
    return parsed


def _parse_review_scores(row: dict[str, str]) -> dict[str, int | None]:
    return {
        "appropriateness": _parse_integer(
            row.get("appropriateness_rating_1to5"),
            field="appropriateness_rating_1to5",
            allowed=set(range(1, 6)),
            allow_blank=True,
        ),
        "scenario_fit": _parse_integer(
            row.get("scenario_fit_rating_1to5"),
            field="scenario_fit_rating_1to5",
            allowed=set(range(1, 6)),
            allow_blank=True,
        ),
        "missing_prerequisite": _parse_integer(
            row.get("missing_prerequisite"),
            field="missing_prerequisite",
            allowed={0, 1},
            allow_blank=True,
        ),
    }


def load_reviewer_packet(
    path: Path,
    reviewer_id: str,
    *,
    graph: nx.DiGraph | None = None,
) -> dict[str, dict[str, Any]]:
    """Load one packet and verify it against the current deterministic graph."""

    if reviewer_id not in REVIEWERS:
        raise ValueError(f"unknown reviewer id {reviewer_id!r}")
    fieldnames, rows = _read_csv(path)
    if fieldnames != list(REVIEW_FIELDS):
        raise ValueError(
            f"unexpected frontier review columns in {path}; "
            f"expected {list(REVIEW_FIELDS)!r}"
        )
    if len(rows) != EXPECTED_FRONTIER_COUNT:
        raise ValueError(
            f"{path} must contain exactly {EXPECTED_FRONTIER_COUNT} rows, "
            f"found {len(rows)}"
        )

    expected_rows = build_frontier_rows(graph)
    expected = {row["frontier_review_id"]: row for row in expected_rows}
    observed: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = row.get("frontier_review_id", "")
        if item_id in observed:
            raise ValueError(f"duplicate frontier_review_id in {path}: {item_id}")
        if item_id not in expected:
            raise ValueError(f"unexpected frontier_review_id in {path}: {item_id}")
        if row.get("reviewer_id") != reviewer_id:
            raise ValueError(
                f"{path}: {item_id} reviewer_id must be {reviewer_id!r}"
            )
        for field in METADATA_FIELDS:
            if row.get(field) != expected[item_id][field]:
                raise ValueError(
                    f"{path}: {item_id} metadata differs from the deterministic "
                    f"frontier for field {field}"
                )
        observed[item_id] = {
            "row": row,
            "scores": _parse_review_scores(row),
        }

    missing = sorted(set(expected) - set(observed))
    if missing:
        raise ValueError(f"{path} is missing frontier rows: {missing}")
    return observed


def _weighted_kappa(
    left: list[int], right: list[int], categories: tuple[int, ...]
) -> float | None:
    if len(left) != len(right):
        raise ValueError("agreement inputs have different lengths")
    if not left:
        return None
    index = {category: position for position, category in enumerate(categories)}
    maximum_distance = max(1, len(categories) - 1)
    left_counts = {category: left.count(category) for category in categories}
    right_counts = {category: right.count(category) for category in categories}
    observed_disagreement = sum(
        ((index[a] - index[b]) / maximum_distance) ** 2
        for a, b in zip(left, right, strict=True)
    ) / len(left)
    expected_disagreement = sum(
        (((index[a] - index[b]) / maximum_distance) ** 2)
        * left_counts[a]
        * right_counts[b]
        for a in categories
        for b in categories
    ) / (len(left) ** 2)
    if expected_disagreement == 0:
        return 1.0 if observed_disagreement == 0 else 0.0
    return 1.0 - (observed_disagreement / expected_disagreement)


def _agreement(
    r1: dict[str, dict[str, Any]],
    r2: dict[str, dict[str, Any]],
    score_name: str,
    categories: tuple[int, ...],
) -> dict[str, Any]:
    pairs = [
        (r1[item_id]["scores"][score_name], r2[item_id]["scores"][score_name])
        for item_id in sorted(r1)
        if r1[item_id]["scores"][score_name] is not None
        and r2[item_id]["scores"][score_name] is not None
    ]
    left = [int(pair[0]) for pair in pairs]
    right = [int(pair[1]) for pair in pairs]
    exact = (
        sum(a == b for a, b in zip(left, right, strict=True)) / len(pairs)
        if pairs
        else None
    )
    return {
        "n_double_rated": len(pairs),
        "exact_agreement": exact,
        "weighted_kappa": _weighted_kappa(left, right, categories),
    }


def _queue_reasons(
    first: dict[str, int | None], second: dict[str, int | None]
) -> list[str]:
    if any(value is None for value in (*first.values(), *second.values())):
        return ["incomplete_first_pass"]

    reasons: list[str] = []
    if first["appropriateness"] != second["appropriateness"]:
        reasons.append("appropriateness_disagreement")
    if first["scenario_fit"] != second["scenario_fit"]:
        reasons.append("scenario_fit_disagreement")
    if first["missing_prerequisite"] != second["missing_prerequisite"]:
        reasons.append("missing_prerequisite_disagreement")
    if min(int(first["appropriateness"]), int(second["appropriateness"])) < MIN_ACCEPTABLE_RATING:
        reasons.append("low_appropriateness")
    if min(int(first["scenario_fit"]), int(second["scenario_fit"])) < MIN_ACCEPTABLE_RATING:
        reasons.append("low_scenario_fit")
    if first["missing_prerequisite"] == 1 or second["missing_prerequisite"] == 1:
        reasons.append("missing_prerequisite_flag")
    return reasons


def _base_queue_row(
    item_id: str,
    r1: dict[str, dict[str, Any]],
    r2: dict[str, dict[str, Any]],
    reasons: list[str],
) -> dict[str, str]:
    metadata = r1[item_id]["row"]
    first = r1[item_id]["scores"]
    second = r2[item_id]["scores"]

    def display(value: int | None) -> str:
        return "" if value is None else str(value)

    return {
        "frontier_review_id": item_id,
        "profile": metadata["profile"],
        "target_cefr": metadata["target_cefr"],
        "scenario": metadata["scenario"],
        "queue_reasons": "|".join(reasons),
        "r1_appropriateness_rating_1to5": display(first["appropriateness"]),
        "r2_appropriateness_rating_1to5": display(second["appropriateness"]),
        "r1_scenario_fit_rating_1to5": display(first["scenario_fit"]),
        "r2_scenario_fit_rating_1to5": display(second["scenario_fit"]),
        "r1_missing_prerequisite": display(first["missing_prerequisite"]),
        "r2_missing_prerequisite": display(second["missing_prerequisite"]),
        "r1_notes": r1[item_id]["row"].get("reviewer_notes", ""),
        "r2_notes": r2[item_id]["row"].get("reviewer_notes", ""),
        "adjudicated_appropriateness_rating_1to5": "",
        "adjudicated_scenario_fit_rating_1to5": "",
        "adjudicated_missing_prerequisite": "",
        "adjudicator_id": "",
        "adjudication_notes": "",
    }


def _load_adjudication(
    path: Path | None,
    queue_by_id: dict[str, dict[str, str]],
) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    fieldnames, rows = _read_csv(path)
    if fieldnames != list(ADJUDICATION_FIELDS):
        raise ValueError(
            f"unexpected adjudication columns in {path}; "
            f"expected {list(ADJUDICATION_FIELDS)!r}"
        )
    adjudication: dict[str, dict[str, str]] = {}
    for row in rows:
        item_id = row.get("frontier_review_id", "")
        if item_id in adjudication:
            raise ValueError(f"duplicate adjudication row: {item_id}")
        if item_id not in queue_by_id:
            raise ValueError(f"adjudication contains an item not in the queue: {item_id}")
        for field in ADJUDICATION_FIELDS[:13]:
            if row.get(field) != queue_by_id[item_id][field]:
                raise ValueError(
                    f"adjudication metadata was changed for {item_id}/{field}"
                )
        adjudication[item_id] = row
    return adjudication


def _adjudicated_scores(
    row: dict[str, str] | None,
    *,
    first_pass_complete: bool,
) -> tuple[dict[str, int] | None, bool]:
    if row is None or not first_pass_complete:
        return None, False
    raw_values = (
        row.get("adjudicated_appropriateness_rating_1to5", "").strip(),
        row.get("adjudicated_scenario_fit_rating_1to5", "").strip(),
        row.get("adjudicated_missing_prerequisite", "").strip(),
        row.get("adjudicator_id", "").strip(),
        row.get("adjudication_notes", "").strip(),
    )
    if not any(raw_values):
        return None, False
    if not all(raw_values):
        return None, False
    scores = {
        "appropriateness": int(
            _parse_integer(
                raw_values[0],
                field="adjudicated_appropriateness_rating_1to5",
                allowed=set(range(1, 6)),
                allow_blank=False,
            )
        ),
        "scenario_fit": int(
            _parse_integer(
                raw_values[1],
                field="adjudicated_scenario_fit_rating_1to5",
                allowed=set(range(1, 6)),
                allow_blank=False,
            )
        ),
        "missing_prerequisite": int(
            _parse_integer(
                raw_values[2],
                field="adjudicated_missing_prerequisite",
                allowed={0, 1},
                allow_blank=False,
            )
        ),
    }
    return scores, True


def _quality_passed(scores: dict[str, int] | None) -> bool:
    return bool(
        scores
        and scores["appropriateness"] >= MIN_ACCEPTABLE_RATING
        and scores["scenario_fit"] >= MIN_ACCEPTABLE_RATING
        and scores["missing_prerequisite"] == 0
    )


def analyze_reviews(
    r1_path: Path,
    r2_path: Path,
    *,
    adjudication_path: Path | None = None,
    manifest_path: Path | None = None,
    graph: nx.DiGraph | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]], list[dict[str, Any]]]:
    """Return the summary, current adjudication queue, and per-frontier table."""

    r1_path = r1_path.resolve()
    r2_path = r2_path.resolve()
    resolved_manifest = (
        manifest_path.resolve()
        if manifest_path is not None
        else r1_path.parent / "frontier_review_manifest.json"
    )
    manifest_verification = verify_review_packet_manifest(
        resolved_manifest,
        {"R1": r1_path, "R2": r2_path},
    )
    graph = load_graph() if graph is None else graph
    r1 = load_reviewer_packet(r1_path, "R1", graph=graph)
    r2 = load_reviewer_packet(r2_path, "R2", graph=graph)
    if set(r1) != set(r2):
        raise ValueError("R1 and R2 packets contain different frontier ids")

    queue_rows: list[dict[str, str]] = []
    reasons_by_id: dict[str, list[str]] = {}
    for item_id in sorted(r1):
        reasons = _queue_reasons(r1[item_id]["scores"], r2[item_id]["scores"])
        if reasons:
            reasons_by_id[item_id] = reasons
            queue_rows.append(_base_queue_row(item_id, r1, r2, reasons))
    queue_by_id = {row["frontier_review_id"]: row for row in queue_rows}

    adjudication = _load_adjudication(adjudication_path, queue_by_id)
    for item_id, source in adjudication.items():
        for field in ADJUDICATION_FIELDS[13:]:
            queue_by_id[item_id][field] = source.get(field, "")

    summary_rows: list[dict[str, Any]] = []
    unresolved_ids: list[str] = []
    unacceptable_ids: list[str] = []
    first_pass_complete_count = 0
    adjudicated_count = 0
    for item_id in sorted(r1):
        metadata = r1[item_id]["row"]
        first = r1[item_id]["scores"]
        second = r2[item_id]["scores"]
        first_pass_complete = not any(
            value is None for value in (*first.values(), *second.values())
        )
        if first_pass_complete:
            first_pass_complete_count += 1
        reasons = reasons_by_id.get(item_id, [])
        needs_adjudication = bool(reasons)
        adjudication_complete = False
        final_scores: dict[str, int] | None = None

        if needs_adjudication:
            final_scores, adjudication_complete = _adjudicated_scores(
                adjudication.get(item_id),
                first_pass_complete=first_pass_complete,
            )
            if adjudication_complete:
                adjudicated_count += 1
            else:
                unresolved_ids.append(item_id)
        elif first_pass_complete:
            final_scores = {
                "appropriateness": int(first["appropriateness"]),
                "scenario_fit": int(first["scenario_fit"]),
                "missing_prerequisite": int(first["missing_prerequisite"]),
            }

        quality_gate_passed = _quality_passed(final_scores)
        if final_scores is not None and not quality_gate_passed:
            unacceptable_ids.append(item_id)

        if not first_pass_complete:
            status = "pending_first_pass"
        elif needs_adjudication and not adjudication_complete:
            status = "pending_adjudication"
        elif not quality_gate_passed:
            status = "revision_required"
        else:
            status = "accepted"

        summary_rows.append(
            {
                "frontier_review_id": item_id,
                "profile": metadata["profile"],
                "target_cefr": metadata["target_cefr"],
                "scenario": metadata["scenario"],
                "first_pass_complete": first_pass_complete,
                "needs_adjudication": needs_adjudication,
                "queue_reasons": "|".join(reasons),
                "adjudication_complete": adjudication_complete,
                "final_appropriateness_rating_1to5": (
                    "" if final_scores is None else final_scores["appropriateness"]
                ),
                "final_scenario_fit_rating_1to5": (
                    "" if final_scores is None else final_scores["scenario_fit"]
                ),
                "final_missing_prerequisite": (
                    ""
                    if final_scores is None
                    else final_scores["missing_prerequisite"]
                ),
                "quality_gate_passed": quality_gate_passed,
                "status": status,
            }
        )

    reviews_complete = first_pass_complete_count == EXPECTED_FRONTIER_COUNT
    generation_ready = (
        reviews_complete
        and not unresolved_ids
        and not unacceptable_ids
        and all(row["quality_gate_passed"] for row in summary_rows)
    )
    blockers: list[str] = []
    if not reviews_complete:
        blockers.append("incomplete_first_pass_reviews")
    if unresolved_ids:
        blockers.append("unresolved_adjudication")
    if unacceptable_ids:
        blockers.append("frontier_quality_gate_failed")

    summary = {
        "schema_version": 1,
        "expected_frontier_count": EXPECTED_FRONTIER_COUNT,
        "minimum_acceptable_rating": MIN_ACCEPTABLE_RATING,
        "required_final_missing_prerequisite": 0,
        "first_pass": {
            "complete_frontier_count": first_pass_complete_count,
            "reviews_complete": reviews_complete,
        },
        "agreement": {
            "appropriateness": _agreement(
                r1, r2, "appropriateness", tuple(range(1, 6))
            ),
            "scenario_fit": _agreement(
                r1, r2, "scenario_fit", tuple(range(1, 6))
            ),
            "missing_prerequisite": _agreement(
                r1, r2, "missing_prerequisite", (0, 1)
            ),
        },
        "adjudication": {
            "queue_count": len(queue_rows),
            "completed_count": adjudicated_count,
            "unresolved_count": len(unresolved_ids),
            "unresolved_frontier_ids": unresolved_ids,
        },
        "quality_gate": {
            "failed_count": len(unacceptable_ids),
            "failed_frontier_ids": unacceptable_ids,
        },
        "frontier_inventory_sha256": manifest_verification[
            "frontier_inventory_sha256"
        ],
        "input_artifacts": {
            "export_manifest": {
                "path": resolved_manifest.name,
                "sha256": manifest_verification["manifest_sha256"],
            },
            "review_packets": {
                reviewer_id: {
                    "path": path.name,
                    "immutable_sha256": manifest_verification[
                        "packet_immutable_sha256"
                    ][reviewer_id],
                    "file_sha256": file_sha256(path),
                }
                for reviewer_id, path in (("R1", r1_path), ("R2", r2_path))
            },
        },
        "generation_ready": generation_ready,
        "generation_ready_blockers": blockers,
    }
    return summary, queue_rows, summary_rows


def _write_csv(
    rows: Iterable[dict[str, Any]], fieldnames: tuple[str, ...], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_analysis(
    summary: dict[str, Any],
    queue_rows: list[dict[str, str]],
    summary_rows: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = output_dir / "frontier_review_summary.json"
    queue_csv = output_dir / "frontier_adjudication_queue.csv"
    detail_csv = output_dir / "frontier_review_summary.csv"
    final_manifest_path = output_dir / "frontier_review_final_manifest.json"
    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_csv(queue_rows, ADJUDICATION_FIELDS, queue_csv)
    _write_csv(summary_rows, SUMMARY_FIELDS, detail_csv)
    final_manifest = {
        "schema_version": 1,
        "hash_algorithm": "sha256",
        "generation_ready": summary["generation_ready"],
        "frontier_inventory_sha256": summary["frontier_inventory_sha256"],
        "input_artifacts": summary["input_artifacts"],
        "analysis_artifacts": {
            "summary": {
                "path": summary_json.name,
                "sha256": file_sha256(summary_json),
            },
            "adjudication_queue": {
                "path": queue_csv.name,
                "sha256": file_sha256(queue_csv),
            },
            "detail": {
                "path": detail_csv.name,
                "sha256": file_sha256(detail_csv),
            },
        },
    }
    final_manifest_path.write_text(
        json.dumps(final_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "summary_json": summary_json,
        "queue_csv": queue_csv,
        "detail_csv": detail_csv,
        "final_manifest": final_manifest_path,
    }


def _local_artifact(base: Path, relative: str, label: str) -> Path:
    if not relative or Path(relative).name != relative:
        raise ValueError(f"unsafe {label} path in final frontier manifest")
    path = (base / relative).resolve()
    if path.parent != base.resolve():
        raise ValueError(f"{label} path escapes the frontier review directory")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def verify_final_review_manifest(path: Path) -> dict[str, Any]:
    """Verify the complete, freeze-safe frontier review artifact set."""

    path = path.resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("hash_algorithm") != "sha256":
        raise ValueError("unsupported final frontier review manifest")
    base = path.parent
    inputs = payload.get("input_artifacts")
    if not isinstance(inputs, dict):
        raise ValueError("final frontier manifest is missing input_artifacts")
    export_record = inputs.get("export_manifest")
    packets = inputs.get("review_packets")
    if not isinstance(export_record, dict) or not isinstance(packets, dict):
        raise ValueError("final frontier manifest input records are malformed")
    export_path = _local_artifact(
        base, str(export_record.get("path") or ""), "export manifest"
    )
    if file_sha256(export_path) != export_record.get("sha256"):
        raise ValueError("export manifest hash mismatch in final frontier review")
    if set(packets) != set(REVIEWERS):
        raise ValueError("final frontier manifest must contain R1 and R2 packets")
    packet_paths = {
        reviewer_id: _local_artifact(
            base,
            str(packets[reviewer_id].get("path") or ""),
            f"{reviewer_id} packet",
        )
        for reviewer_id in REVIEWERS
    }
    immutable = verify_review_packet_manifest(export_path, packet_paths)
    if immutable["frontier_inventory_sha256"] != payload.get(
        "frontier_inventory_sha256"
    ):
        raise ValueError("final frontier inventory hash mismatch")
    for reviewer_id, packet_path in packet_paths.items():
        record = packets[reviewer_id]
        if file_sha256(packet_path) != record.get("file_sha256"):
            raise ValueError(f"completed packet hash mismatch for {reviewer_id}")
        if immutable["packet_immutable_sha256"][reviewer_id] != record.get(
            "immutable_sha256"
        ):
            raise ValueError(f"immutable packet hash mismatch for {reviewer_id}")

    analysis = payload.get("analysis_artifacts")
    if not isinstance(analysis, dict) or set(analysis) != {
        "summary",
        "adjudication_queue",
        "detail",
    }:
        raise ValueError("final frontier manifest analysis records are malformed")
    resolved_analysis: dict[str, Path] = {}
    for name, record in analysis.items():
        if not isinstance(record, dict):
            raise ValueError(f"invalid final analysis record: {name}")
        artifact = _local_artifact(
            base, str(record.get("path") or ""), f"analysis {name}"
        )
        if file_sha256(artifact) != record.get("sha256"):
            raise ValueError(f"final frontier analysis hash mismatch: {name}")
        resolved_analysis[name] = artifact

    stored_summary = json.loads(
        resolved_analysis["summary"].read_text(encoding="utf-8")
    )
    if stored_summary.get("generation_ready") != payload.get("generation_ready"):
        raise ValueError("final manifest and summary disagree on generation_ready")
    if stored_summary.get("frontier_inventory_sha256") != payload.get(
        "frontier_inventory_sha256"
    ):
        raise ValueError("final manifest and summary use different inventories")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate R1/R2 frontier reviews and enforce the generation gate."
    )
    default_dir = ROOT / "results" / "frontier_review"
    parser.add_argument("--graph", default=str(GRAPH_PATH))
    parser.add_argument("--r1", default=str(default_dir / "frontier_review_R1.csv"))
    parser.add_argument("--r2", default=str(default_dir / "frontier_review_R2.csv"))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--adjudication", default=None)
    parser.add_argument("--output-dir", default=str(default_dir))
    args = parser.parse_args()

    summary, queue_rows, detail_rows = analyze_reviews(
        Path(args.r1),
        Path(args.r2),
        adjudication_path=(Path(args.adjudication) if args.adjudication else None),
        manifest_path=(Path(args.manifest) if args.manifest else None),
        graph=load_graph(args.graph),
    )
    paths = write_analysis(summary, queue_rows, detail_rows, Path(args.output_dir))
    print(
        f"First-pass complete: {summary['first_pass']['complete_frontier_count']}/"
        f"{summary['expected_frontier_count']}"
    )
    print(
        f"Adjudication unresolved: {summary['adjudication']['unresolved_count']}; "
        f"quality failures: {summary['quality_gate']['failed_count']}"
    )
    print(f"generation_ready={str(summary['generation_ready']).lower()}")
    print(f"Summary: {paths['summary_json']}")
    print(f"Final manifest: {paths['final_manifest']}")


if __name__ == "__main__":
    main()
