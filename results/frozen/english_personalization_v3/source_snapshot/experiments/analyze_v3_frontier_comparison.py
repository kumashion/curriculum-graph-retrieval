"""Validate, adjudicate, and summarize the v3 selector A/B review.

Ratings are mapped from reviewer-facing A/B labels to graph/flat only after
both independent reviews are complete.  The output summary is intentionally
small and stable so the v3 full-generation runner can use it as a hard gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping

from experiments.export_v3_frontier_comparison import (
    DEFAULT_SEED,
    EXPECTED_COMPARISONS,
    REVIEW_TYPE,
    SCHEMA_VERSION,
    file_sha256,
    verify_packet_payload,
)


ROOT = Path(__file__).resolve().parents[1]
ORDINAL_FIELDS = ("appropriateness", "scenario_fit")
SELECTORS = ("graph", "flat")
PREFERENCES = {"graph", "flat", "tie"}
NONINFERIORITY_MARGIN = -0.5
ORDINAL_QWK_THRESHOLD = 0.60
BINARY_AC1_THRESHOLD = 0.80
DEFAULT_BOOTSTRAP_ITERATIONS = 5000
FRONTIER_ANALYSIS_SOURCE_FILES = (
    "experiments/export_v3_frontier_comparison.py",
    "experiments/analyze_v3_frontier_comparison.py",
)

RESPONSE_FIELDS = (
    "a_appropriateness_rating_1to5",
    "b_appropriateness_rating_1to5",
    "a_scenario_fit_rating_1to5",
    "b_scenario_fit_rating_1to5",
    "a_missing_prerequisite",
    "b_missing_prerequisite",
    "preference",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def frontier_analysis_source_sha256s() -> dict[str, str]:
    """Return the exact review/export implementation bound to the evidence."""

    return {
        relative: file_sha256(ROOT / relative)
        for relative in FRONTIER_ANALYSIS_SOURCE_FILES
    }


def _local_file(base: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).name != relative:
        raise ValueError(f"unsafe {label} path in v3 frontier manifest")
    path = (base / relative).resolve()
    if path.parent != base.resolve() or not path.is_file():
        raise ValueError(f"missing or unsafe {label}: {relative!r}")
    return path


def load_export_bundle(
    manifest_path: Path, private_key_path: Path
) -> dict[str, Any]:
    """Verify public packets and their separately stored private selector key."""

    manifest_path = manifest_path.resolve()
    private_key_path = private_key_path.resolve()
    manifest = _read_json(manifest_path)
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("review_type") != REVIEW_TYPE
        or manifest.get("hash_algorithm") != "sha256"
        or manifest.get("seed") != DEFAULT_SEED
    ):
        raise ValueError("unsupported v3 frontier comparison manifest")
    reviewers = manifest.get("reviewers")
    if (
        not isinstance(reviewers, list)
        or len(reviewers) != 2
        or len(set(reviewers)) != 2
        or not all(isinstance(item, str) and item for item in reviewers)
    ):
        raise ValueError("manifest must declare two distinct reviewer ids")
    if manifest.get("comparison_count") != EXPECTED_COMPARISONS:
        raise ValueError("manifest must declare exactly 40 comparisons")
    if file_sha256(private_key_path) != manifest.get("private_key_sha256"):
        raise ValueError("private selector key hash does not match export manifest")
    private_key = _read_json(private_key_path)
    selector_audit_hash = manifest.get("selector_audit_sha256")
    if (
        not isinstance(private_key, Mapping)
        or private_key.get("schema_version") != SCHEMA_VERSION
        or private_key.get("review_type") != REVIEW_TYPE
        or private_key.get("seed") != manifest.get("seed")
        or not isinstance(selector_audit_hash, str)
        or len(selector_audit_hash) != 64
        or private_key.get("selector_audit_sha256")
        != selector_audit_hash
        or private_key.get("selector_inventory_sha256")
        != manifest.get("selector_inventory_sha256")
    ):
        raise ValueError("private selector key is incompatible with the manifest")
    private_reviewers = private_key.get("reviewers")
    packet_records = manifest.get("packets")
    if not isinstance(private_reviewers, Mapping) or set(private_reviewers) != set(reviewers):
        raise ValueError("private key does not describe both reviewers")
    if not isinstance(packet_records, Mapping) or set(packet_records) != set(reviewers):
        raise ValueError("manifest does not describe both reviewer packets")

    packet_payloads: dict[str, dict[str, Any]] = {}
    packet_paths: dict[str, Path] = {}
    key_rows: dict[str, dict[str, dict[str, Any]]] = {}
    canonical_ids: set[str] | None = None
    for reviewer_id in reviewers:
        record = packet_records[reviewer_id]
        if not isinstance(record, Mapping):
            raise ValueError(f"invalid packet record for {reviewer_id}")
        packet_path = _local_file(
            manifest_path.parent, record.get("json_path"), f"{reviewer_id} JSON packet"
        )
        if file_sha256(packet_path) != record.get("json_sha256"):
            raise ValueError(f"JSON packet file hash mismatch for {reviewer_id}")
        packet = _read_json(packet_path)
        if not isinstance(packet, dict):
            raise ValueError(f"packet for {reviewer_id} must be a mapping")
        immutable_hash = verify_packet_payload(packet, reviewer_id)
        if immutable_hash != record.get("immutable_sha256"):
            raise ValueError(f"packet immutable hash mismatch for {reviewer_id}")
        private_record = private_reviewers[reviewer_id]
        if (
            not isinstance(private_record, Mapping)
            or private_record.get("packet_immutable_sha256") != immutable_hash
        ):
            raise ValueError(f"private key packet hash mismatch for {reviewer_id}")
        raw_key_items = private_record.get("items")
        if not isinstance(raw_key_items, list) or len(raw_key_items) != EXPECTED_COMPARISONS:
            raise ValueError(f"private key is missing rows for {reviewer_id}")
        mapped: dict[str, dict[str, Any]] = {}
        for raw in raw_key_items:
            if not isinstance(raw, Mapping):
                raise ValueError("private selector key rows must be mappings")
            item_id = raw.get("comparison_review_id")
            if not isinstance(item_id, str) or not item_id or item_id in mapped:
                raise ValueError(f"invalid private comparison id for {reviewer_id}")
            if {raw.get("a_selector"), raw.get("b_selector")} != set(SELECTORS):
                raise ValueError(f"invalid A/B selector mapping for {reviewer_id}/{item_id}")
            mapped[item_id] = dict(raw)
        packet_ids = {item["comparison_review_id"] for item in packet["items"]}
        if set(mapped) != packet_ids:
            raise ValueError(f"packet and private key ids differ for {reviewer_id}")
        if canonical_ids is None:
            canonical_ids = packet_ids
        elif canonical_ids != packet_ids:
            raise ValueError("reviewer packets contain different comparison ids")
        packet_payloads[reviewer_id] = packet
        packet_paths[reviewer_id] = packet_path
        key_rows[reviewer_id] = mapped

    assert canonical_ids is not None
    first_reviewer = reviewers[0]
    for item_id in canonical_ids:
        first = key_rows[first_reviewer][item_id]
        for reviewer_id in reviewers[1:]:
            second = key_rows[reviewer_id][item_id]
            for field in (
                "profile",
                "profile_label",
                "pair_id",
                "pair_role",
                "stratum",
                "target_cefr",
                "scenario",
            ):
                if first.get(field) != second.get(field):
                    raise ValueError(
                        f"reviewer private keys disagree on {item_id}/{field}"
                    )
    return {
        "manifest": dict(manifest),
        "manifest_path": manifest_path,
        "private_key": dict(private_key),
        "private_key_path": private_key_path,
        "reviewers": tuple(reviewers),
        "packets": packet_payloads,
        "packet_paths": packet_paths,
        "key_rows": key_rows,
        "comparison_ids": sorted(canonical_ids),
    }


def _integer(value: Any, *, field: str, allowed: set[int]) -> int:
    if isinstance(value, bool) or type(value) is not int or value not in allowed:
        choices = ", ".join(str(item) for item in sorted(allowed))
        raise ValueError(f"{field} must be one of {{{choices}}}")
    return value


def load_completed_review(
    path: Path,
    reviewer_id: str,
    packet: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Strictly validate one completed JSON downloaded from the local app."""

    payload = _read_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"completed review must be a mapping: {path}")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported completed review schema: {path}")
    if payload.get("review_type") != REVIEW_TYPE:
        raise ValueError(f"unexpected completed review type: {path}")
    if payload.get("reviewer_id") != reviewer_id:
        raise ValueError(f"completed reviewer_id must be {reviewer_id}")
    if payload.get("packet_immutable_sha256") != packet.get("immutable_sha256"):
        raise ValueError(f"completed review uses the wrong packet: {reviewer_id}")
    if payload.get("status") != "complete":
        raise ValueError(f"{reviewer_id} review is a draft, not a completed review")
    responses = payload.get("responses")
    if not isinstance(responses, list):
        raise ValueError(f"{reviewer_id} responses must be a list")
    expected_ids = {item["comparison_review_id"] for item in packet["items"]}
    observed: dict[str, dict[str, Any]] = {}
    for response in responses:
        if not isinstance(response, Mapping):
            raise ValueError(f"{reviewer_id} response rows must be mappings")
        item_id = response.get("comparison_review_id")
        if not isinstance(item_id, str) or item_id not in expected_ids:
            raise ValueError(f"unexpected comparison id in {reviewer_id}: {item_id!r}")
        if item_id in observed:
            raise ValueError(f"duplicate completed response: {reviewer_id}/{item_id}")
        parsed = {
            field: _integer(
                response.get(field),
                field=f"{reviewer_id}/{item_id}/{field}",
                allowed=set(range(1, 6)) if "rating_1to5" in field else {0, 1},
            )
            for field in RESPONSE_FIELDS
            if field != "preference"
        }
        preference = response.get("preference")
        if preference not in {"A", "B", "tie"}:
            raise ValueError(
                f"{reviewer_id}/{item_id}/preference must be A, B, or tie"
            )
        notes = response.get("reviewer_notes", "")
        if not isinstance(notes, str):
            raise ValueError(f"{reviewer_id}/{item_id}/reviewer_notes must be text")
        parsed["preference"] = preference
        parsed["reviewer_notes"] = notes
        observed[item_id] = parsed
    missing = sorted(expected_ids - set(observed))
    if missing or len(observed) != EXPECTED_COMPARISONS:
        raise ValueError(
            f"{reviewer_id} completed review is incomplete; missing {missing[:5]}"
        )
    return observed


def _canonical_scores(
    ab_scores: Mapping[str, Any], key_row: Mapping[str, Any]
) -> dict[str, Any]:
    result: dict[str, Any] = {"reviewer_notes": ab_scores["reviewer_notes"]}
    for selector in SELECTORS:
        letter = "a" if key_row["a_selector"] == selector else "b"
        result[f"{selector}_appropriateness"] = ab_scores[
            f"{letter}_appropriateness_rating_1to5"
        ]
        result[f"{selector}_scenario_fit"] = ab_scores[
            f"{letter}_scenario_fit_rating_1to5"
        ]
        result[f"{selector}_missing_prerequisite"] = ab_scores[
            f"{letter}_missing_prerequisite"
        ]
    if ab_scores["preference"] == "tie":
        result["preference"] = "tie"
    else:
        selected = ab_scores["preference"].lower()
        result["preference"] = key_row[f"{selected}_selector"]
    return result


def raw_agreement(first: list[Any], second: list[Any]) -> float:
    if not first or len(first) != len(second):
        raise ValueError("agreement requires equal non-empty vectors")
    return sum(left == right for left, right in zip(first, second, strict=True)) / len(first)


def quadratic_weighted_kappa(first: list[int], second: list[int]) -> float:
    if not first or len(first) != len(second):
        raise ValueError("QWK requires equal non-empty vectors")
    categories = tuple(range(1, 6))
    first_counts = Counter(first)
    second_counts = Counter(second)
    n = len(first)
    observed = sum(((a - b) / 4) ** 2 for a, b in zip(first, second, strict=True)) / n
    expected = sum(
        (((a - b) / 4) ** 2) * first_counts[a] * second_counts[b]
        for a in categories
        for b in categories
    ) / (n * n)
    if math.isclose(expected, 0.0):
        return 1.0 if math.isclose(observed, 0.0) else 0.0
    return 1.0 - observed / expected


def cohen_kappa(first: list[Any], second: list[Any], categories: Iterable[Any]) -> float:
    observed = raw_agreement(first, second)
    n = len(first)
    expected = sum(first.count(value) * second.count(value) for value in categories) / (n * n)
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return (observed - expected) / (1 - expected)


def gwet_ac1_binary(first: list[int], second: list[int]) -> float:
    observed = raw_agreement(first, second)
    prevalence = (sum(first) + sum(second)) / (2 * len(first))
    expected = 2 * prevalence * (1 - prevalence)
    return (observed - expected) / (1 - expected)


def _agreement_summary(
    r1: Mapping[str, Mapping[str, Any]],
    r2: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    ordinal: dict[str, Any] = {}
    binary: dict[str, Any] = {}
    for selector in SELECTORS:
        for metric in ORDINAL_FIELDS:
            field = f"{selector}_{metric}"
            first = [int(r1[item_id][field]) for item_id in sorted(r1)]
            second = [int(r2[item_id][field]) for item_id in sorted(r1)]
            qwk = quadratic_weighted_kappa(first, second)
            ordinal[field] = {
                "n": len(first),
                "raw_agreement": raw_agreement(first, second),
                "quadratic_weighted_kappa": qwk,
                "threshold": ORDINAL_QWK_THRESHOLD,
                "passed": qwk >= ORDINAL_QWK_THRESHOLD,
            }
        field = f"{selector}_missing_prerequisite"
        first = [int(r1[item_id][field]) for item_id in sorted(r1)]
        second = [int(r2[item_id][field]) for item_id in sorted(r1)]
        ac1 = gwet_ac1_binary(first, second)
        binary[field] = {
            "n": len(first),
            "positive_rate": (sum(first) + sum(second)) / (2 * len(first)),
            "raw_agreement": raw_agreement(first, second),
            "cohen_kappa": cohen_kappa(first, second, (0, 1)),
            "gwet_ac1": ac1,
            "threshold": BINARY_AC1_THRESHOLD,
            "passed": ac1 >= BINARY_AC1_THRESHOLD,
        }
    first_preference = [r1[item_id]["preference"] for item_id in sorted(r1)]
    second_preference = [r2[item_id]["preference"] for item_id in sorted(r1)]
    preference = {
        "n": len(first_preference),
        "raw_agreement": raw_agreement(first_preference, second_preference),
        "cohen_kappa": cohen_kappa(
            first_preference, second_preference, ("graph", "flat", "tie")
        ),
    }
    gate_passed = all(row["passed"] for row in ordinal.values()) and all(
        row["passed"] for row in binary.values()
    )
    return {
        "ordinal": ordinal,
        "binary": binary,
        "preference": preference,
        "gate_passed": gate_passed,
        "recalibration_required": not gate_passed,
    }


def _queue_reasons(first: Mapping[str, Any], second: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    for selector in SELECTORS:
        for metric in ORDINAL_FIELDS:
            field = f"{selector}_{metric}"
            if abs(int(first[field]) - int(second[field])) >= 2:
                reasons.append(f"{field}_difference_ge_2")
        field = f"{selector}_missing_prerequisite"
        if first[field] != second[field]:
            reasons.append(f"{field}_disagreement")
    if first["graph_missing_prerequisite"] == 1 or second["graph_missing_prerequisite"] == 1:
        reasons.append("graph_missing_prerequisite_flag")
    if first["preference"] != second["preference"]:
        reasons.append("preference_disagreement")
    return reasons


def _packet_item(packet: Mapping[str, Any], item_id: str) -> Mapping[str, Any]:
    return next(item for item in packet["items"] if item["comparison_review_id"] == item_id)


def _canonical_targets(
    packet: Mapping[str, Any], key_row: Mapping[str, Any], item_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    item = _packet_item(packet, item_id)
    graph_letter = "a" if key_row["a_selector"] == "graph" else "b"
    flat_letter = "b" if graph_letter == "a" else "a"
    return (
        list(item[f"option_{graph_letter}_targets"]),
        list(item[f"option_{flat_letter}_targets"]),
    )


def build_adjudication_queue(
    bundle: Mapping[str, Any],
    canonical: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    reviewers = bundle["reviewers"]
    first_id, second_id = reviewers
    first = canonical[first_id]
    second = canonical[second_id]
    reference_packet = bundle["packets"][first_id]
    reference_key = bundle["key_rows"][first_id]
    items: list[dict[str, Any]] = []
    for item_id in bundle["comparison_ids"]:
        reasons = _queue_reasons(first[item_id], second[item_id])
        if not reasons:
            continue
        key_row = reference_key[item_id]
        graph_targets, flat_targets = _canonical_targets(
            reference_packet, key_row, item_id
        )
        packet_item = _packet_item(reference_packet, item_id)
        items.append(
            {
                "comparison_review_id": item_id,
                "pair_id": key_row["pair_id"],
                "stratum": key_row["stratum"],
                "target_cefr": key_row["target_cefr"],
                "scenario": key_row["scenario"],
                "learner_state": packet_item["learner_state"],
                "graph_targets": graph_targets,
                "flat_targets": flat_targets,
                "queue_reasons": reasons,
                "first_pass": {
                    first_id: dict(first[item_id]),
                    second_id: dict(second[item_id]),
                },
            }
        )
    queue = {
        "schema_version": SCHEMA_VERSION,
        "review_type": REVIEW_TYPE,
        "reviewers": list(reviewers),
        "queue_count": len(items),
        "items": items,
    }
    queue["immutable_sha256"] = _sha256_json(queue)
    return queue


def _load_adjudication(
    path: Path | None, queue: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    payload = _read_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError("completed adjudication must be a mapping")
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("review_type") != REVIEW_TYPE
        or payload.get("queue_immutable_sha256") != queue.get("immutable_sha256")
    ):
        raise ValueError("completed adjudication does not match the current queue")
    if payload.get("status") != "complete":
        raise ValueError("adjudication JSON is a draft, not completed")
    adjudicator_id = payload.get("adjudicator_id")
    if not isinstance(adjudicator_id, str) or not adjudicator_id.strip():
        raise ValueError("completed adjudication requires adjudicator_id")
    responses = payload.get("responses")
    if not isinstance(responses, list):
        raise ValueError("adjudication responses must be a list")
    expected_ids = {item["comparison_review_id"] for item in queue["items"]}
    observed: dict[str, dict[str, Any]] = {}
    for response in responses:
        if not isinstance(response, Mapping):
            raise ValueError("adjudication response rows must be mappings")
        item_id = response.get("comparison_review_id")
        if item_id not in expected_ids or item_id in observed:
            raise ValueError(f"invalid adjudication comparison id: {item_id!r}")
        row: dict[str, Any] = {}
        for selector in SELECTORS:
            for metric in ORDINAL_FIELDS:
                field = f"{selector}_{metric}"
                row[field] = _integer(
                    response.get(field), field=field, allowed=set(range(1, 6))
                )
            field = f"{selector}_missing_prerequisite"
            row[field] = _integer(response.get(field), field=field, allowed={0, 1})
        if response.get("preference") not in PREFERENCES:
            raise ValueError("adjudicated preference must be graph, flat, or tie")
        notes = response.get("adjudication_notes")
        if not isinstance(notes, str) or not notes.strip():
            raise ValueError(f"adjudication notes are required for {item_id}")
        row["preference"] = response["preference"]
        row["adjudicator_id"] = adjudicator_id.strip()
        row["adjudication_notes"] = notes.strip()
        observed[str(item_id)] = row
    missing = sorted(expected_ids - set(observed))
    if missing:
        raise ValueError(f"completed adjudication is missing queue rows: {missing}")
    return observed


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _noninferiority(
    rows: list[dict[str, Any]],
    metric: str,
    *,
    seed: int,
    iterations: int,
) -> dict[str, Any]:
    effects: dict[tuple[str, str], float] = {}
    for row in rows:
        coordinate = (str(row["pair_id"]), str(row["scenario"]))
        if coordinate in effects:
            raise ValueError(
                f"duplicate v3 selector-review pair/scenario unit: {coordinate}"
            )
        final = row.get("final")
        if final is None:
            continue
        effects[coordinate] = float(final[f"graph_{metric}"]) - float(
            final[f"flat_{metric}"]
        )
    pair_ids = sorted({pair_id for pair_id, _ in effects})
    scenarios = sorted({scenario for _, scenario in effects})
    complete_cross = (
        len(effects) == EXPECTED_COMPARISONS
        and len(pair_ids) == 4
        and len(scenarios) == 10
        and set(effects)
        == {
            (pair_id, scenario)
            for pair_id in pair_ids
            for scenario in scenarios
        }
    )
    if not complete_cross:
        return {
            "n": len(effects),
            "margin": NONINFERIORITY_MARGIN,
            "point_estimate": None,
            "ci_95": [None, None],
            "pair_cluster_count": len(pair_ids),
            "scenario_cluster_count": len(scenarios),
            "bootstrap_design": "crossed_pair_and_scenario_cluster_resampling",
            "passed": False,
            "analysis_complete": False,
        }
    if iterations <= 0:
        raise ValueError("bootstrap_iterations must be positive")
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
    lower = _percentile(estimates, 0.025)
    upper = _percentile(estimates, 0.975)
    return {
        "n": len(effects),
        "margin": NONINFERIORITY_MARGIN,
        "point_estimate": mean(effects.values()),
        "ci_95": [lower, upper],
        "pair_cluster_count": len(pair_ids),
        "scenario_cluster_count": len(scenarios),
        "bootstrap_design": "crossed_pair_and_scenario_cluster_resampling",
        "bootstrap_iterations": iterations,
        "passed": lower > NONINFERIORITY_MARGIN,
        "analysis_complete": True,
    }


def analyze_v3_frontier_comparison(
    manifest_path: Path,
    private_key_path: Path,
    completed_paths: Mapping[str, Path],
    *,
    adjudication_path: Path | None = None,
    bootstrap_iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    bundle = load_export_bundle(manifest_path, private_key_path)
    if seed != DEFAULT_SEED or seed != bundle["manifest"]["seed"]:
        raise ValueError("v3 selector analysis seed differs from the export seed")
    if set(completed_paths) != set(bundle["reviewers"]):
        raise ValueError("completed_paths must provide exactly the two manifest reviewers")
    if len({Path(path).resolve() for path in completed_paths.values()}) != 2:
        raise ValueError("the two reviewers must use distinct completed files")
    canonical: dict[str, dict[str, dict[str, Any]]] = {}
    for reviewer_id in bundle["reviewers"]:
        completed = load_completed_review(
            Path(completed_paths[reviewer_id]),
            reviewer_id,
            bundle["packets"][reviewer_id],
        )
        canonical[reviewer_id] = {
            item_id: _canonical_scores(
                completed[item_id], bundle["key_rows"][reviewer_id][item_id]
            )
            for item_id in bundle["comparison_ids"]
        }

    agreement = _agreement_summary(
        canonical[bundle["reviewers"][0]], canonical[bundle["reviewers"][1]]
    )
    queue = build_adjudication_queue(bundle, canonical)
    adjudication = _load_adjudication(adjudication_path, queue)
    detail: list[dict[str, Any]] = []
    unresolved: list[str] = []
    first_id, second_id = bundle["reviewers"]
    first = canonical[first_id]
    second = canonical[second_id]
    key_rows = bundle["key_rows"][first_id]
    queue_ids = {item["comparison_review_id"] for item in queue["items"]}
    for item_id in bundle["comparison_ids"]:
        if item_id in queue_ids:
            final = adjudication.get(item_id)
            if final is None:
                unresolved.append(item_id)
        else:
            final = {
                **{
                    f"{selector}_{metric}": mean(
                        [
                            first[item_id][f"{selector}_{metric}"],
                            second[item_id][f"{selector}_{metric}"],
                        ]
                    )
                    for selector in SELECTORS
                    for metric in ORDINAL_FIELDS
                },
                **{
                    f"{selector}_missing_prerequisite": first[item_id][
                        f"{selector}_missing_prerequisite"
                    ]
                    for selector in SELECTORS
                },
                "preference": first[item_id]["preference"],
                "adjudicator_id": "",
                "adjudication_notes": "",
            }
        key = key_rows[item_id]
        detail.append(
            {
                "comparison_review_id": item_id,
                "profile": key["profile"],
                "pair_id": key["pair_id"],
                "pair_role": key["pair_role"],
                "stratum": key["stratum"],
                "target_cefr": key["target_cefr"],
                "scenario": key["scenario"],
                "queue_reasons": next(
                    (
                        item["queue_reasons"]
                        for item in queue["items"]
                        if item["comparison_review_id"] == item_id
                    ),
                    [],
                ),
                "needs_adjudication": item_id in queue_ids,
                "adjudication_complete": item_id not in queue_ids or final is not None,
                "first_pass": {first_id: first[item_id], second_id: second[item_id]},
                "final": final,
                "status": "accepted" if final is not None else "pending_adjudication",
            }
        )

    finalized = [row for row in detail if row["final"] is not None]
    ni: dict[str, Any] = {}
    for metric in ORDINAL_FIELDS:
        metric_seed = int.from_bytes(
            hashlib.sha256(f"{seed}|{metric}".encode("utf-8")).digest()[:8],
            "big",
        )
        ni[metric] = _noninferiority(
            detail,
            metric,
            seed=metric_seed,
            iterations=bootstrap_iterations,
        )
    graph_missing_ids = [
        row["comparison_review_id"]
        for row in finalized
        if row["final"]["graph_missing_prerequisite"] == 1
    ]
    preference_counts = Counter(
        row["final"]["preference"] for row in finalized
    )
    analysis_complete = len(finalized) == EXPECTED_COMPARISONS and not unresolved
    blockers: list[str] = []
    if unresolved:
        blockers.append("unresolved_adjudication")
    if not agreement["gate_passed"]:
        blockers.append("agreement_recalibration_required")
    if graph_missing_ids:
        blockers.append("graph_missing_prerequisite_flag")
    if not ni["appropriateness"]["passed"]:
        blockers.append("appropriateness_noninferiority_failed")
    if not ni["scenario_fit"]["passed"]:
        blockers.append("scenario_fit_noninferiority_failed")
    if not analysis_complete:
        blockers.append("analysis_incomplete")
    freeze_ready = not blockers
    summary = {
        "schema_version": SCHEMA_VERSION,
        "review_type": REVIEW_TYPE,
        "seed": seed,
        "expected_comparison_count": EXPECTED_COMPARISONS,
        "reviewers": list(bundle["reviewers"]),
        "selector_audit_sha256": bundle["manifest"].get(
            "selector_audit_sha256"
        ),
        "analysis_source_sha256": frontier_analysis_source_sha256s(),
        "analysis_complete": analysis_complete,
        "unresolved_adjudication_count": len(unresolved),
        "unresolved_adjudication_ids": unresolved,
        "agreement": agreement,
        "agreement_gate_passed": agreement["gate_passed"],
        "noninferiority": ni,
        "appropriateness_noninferiority_pass": ni["appropriateness"]["passed"],
        "scenario_fit_noninferiority_pass": ni["scenario_fit"]["passed"],
        "graph_missing_prerequisite_count": len(graph_missing_ids),
        "graph_missing_prerequisite_ids": graph_missing_ids,
        "preference_counts": {
            choice: preference_counts.get(choice, 0)
            for choice in ("graph", "flat", "tie")
        },
        "adjudication": {
            "queue_count": queue["queue_count"],
            "completed_count": len(adjudication),
            "unresolved_count": len(unresolved),
            "queue_immutable_sha256": queue["immutable_sha256"],
        },
        "input_artifacts": {
            "export_manifest_sha256": file_sha256(bundle["manifest_path"]),
            "private_key_sha256": file_sha256(bundle["private_key_path"]),
            "completed_review_sha256": {
                reviewer_id: file_sha256(Path(completed_paths[reviewer_id]))
                for reviewer_id in bundle["reviewers"]
            },
            "adjudication_sha256": (
                file_sha256(adjudication_path) if adjudication_path is not None else None
            ),
        },
        "freeze_ready": freeze_ready,
        "freeze_ready_blockers": blockers,
    }
    return summary, queue, detail


def _adjudication_html(queue: Mapping[str, Any]) -> str:
    payload = json.dumps(queue, ensure_ascii=False).replace("<", "\\u003c")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V3 frontier adjudication</title>
<style>body{{font:15px/1.45 system-ui;margin:0;background:#eef1f7;color:#172033}}header{{position:sticky;top:0;background:#fff;padding:14px 20px;border-bottom:1px solid #d9deea;z-index:2}}main{{max-width:1100px;margin:20px auto;padding:0 18px 70px}}.item{{background:#fff;border:1px solid #d9deea;border-radius:12px;padding:18px;margin:16px 0}}.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}.selector{{border:1px solid #d9deea;border-radius:8px;padding:12px}}fieldset{{border:0;padding:0;margin:10px 0}}label{{margin-right:10px}}textarea{{width:100%;min-height:60px}}button{{padding:9px 13px;border:0;border-radius:7px;background:#3159d4;color:#fff;font-weight:700}}pre{{white-space:pre-wrap;background:#f5f7fb;padding:10px}}@media(max-width:750px){{.cols{{grid-template-columns:1fr}}}}</style></head><body><header><strong>V3 frontier adjudication</strong> <label>Adjudicator ID <input id="aid"></label> <button id="export">Validate and export completed JSON</button> <span id="status"></span></header><main id="root"></main>
<script>const Q={payload},state={{}};const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));const vals=(id,f,choices)=>choices.map(v=>`<label><input type="radio" name="${{esc(id)}}:${{esc(f)}}" value="${{esc(v)}}">${{esc(v)}}</label>`).join('');const target=t=>`<div><strong>${{esc(t.label||t.id)}}</strong> <small>${{esc([t.kind,t.cefr,t.pos].filter(Boolean).join(' | '))}}</small><br>${{esc(t.gloss||'')}}</div>`;document.querySelector('#root').innerHTML=Q.items.map(i=>`<section class="item" data-id="${{esc(i.comparison_review_id)}}"><h2>${{esc(i.comparison_review_id)}} - ${{esc(i.scenario)}}</h2><p>Reasons: ${{esc(i.queue_reasons.join(', '))}}</p><pre>${{esc(JSON.stringify(i.learner_state,null,2))}}</pre><div class="cols">${{['graph','flat'].map(s=>`<div class="selector"><h3>${{s}}</h3>${{i[s+'_targets'].map(target).join('')}}<fieldset>Appropriateness: ${{vals(i.comparison_review_id,s+'_appropriateness',[1,2,3,4,5])}}</fieldset><fieldset>Scenario fit: ${{vals(i.comparison_review_id,s+'_scenario_fit',[1,2,3,4,5])}}</fieldset><fieldset>Missing prerequisite: ${{vals(i.comparison_review_id,s+'_missing_prerequisite',[0,1])}}</fieldset></div>`).join('')}}</div><fieldset>Preference: ${{vals(i.comparison_review_id,'preference',['graph','flat','tie'])}}</fieldset><textarea placeholder="Required adjudication rationale"></textarea></section>`).join('');document.querySelectorAll('input').forEach(el=>el.onchange=()=>{{const [id,f]=el.name.split(':');state[id]??={{}};state[id][f]=f.includes('missing')?Number(el.value):(f.includes('preference')?el.value:Number(el.value));}});document.querySelector('#export').onclick=()=>{{const aid=document.querySelector('#aid').value.trim(),rows=[];for(const el of document.querySelectorAll('.item')){{const r=state[el.dataset.id]||{{}},notes=el.querySelector('textarea').value.trim(),req=['graph_appropriateness','flat_appropriateness','graph_scenario_fit','flat_scenario_fit','graph_missing_prerequisite','flat_missing_prerequisite','preference'];if(req.some(k=>r[k]===undefined)||!notes||!aid){{document.querySelector('#status').textContent='Complete every field, rationale, and adjudicator ID.';return}}rows.push({{comparison_review_id:el.dataset.id,...r,adjudication_notes:notes}})}}const out={{schema_version:1,review_type:Q.review_type,queue_immutable_sha256:Q.immutable_sha256,status:'complete',adjudicator_id:aid,responses:rows}},blob=new Blob([JSON.stringify(out,null,2)+'\\n'],{{type:'application/json'}}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='v3_frontier_adjudication_completed.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}};</script></body></html>"""


def write_v3_frontier_analysis(
    summary: Mapping[str, Any],
    queue: Mapping[str, Any],
    detail: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    queue_path = output_dir / "adjudication_queue.json"
    detail_path = output_dir / "detail.json"
    app_path = output_dir / "adjudication.html"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    queue_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    detail_path.write_text(json.dumps(detail, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    app_path.write_text(_adjudication_html(queue), encoding="utf-8")
    final_manifest = {
        "schema_version": SCHEMA_VERSION,
        "review_type": REVIEW_TYPE,
        "seed": summary["seed"],
        "hash_algorithm": "sha256",
        "freeze_ready": bool(summary["freeze_ready"]),
        "summary_sha256": file_sha256(summary_path),
        "input_artifacts": summary["input_artifacts"],
        "analysis_artifacts": {
            "summary": {"path": summary_path.name, "sha256": file_sha256(summary_path)},
            "queue": {"path": queue_path.name, "sha256": file_sha256(queue_path)},
            "detail": {"path": detail_path.name, "sha256": file_sha256(detail_path)},
            "adjudication_app": {"path": app_path.name, "sha256": file_sha256(app_path)},
        },
    }
    final_manifest_path = output_dir / "final_manifest.json"
    final_manifest_path.write_text(
        json.dumps(final_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "summary": summary_path,
        "queue": queue_path,
        "detail": detail_path,
        "adjudication_app": app_path,
        "final_manifest": final_manifest_path,
    }


def verify_v3_frontier_final_manifest(path: Path) -> dict[str, Any]:
    path = path.resolve()
    payload = _read_json(path)
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("review_type") != REVIEW_TYPE
        or payload.get("hash_algorithm") != "sha256"
        or payload.get("seed") != DEFAULT_SEED
    ):
        raise ValueError("unsupported v3 frontier final manifest")
    records = payload.get("analysis_artifacts")
    if not isinstance(records, Mapping) or set(records) != {
        "summary", "queue", "detail", "adjudication_app"
    }:
        raise ValueError("v3 frontier final manifest has incomplete artifacts")
    resolved: dict[str, Path] = {}
    for name, record in records.items():
        if not isinstance(record, Mapping):
            raise ValueError(f"invalid analysis artifact record: {name}")
        artifact = _local_file(path.parent, record.get("path"), name)
        if file_sha256(artifact) != record.get("sha256"):
            raise ValueError(f"v3 frontier analysis hash mismatch: {name}")
        resolved[name] = artifact
    summary = _read_json(resolved["summary"])
    if file_sha256(resolved["summary"]) != payload.get("summary_sha256"):
        raise ValueError("top-level summary hash does not match summary.json")
    if summary.get("freeze_ready") != payload.get("freeze_ready"):
        raise ValueError("summary and final manifest disagree on freeze_ready")
    if summary.get("seed") != payload.get("seed"):
        raise ValueError("summary and final manifest disagree on seed")
    queue = _read_json(resolved["queue"])
    if summary.get("adjudication", {}).get("queue_immutable_sha256") != queue.get("immutable_sha256"):
        raise ValueError("summary and queue hashes do not agree")
    return dict(payload)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze two completed v3 frontier A/B reviews."
    )
    default_dir = ROOT / "results" / "v3-selector-review"
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--private-key", required=True)
    parser.add_argument("--r1", required=True)
    parser.add_argument("--r2", required=True)
    parser.add_argument("--adjudication")
    parser.add_argument("--output-dir", default=str(default_dir))
    parser.add_argument("--bootstrap-iterations", type=int, default=DEFAULT_BOOTSTRAP_ITERATIONS)
    args = parser.parse_args()
    summary, queue, detail = analyze_v3_frontier_comparison(
        Path(args.manifest),
        Path(args.private_key),
        {"R1": Path(args.r1), "R2": Path(args.r2)},
        adjudication_path=Path(args.adjudication) if args.adjudication else None,
        bootstrap_iterations=args.bootstrap_iterations,
    )
    paths = write_v3_frontier_analysis(summary, queue, detail, Path(args.output_dir))
    print(f"analysis_complete={str(summary['analysis_complete']).lower()}")
    print(f"freeze_ready={str(summary['freeze_ready']).lower()}")
    print(f"Summary: {paths['summary']}")
    if summary["unresolved_adjudication_count"]:
        print(f"Adjudication app: {paths['adjudication_app']}")


if __name__ == "__main__":
    main()
