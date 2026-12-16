"""Automatic metrics for learner-specific frontier targeting.

The hit-based metrics operate on the boolean maps already emitted by
``eval.coverage``.  A hit map must contain every target in its denominator,
including targets whose value is ``False``; it must not contain hits only.

The selection audit is also a pure calculation.  Callers should pass a
complete ``target -> prerequisite ids`` mapping when prerequisites live
outside the serialized lesson payload.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


CEFR_ORDER = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}


def merge_hit_maps(*hit_maps: Mapping[str, bool]) -> dict[str, bool]:
    """Merge coverage hit maps, treating duplicate ids as a logical OR."""

    merged: dict[str, bool] = {}
    for hit_map in hit_maps:
        for node_id, hit in hit_map.items():
            merged[node_id] = merged.get(node_id, False) or bool(hit)
    return merged


def coverage_hit_map(coverage_result: Mapping[str, Any]) -> dict[str, bool]:
    """Flatten the lexical and grammatical hit maps from ``coverage()``."""

    lexical = coverage_result.get("lex_hits") or {}
    grammatical = coverage_result.get("gram_hits") or {}
    return merge_hit_maps(lexical, grammatical)


def _hit_count(hits: Mapping[str, bool]) -> int:
    return sum(bool(hit) for hit in hits.values())


def intended_frontier_recall(intended_hits: Mapping[str, bool]) -> float:
    """Return the fraction of intended frontier targets realized at least once.

    Empty target sets return ``0.0``, matching the convention in
    :func:`eval.coverage.coverage`.
    """

    return _hit_count(intended_hits) / len(intended_hits) if intended_hits else 0.0


def counterfactual_selectivity(
    intended_hits: Mapping[str, bool],
    counterfactual_hits: Mapping[str, bool],
    *,
    intended_cefr: str | None = None,
    counterfactual_cefr: str | None = None,
) -> float:
    """Return own-lesson recall minus a same-CEFR other-lesson recall.

    Supplying both CEFR labels enforces the same-level comparison.  The maps
    should be produced by scoring the *same output* against the intended and
    counterfactual lessons respectively.
    """

    if (
        intended_cefr is not None
        and counterfactual_cefr is not None
        and intended_cefr != counterfactual_cefr
    ):
        raise ValueError("counterfactual lesson must have the same CEFR level")
    return intended_frontier_recall(intended_hits) - intended_frontier_recall(
        counterfactual_hits
    )


def same_cefr_counterfactual_selectivity(
    intended_hits: Mapping[str, bool],
    counterfactual_hits: Mapping[str, bool],
    intended_cefr: str,
    counterfactual_cefr: str,
) -> float:
    """CEFR-enforcing form of :func:`counterfactual_selectivity`."""

    return counterfactual_selectivity(
        intended_hits,
        counterfactual_hits,
        intended_cefr=intended_cefr,
        counterfactual_cefr=counterfactual_cefr,
    )


def distinct_frontier_dose_per_100_content_tokens(
    intended_hits: Mapping[str, bool], total_content_tokens: int
) -> float:
    """Return distinct intended frontier hits per 100 content tokens."""

    if total_content_tokens < 0:
        raise ValueError("total_content_tokens must be non-negative")
    if total_content_tokens == 0:
        return 0.0
    return 100.0 * _hit_count(intended_hits) / total_content_tokens


def personalization_metrics(
    intended_hits: Mapping[str, bool],
    counterfactual_hits: Mapping[str, bool],
    total_content_tokens: int,
    *,
    intended_cefr: str | None = None,
    counterfactual_cefr: str | None = None,
) -> dict[str, float | int]:
    """Summarize recall, same-level selectivity, and target dose."""

    own_recall = intended_frontier_recall(intended_hits)
    other_recall = intended_frontier_recall(counterfactual_hits)
    selectivity = counterfactual_selectivity(
        intended_hits,
        counterfactual_hits,
        intended_cefr=intended_cefr,
        counterfactual_cefr=counterfactual_cefr,
    )
    dose = distinct_frontier_dose_per_100_content_tokens(
        intended_hits, total_content_tokens
    )
    return {
        "intended_frontier_hit_count": _hit_count(intended_hits),
        "intended_frontier_target_count": len(intended_hits),
        "intended_frontier_recall": own_recall,
        "counterfactual_frontier_hit_count": _hit_count(counterfactual_hits),
        "counterfactual_frontier_target_count": len(counterfactual_hits),
        "counterfactual_frontier_recall": other_recall,
        "same_cefr_counterfactual_selectivity": selectivity,
        "distinct_frontier_dose_per_100_content_tokens": dose,
        "total_content_tokens": total_content_tokens,
    }


def prerequisite_map_from_relations(
    relations: Iterable[Mapping[str, Any]],
) -> dict[str, tuple[str, ...]]:
    """Build ``target -> prerequisites`` from lesson prerequisite relations."""

    prerequisites: dict[str, set[str]] = {}
    for relation in relations:
        if relation.get("rel") != "prerequisite":
            continue
        source = relation.get("source")
        target = relation.get("target")
        if isinstance(source, str) and isinstance(target, str):
            prerequisites.setdefault(source, set()).add(target)
    return {
        node_id: tuple(sorted(node_prerequisites))
        for node_id, node_prerequisites in prerequisites.items()
    }


def _is_level_eligible(node: Mapping[str, Any], target_cefr: str) -> bool:
    cefr = node.get("cefr")
    if node.get("kind") == "grammatical" and cefr is None:
        return True
    if not isinstance(cefr, str) or cefr not in CEFR_ORDER:
        return False
    return CEFR_ORDER[cefr] <= CEFR_ORDER[target_cefr]


def lesson_selection_audit(
    lesson: Mapping[str, Any],
    beliefs: Mapping[str, float],
    target_cefr: str,
    prerequisites_by_target: Mapping[str, Iterable[str]] | None = None,
    *,
    theta_low: float = 0.15,
    theta_high: float = 0.65,
    theta_mastered: float = 0.7,
) -> dict[str, Any]:
    """Audit whether selected lesson targets fit the learner frontier.

    ``overchallenge`` means that at least one difficulty guardrail fails: the
    target is above the learner's level, its belief is below the learnable
    band, or one of its prerequisites is not mastered.  A belief above the
    band is reported as underchallenge, not overchallenge.

    If ``prerequisites_by_target`` is omitted, prerequisite relations embedded
    in ``lesson`` are used.  Pass a complete mapping when the lesson omits
    graph-external prerequisites.
    """

    if target_cefr not in CEFR_ORDER:
        raise ValueError(f"unknown target CEFR level: {target_cefr}")
    if theta_low > theta_high:
        raise ValueError("theta_low must not exceed theta_high")

    if prerequisites_by_target is None:
        prerequisites_by_target = prerequisite_map_from_relations(
            lesson.get("relations") or []
        )

    target_audits: list[dict[str, Any]] = []
    for node in lesson.get("targets") or []:
        node_id = node["id"]
        belief = float(beliefs.get(node_id, 0.0))
        level_eligible = _is_level_eligible(node, target_cefr)
        belief_in_band = theta_low <= belief <= theta_high
        below_band = belief < theta_low
        above_band = belief > theta_high
        prerequisite_ids = tuple(
            sorted(set(prerequisites_by_target.get(node_id, ())))
        )
        unmet_prerequisites = tuple(
            prerequisite_id
            for prerequisite_id in prerequisite_ids
            if float(beliefs.get(prerequisite_id, 0.0)) < theta_mastered
        )
        prerequisites_satisfied = not unmet_prerequisites
        overchallenge = (
            not level_eligible or below_band or not prerequisites_satisfied
        )
        target_audits.append(
            {
                "id": node_id,
                "cefr": node.get("cefr"),
                "belief": belief,
                "level_eligible": level_eligible,
                "belief_in_learnable_band": belief_in_band,
                "below_learnable_band": below_band,
                "above_learnable_band": above_band,
                "prerequisites": prerequisite_ids,
                "unmet_prerequisites": unmet_prerequisites,
                "prerequisites_satisfied": prerequisites_satisfied,
                "overchallenge": overchallenge,
            }
        )

    target_count = len(target_audits)
    level_eligible_count = sum(
        row["level_eligible"] for row in target_audits
    )
    belief_in_band_count = sum(
        row["belief_in_learnable_band"] for row in target_audits
    )
    prerequisites_satisfied_count = sum(
        row["prerequisites_satisfied"] for row in target_audits
    )
    overchallenge_count = sum(row["overchallenge"] for row in target_audits)
    denominator = target_count or 1

    return {
        "target_count": target_count,
        "level_eligible_count": level_eligible_count,
        "level_eligibility_rate": level_eligible_count / denominator
        if target_count
        else 0.0,
        "belief_learnable_band_count": belief_in_band_count,
        "belief_learnable_band_rate": belief_in_band_count / denominator
        if target_count
        else 0.0,
        "prerequisite_satisfied_count": prerequisites_satisfied_count,
        "prerequisite_satisfaction_rate": prerequisites_satisfied_count / denominator
        if target_count
        else 0.0,
        "overchallenge_count": overchallenge_count,
        "overchallenge_rate": overchallenge_count / denominator if target_count else 0.0,
        "overchallenged_target_ids": [
            row["id"] for row in target_audits if row["overchallenge"]
        ],
        "all_level_eligible": bool(target_count)
        and level_eligible_count == target_count,
        "all_beliefs_in_learnable_band": bool(target_count)
        and belief_in_band_count == target_count,
        "all_prerequisites_satisfied": bool(target_count)
        and prerequisites_satisfied_count == target_count,
        "target_audits": target_audits,
        "thresholds": {
            "theta_low": theta_low,
            "theta_high": theta_high,
            "theta_mastered": theta_mastered,
        },
    }
