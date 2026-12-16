"""Generate the isolated v3 CEFR-only and graph-target experiment arms."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from eval.personalization import lesson_selection_audit
from generation.generate import (
    call_generator,
    evaluate_dialogue,
    git_revision,
    normalize_generation_config,
    sha256_json,
    slug,
)
from generation.prompts_v3 import (
    V3_CONDITIONS,
    V3_OUTPUT_CONTRACT,
    v3_messages_for,
    validate_v3_dialogue_content,
    validate_v3_output_contract,
)
from learner.profiles_v3 import V3_PROFILE_PAIRS, V3_PROFILES, V3_SCENARIOS
from retrieval.frontier_v3 import retrieve_v3_frontier


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "v3"


def v3_profile_pairs() -> tuple[tuple[str, str], ...]:
    """Normalize the public v3 pair contract without accepting ambiguous pairs."""

    raw = V3_PROFILE_PAIRS
    if isinstance(raw, dict):
        pairs = []
        seen: set[str] = set()
        for left, right in raw.items():
            if left in seen:
                continue
            if raw.get(right) != left:
                raise ValueError(f"v3 profile pair mapping is not reciprocal: {left}/{right}")
            pairs.append((left, right))
            seen.update((left, right))
    else:
        pairs = [tuple(value) for value in raw]
    normalized: list[tuple[str, str]] = []
    members: set[str] = set()
    for value in pairs:
        if len(value) != 2:
            raise ValueError(f"v3 profile pair must contain two ids: {value!r}")
        left, right = value
        if (
            not isinstance(left, str)
            or not isinstance(right, str)
            or not left
            or not right
            or left == right
        ):
            raise ValueError(f"invalid v3 profile pair: {value!r}")
        if left in members or right in members:
            raise ValueError(f"v3 profile appears in more than one pair: {value!r}")
        if left not in V3_PROFILES or right not in V3_PROFILES:
            raise ValueError(f"v3 pair references an unknown profile: {value!r}")
        normalized.append((left, right))
        members.update((left, right))
    if members != set(V3_PROFILES):
        raise ValueError("v3 profile pairs must cover every configured profile exactly once")
    return tuple(normalized)


def paired_v3_profile(profile: str) -> str:
    for left, right in v3_profile_pairs():
        if profile == left:
            return right
        if profile == right:
            return left
    raise KeyError(f"unknown v3 profile: {profile}")


def build_v3_lessons(
    profile: str,
    scenario: str,
) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    if profile not in V3_PROFILES:
        raise ValueError(f"unknown v3 profile: {profile}")
    if scenario not in V3_SCENARIOS:
        raise ValueError(f"unknown v3 scenario: {scenario}")
    counterpart = paired_v3_profile(profile)
    intended = retrieve_v3_frontier(profile, scenario, selector="graph")
    counterfactual = retrieve_v3_frontier(counterpart, scenario, selector="graph")
    target_cefr = intended.get("target_cefr")
    if not isinstance(target_cefr, str) or not target_cefr:
        raise ValueError("v3 frontier must expose target_cefr")
    if counterfactual.get("target_cefr") != target_cefr:
        raise ValueError(f"paired v3 profiles {profile}/{counterpart} must share target_cefr")
    return intended, counterfactual, counterpart, target_cefr


def expected_v3_messages(
    profile: str,
    scenario: str,
    condition: str,
    output_contract: dict[str, Any] | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any], dict[str, Any], dict[str, Any] | None, str, str]:
    validate_v3_output_contract(
        V3_OUTPUT_CONTRACT if output_contract is None else output_contract
    )
    intended, counterfactual, counterpart, target_cefr = build_v3_lessons(
        profile, scenario
    )
    messages, visible_lesson = v3_messages_for(
        condition, scenario, target_cefr, intended
    )
    return (
        messages,
        intended,
        counterfactual,
        visible_lesson,
        counterpart,
        target_cefr,
    )


def output_path_v3(
    out_dir: Path, profile: str, scenario: str, condition: str, index: int
) -> Path:
    return out_dir / f"{profile}_{slug(scenario)}_{condition}_{index}.json"


def generate_one_v3(
    *,
    profile: str,
    scenario: str,
    condition: str,
    index: int,
    out_dir: Path = RUNS,
    experiment_id: str = "v3_ad_hoc",
    generation_config: dict[str, Any] | None = None,
    output_contract: dict[str, Any] | None = None,
    run_provenance: dict[str, Any] | None = None,
) -> Path:
    if condition not in V3_CONDITIONS:
        raise ValueError(f"v3 condition must be one of {list(V3_CONDITIONS)}")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("v3 generation index must be a non-negative integer")
    (
        messages,
        intended,
        counterfactual,
        visible_lesson,
        counterpart,
        target_cefr,
    ) = expected_v3_messages(profile, scenario, condition, output_contract)
    output_contract = validate_v3_output_contract(
        V3_OUTPUT_CONTRACT if output_contract is None else output_contract
    )
    generation_config = normalize_generation_config(generation_config)
    prompt_hash = sha256_json(messages)
    current_revision = git_revision()
    expected_model = expected_endpoint = fingerprint = None
    if run_provenance is not None:
        expected_coordinate = {
            "experiment_id": experiment_id,
            "profile": profile,
            "scenario": scenario,
            "condition": condition,
            "index": index,
        }
        if run_provenance.get("coordinate") != expected_coordinate:
            raise RuntimeError("v3 run provenance coordinate does not match generation cell")
        if run_provenance.get("prompt_sha256") != prompt_hash:
            raise RuntimeError("v3 run provenance prompt hash does not match generated messages")
        if normalize_generation_config(run_provenance.get("generation")) != generation_config:
            raise RuntimeError("v3 run provenance generation policy does not match request")
        if run_provenance.get("output_contract") != output_contract:
            raise RuntimeError("v3 run provenance output contract does not match request")
        if run_provenance.get("git_revision") != current_revision:
            raise RuntimeError("Git revision changed before v3 generation")
        expected_model = run_provenance.get("model_name")
        expected_endpoint = run_provenance.get("endpoint")
        if not expected_model or not expected_endpoint:
            raise RuntimeError("v3 run provenance is missing model or endpoint")
        fingerprint = sha256_json(run_provenance)

    dialogue, generation = call_generator(
        messages,
        generation_config,
        expected_model_name=expected_model,
        expected_base_url=expected_endpoint,
        content_validator=partial(
            validate_v3_dialogue_content,
            output_contract=output_contract,
        ),
    )
    metrics = evaluate_dialogue(
        dialogue,
        target_cefr,
        intended,
        counterfactual_lesson=counterfactual,
        visible_lesson=visible_lesson,
    )
    profile_state = V3_PROFILES[profile]
    intended_audit = lesson_selection_audit(
        intended, profile_state["beliefs"], target_cefr
    )
    counterpart_audit = lesson_selection_audit(
        counterfactual, V3_PROFILES[counterpart]["beliefs"], target_cefr
    )
    payload: dict[str, Any] = {
        "schema_version": 4,
        "experiment_id": experiment_id,
        "profile": profile,
        "profile_label": profile_state.get("label", profile),
        "source_profile": profile,
        "counterfactual_profile": counterpart,
        "scenario": scenario,
        "condition": condition,
        "index": index,
        "target_cefr": target_cefr,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_revision": current_revision,
        "generation": generation,
        "output_contract": output_contract,
        "messages": messages,
        "prompt_sha256": prompt_hash,
        "intended_lesson": intended,
        "counterfactual_lesson": counterfactual,
        "visible_lesson": visible_lesson,
        "intended_selection_audit": intended_audit,
        "counterfactual_selection_audit": counterpart_audit,
        "eval_lesson_target_ids": [node["id"] for node in intended["targets"]],
        "dialogue": dialogue,
        "metrics": metrics,
    }
    if run_provenance is not None:
        payload["run_provenance"] = run_provenance
        payload["run_fingerprint"] = fingerprint
    out_dir.mkdir(parents=True, exist_ok=True)
    path = output_path_v3(out_dir, profile, scenario, condition, index)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path
