"""Generate CEFR-only and learner-conditioned dialogues via an OpenAI-compatible API."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIStatusError, OpenAI

from eval.coverage import coverage
from eval.in_level import in_level_counts
from eval.personalization import (
    coverage_hit_map,
    lesson_selection_audit,
    personalization_metrics,
)
from eval.text import normalize_evaluation_text
from generation.prompts import (
    CONDITIONS,
    SCENARIOS,
    cefr_only_messages,
    graph_context_messages,
    profile_messages,
    target_list_messages,
    weakness_summary,
)
from learner.profiles import (
    PROFILE_LABELS,
    PROFILES,
    TARGET,
    WEAK,
    paired_profile,
    resolve_profile,
)
from retrieval.frontier import load_graph, node_payload, retrieve_lesson


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DEFAULT_GENERATION_CONFIG: dict[str, Any] = {
    "thinking": "disabled",
    "reasoning_effort": None,
    "temperature": 0.7,
    "top_p": 1.0,
    "max_tokens": 8192,
    "timeout_seconds": 300,
    "max_attempts": 5,
}

LEGACY_CONDITIONS = {
    "plain": "cefr_only",
    "grounded": "full_kg",
}
RETRYABLE_CLIENT_STATUS_CODES = frozenset({408, 409, 429})
RETRY_CATEGORY_NAMES = (
    "content_contract",
    "finish_reason_length",
    "finish_reason_other",
    "empty_content",
    "provider_or_timeout",
)


class NonRetryableGeneratorError(RuntimeError):
    """A sanitized API failure that cannot succeed by retrying unchanged input."""

    def __init__(self, *, root_error_type: str, status: int) -> None:
        self.root_error_type = root_error_type
        self.status = status
        self.status_code = status
        super().__init__(f"type={root_error_type} status={status}")


class GeneratorAttemptsExhausted(RuntimeError):
    """Sanitized retry exhaustion record with no response or reasoning text."""

    def __init__(self, attempts: int, retry_counts: dict[str, int]) -> None:
        self.attempts = attempts
        self.retry_counts = dict(retry_counts)
        counts = json.dumps(self.retry_counts, sort_keys=True, separators=(",", ":"))
        super().__init__(
            f"generator call failed after {attempts} attempts; retry_counts={counts}"
        )


class _RetryableGeneratorFailure(RuntimeError):
    def __init__(self, category: str) -> None:
        self.category = category
        super().__init__(category)


def _nonretryable_api_status(error: Exception) -> int | None:
    if not isinstance(error, APIStatusError):
        return None
    status = error.status_code
    if 400 <= status < 500 and status not in RETRYABLE_CLIENT_STATUS_CODES:
        return status
    return None


def load_generator_env() -> None:
    load_dotenv(ROOT.parent / ".env", override=False)
    load_dotenv(ROOT / ".env", override=False)


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def normalize_condition(condition: str) -> str:
    return LEGACY_CONDITIONS.get(condition, condition)


def normalize_generation_config(
    generation_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and normalize one injectable generation policy.

    Thinking mode deliberately uses null sampling controls, while non-thinking
    mode explicitly disables provider thinking and supplies temperature/top-p.
    """

    if generation_config is not None and not isinstance(generation_config, dict):
        raise ValueError("generation config must be a mapping")
    supplied = dict(generation_config or {})
    for alias, canonical in (
        ("timeout", "timeout_seconds"),
        ("attempts", "max_attempts"),
    ):
        if alias in supplied:
            if canonical in supplied:
                raise ValueError(
                    f"generation config cannot define both {alias} and {canonical}"
                )
            supplied[canonical] = supplied.pop(alias)
    unknown = sorted(set(supplied) - set(DEFAULT_GENERATION_CONFIG))
    if unknown:
        raise ValueError(f"unknown generation config fields: {unknown}")
    config = {**DEFAULT_GENERATION_CONFIG, **supplied}

    thinking = config["thinking"]
    if isinstance(thinking, bool):
        thinking = "enabled" if thinking else "disabled"
    if thinking not in {"enabled", "disabled"}:
        raise ValueError("generation.thinking must be 'enabled' or 'disabled'")
    config["thinking"] = thinking

    if thinking == "enabled":
        if "reasoning_effort" not in supplied:
            config["reasoning_effort"] = "high"
        if "temperature" not in supplied:
            config["temperature"] = None
        if "top_p" not in supplied:
            config["top_p"] = None
        if config["reasoning_effort"] != "high":
            raise ValueError("thinking mode requires reasoning_effort: high")
        if config["temperature"] is not None or config["top_p"] is not None:
            raise ValueError("thinking mode requires temperature and top_p to be null")
    else:
        if config["reasoning_effort"] is not None:
            raise ValueError("non-thinking mode requires reasoning_effort to be null")

    for field in ("timeout_seconds",):
        value = config[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"generation.{field} must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError(f"generation.{field} must be finite")
    if float(config["timeout_seconds"]) <= 0:
        raise ValueError("generation.timeout_seconds must be positive")

    if thinking == "disabled":
        for field in ("temperature", "top_p"):
            value = config[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"generation.{field} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"generation.{field} must be finite")
        if float(config["temperature"]) < 0:
            raise ValueError("generation.temperature must be non-negative")
        if not 0 <= float(config["top_p"]) <= 1:
            raise ValueError("generation.top_p must be between 0 and 1")

    for field in ("max_tokens", "max_attempts"):
        value = config[field]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"generation.{field} must be a positive integer")
    return config


def generation_request(
    model: str,
    messages: list[dict[str, str]],
    generation_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build request arguments while keeping thinking and sampling exclusive."""

    config = normalize_generation_config(generation_config)
    request: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": config["max_tokens"],
        "timeout": config["timeout_seconds"],
    }
    if config["thinking"] == "enabled":
        request["extra_body"] = {"thinking": {"type": "enabled"}}
        request["reasoning_effort"] = "high"
    else:
        request["extra_body"] = {"thinking": {"type": "disabled"}}
        request["temperature"] = config["temperature"]
        request["top_p"] = config["top_p"]
    return request


def api_client() -> tuple[OpenAI, str, str]:
    load_generator_env()
    missing = [
        name
        for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "GENERATOR_MODEL")
        if not os.environ.get(name)
    ]
    if missing:
        raise RuntimeError(
            "missing generator environment variables: "
            + ", ".join(missing)
            + ". Generation reads secrets from env only."
        )
    return (
        OpenAI(
            base_url=os.environ["OPENAI_BASE_URL"],
            api_key=os.environ["OPENAI_API_KEY"],
            max_retries=0,
        ),
        os.environ["GENERATOR_MODEL"],
        os.environ["OPENAI_BASE_URL"],
    )


def build_lesson(profile: str, scenario: str | None = None) -> tuple[dict[str, Any], str, str]:
    code = resolve_profile(profile)
    graph = load_graph()
    lesson = retrieve_lesson(
        graph,
        PROFILES[code],
        TARGET[code],
        WEAK[code],
        scenario=scenario,
    )
    return lesson, code, TARGET[code]


def build_experimental_lessons(
    profile: str,
    scenario: str,
) -> tuple[dict[str, Any], dict[str, Any], str, str, str]:
    intended, code, target_cefr = build_lesson(profile, scenario)
    counter_code = paired_profile(code)
    if TARGET[counter_code] != target_cefr:
        raise ValueError(f"counterfactual pair {code}/{counter_code} must share a CEFR ceiling")
    counterfactual, _, _ = build_lesson(counter_code, scenario)
    return intended, counterfactual, code, counter_code, target_cefr


def weak_node_payload(profile: str) -> list[dict[str, Any]]:
    code = resolve_profile(profile)
    graph = load_graph()
    present = [node_id for node_id in WEAK[code] if node_id in graph]
    return node_payload(graph, present)


def messages_for(
    condition: str,
    scenario: str,
    target_cefr: str,
    intended_lesson: dict[str, Any],
    counterfactual_lesson: dict[str, Any],
    profile_weak_nodes: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], dict[str, Any] | None]:
    condition = normalize_condition(condition)
    if condition == "cefr_only":
        return cefr_only_messages(scenario, target_cefr), None
    if condition == "profile_prompt":
        return (
            profile_messages(scenario, target_cefr, weakness_summary(profile_weak_nodes)),
            None,
        )
    if condition == "target_list":
        return target_list_messages(scenario, target_cefr, intended_lesson), intended_lesson
    if condition == "full_kg":
        return graph_context_messages(scenario, target_cefr, intended_lesson), intended_lesson
    if condition == "wrong_profile":
        return (
            graph_context_messages(scenario, target_cefr, counterfactual_lesson),
            counterfactual_lesson,
        )
    raise ValueError(f"unknown condition: {condition}")


def _message_value(message: Any, field: str) -> Any:
    if isinstance(message, dict):
        return message.get(field)
    value = getattr(message, field, None)
    if value is not None:
        return value
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        return extra.get(field)
    return None


def _reasoning_summary(message: Any) -> tuple[bool, int, str | None]:
    value = _message_value(message, "reasoning_content")
    if value is None:
        value = _message_value(message, "reasoning")
    if value is None:
        return False, 0, None
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    if not text.strip():
        return False, 0, None
    return True, len(text), hashlib.sha256(text.encode("utf-8")).hexdigest()


def _usage_payload(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if isinstance(usage, dict):
        return dict(usage)
    return None


def call_generator(
    messages: list[dict[str, str]],
    generation_config: dict[str, Any] | None = None,
    *,
    expected_model_name: str | None = None,
    expected_base_url: str | None = None,
    content_validator: Callable[[str], bool] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Call the generator, retrying provider and optional content failures.

    A content validator observes the raw response and returns ``True`` only
    when it satisfies the caller's contract. Rejected content is discarded;
    neither it nor its reasoning body is included in returned metadata.
    """

    call_started = time.monotonic()
    config = normalize_generation_config(generation_config)
    client, model, base_url = api_client()
    if expected_model_name is not None and model != expected_model_name:
        raise RuntimeError(
            f"generator model changed before request: {expected_model_name!r} -> {model!r}"
        )
    if expected_base_url is not None and base_url != expected_base_url:
        raise RuntimeError("generator endpoint changed before request")

    retry_counts = {category: 0 for category in RETRY_CATEGORY_NAMES}
    for attempt in range(1, int(config["max_attempts"]) + 1):
        request_started = time.monotonic()
        try:
            response = client.chat.completions.create(
                **generation_request(model, messages, config)
            )
            request_elapsed = time.monotonic() - request_started
            choices = getattr(response, "choices", None)
            if not choices:
                raise _RetryableGeneratorFailure("provider_or_timeout")
            choice = choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason != "stop":
                raise _RetryableGeneratorFailure(
                    "finish_reason_length"
                    if finish_reason == "length"
                    else "finish_reason_other"
                )
            message = getattr(choice, "message", None)
            content = _message_value(message, "content")
            if not isinstance(content, str) or not content.strip():
                raise _RetryableGeneratorFailure("empty_content")
        except NonRetryableGeneratorError:
            raise
        except Exception as error:
            nonretryable_status = _nonretryable_api_status(error)
            if nonretryable_status is not None:
                raise NonRetryableGeneratorError(
                    root_error_type=type(error).__name__,
                    status=nonretryable_status,
                ) from None
            category = (
                error.category
                if isinstance(error, _RetryableGeneratorFailure)
                else "provider_or_timeout"
            )
            retry_counts[category] += 1
            if attempt < int(config["max_attempts"]):
                time.sleep(min(60, 2**attempt))
            continue

        if content_validator is not None and content_validator(content) is not True:
            retry_counts["content_contract"] += 1
            if attempt < int(config["max_attempts"]):
                time.sleep(min(60, 2**attempt))
            continue

        reasoning_present, reasoning_length, reasoning_sha256 = _reasoning_summary(
            message
        )
        metadata = {
            "model_name": model,
            "response_model": getattr(response, "model", None),
            "response_id": getattr(response, "id", None),
            "base_url": base_url,
            "thinking": config["thinking"],
            "reasoning_effort": config["reasoning_effort"],
            "temperature": config["temperature"],
            "top_p": config["top_p"],
            "max_tokens": config["max_tokens"],
            "timeout_seconds": config["timeout_seconds"],
            "max_attempts": config["max_attempts"],
            "attempt_count": attempt,
            "content_validation_failures": retry_counts["content_contract"],
            "retry_counts": dict(retry_counts),
            "final_request_elapsed_seconds": request_elapsed,
            "total_call_elapsed_seconds": time.monotonic() - call_started,
            "system_fingerprint": getattr(response, "system_fingerprint", None),
            "finish_reason": finish_reason,
            "usage": _usage_payload(getattr(response, "usage", None)),
            "reasoning_present": reasoning_present,
            "reasoning_length": reasoning_length,
            "reasoning_sha256": reasoning_sha256,
        }
        # Preserve the legacy trimming behavior for callers without a raw
        # content contract. Contract-validating callers retain the exact text
        # that was validated and persist no rewritten variant.
        return content if content_validator is not None else content.strip(), metadata

    raise GeneratorAttemptsExhausted(
        int(config["max_attempts"]), retry_counts
    ) from None


def _prefixed_coverage(prefix: str, text: str, lesson: dict[str, Any]) -> dict[str, Any]:
    result = coverage(text, lesson)
    return {f"{prefix}_{key}": value for key, value in result.items()}


def evaluate_dialogue(
    text: str,
    target_cefr: str,
    intended_lesson: dict[str, Any],
    counterfactual_lesson: dict[str, Any] | None = None,
    visible_lesson: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate guardrails and explicitly named frontier diagnostics.

    Hidden-target coverage is retained only under the ``intended_*`` prefix; it
    must not be interpreted as a fair target-compliance comparison for
    CEFR-only output.
    """

    evaluation_text = normalize_evaluation_text(text)
    metrics = in_level_counts(evaluation_text, target_cefr)
    intended = coverage(evaluation_text, intended_lesson)
    metrics.update({f"intended_{key}": value for key, value in intended.items()})
    # Compatibility fields for old consumers. New analyses use explicit names.
    metrics["lex_cov"] = intended["lex_cov"]
    metrics["gram_cov"] = intended["gram_cov"]
    if counterfactual_lesson is not None:
        counterfactual = coverage(evaluation_text, counterfactual_lesson)
        metrics.update(
            {f"counterfactual_{key}": value for key, value in counterfactual.items()}
        )
        metrics.update(
            personalization_metrics(
                coverage_hit_map(intended),
                coverage_hit_map(counterfactual),
                int(metrics["total_content"]),
                intended_cefr=target_cefr,
                counterfactual_cefr=target_cefr,
            )
        )
    if visible_lesson is not None:
        metrics.update(
            _prefixed_coverage("visible", evaluation_text, visible_lesson)
        )
    return metrics


def output_path(out_dir: Path, profile: str, scenario: str, condition: str, index: int) -> Path:
    return out_dir / f"{profile}_{slug(scenario)}_{normalize_condition(condition)}_{index}.json"


def generate_one(
    profile: str,
    scenario: str,
    condition: str,
    index: int,
    out_dir: Path = RUNS,
    evaluate: bool = False,
    experiment_id: str = "ad_hoc",
    generation_config: dict[str, Any] | None = None,
    run_provenance: dict[str, Any] | None = None,
) -> Path:
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    condition = normalize_condition(condition)
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")

    intended, counterfactual, code, counter_code, target_cefr = build_experimental_lessons(
        profile, scenario
    )
    weak_nodes = weak_node_payload(code)
    messages, visible_lesson = messages_for(
        condition,
        scenario,
        target_cefr,
        intended,
        counterfactual,
        weak_nodes,
    )
    generation_config = normalize_generation_config(generation_config)
    prompt_sha256 = sha256_json(messages)
    expected_model_name = None
    expected_base_url = None
    current_git_revision = git_revision()
    run_fingerprint = None
    if run_provenance is not None:
        coordinate = run_provenance.get("coordinate") or {}
        expected_coordinate = {
            "experiment_id": experiment_id,
            "profile": code,
            "scenario": scenario,
            "condition": condition,
            "index": index,
        }
        if coordinate != expected_coordinate:
            raise RuntimeError("run provenance coordinate does not match generation cell")
        if run_provenance.get("prompt_sha256") != prompt_sha256:
            raise RuntimeError("run provenance prompt hash does not match generated messages")
        if normalize_generation_config(run_provenance.get("generation")) != generation_config:
            raise RuntimeError("run provenance generation policy does not match request")
        if run_provenance.get("git_revision") != current_git_revision:
            raise RuntimeError("git revision changed before generation")
        expected_model_name = run_provenance.get("model_name")
        expected_base_url = run_provenance.get("endpoint")
        if not expected_model_name or not expected_base_url:
            raise RuntimeError("run provenance is missing model or endpoint")
        run_fingerprint = sha256_json(run_provenance)

    dialogue, model_metadata = call_generator(
        messages,
        generation_config,
        expected_model_name=expected_model_name,
        expected_base_url=expected_base_url,
    )
    metrics = (
        evaluate_dialogue(
            dialogue,
            target_cefr,
            intended,
            counterfactual_lesson=counterfactual,
            visible_lesson=visible_lesson,
        )
        if evaluate
        else None
    )

    source_profile = counter_code if condition == "wrong_profile" else code
    intended_selection_audit = lesson_selection_audit(
        intended,
        PROFILES[code],
        target_cefr,
    )
    counterfactual_selection_audit = lesson_selection_audit(
        counterfactual,
        PROFILES[counter_code],
        target_cefr,
    )
    payload = {
        "schema_version": 2,
        "experiment_id": experiment_id,
        "profile": code,
        "profile_label": PROFILE_LABELS[code],
        "source_profile": source_profile,
        "counterfactual_profile": counter_code,
        "scenario": scenario,
        "condition": condition,
        "index": index,
        "target_cefr": target_cefr,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_revision": current_git_revision,
        "generation": model_metadata,
        "messages": messages,
        "prompt_sha256": prompt_sha256,
        "intended_lesson": intended,
        "counterfactual_lesson": counterfactual,
        "visible_lesson": visible_lesson,
        "intended_selection_audit": intended_selection_audit,
        "counterfactual_selection_audit": counterfactual_selection_audit,
        "eval_lesson_target_ids": [node["id"] for node in intended["targets"]],
        "dialogue": dialogue,
        "metrics": metrics,
    }
    if run_provenance is not None:
        payload["run_provenance"] = run_provenance
        payload["run_fingerprint"] = run_fingerprint
    out_dir.mkdir(parents=True, exist_ok=True)
    path = output_path(out_dir, code, scenario, condition, index)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True, choices=sorted(PROFILE_LABELS))
    parser.add_argument("--scenario", required=True, choices=SCENARIOS)
    parser.add_argument(
        "--condition",
        required=True,
        choices=CONDITIONS + ["plain", "grounded", "both", "all"],
    )
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--out-dir", default=str(RUNS))
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    if args.condition == "both":
        conditions = ["cefr_only", "full_kg"]
    elif args.condition == "all":
        conditions = CONDITIONS
    else:
        conditions = [normalize_condition(args.condition)]
    paths = [
        generate_one(
            profile=args.profile,
            scenario=args.scenario,
            condition=condition,
            index=args.index,
            out_dir=Path(args.out_dir),
            evaluate=args.evaluate,
            experiment_id="ad_hoc_cli",
        )
        for condition in conditions
    ]
    print(json.dumps([str(path) for path in paths], indent=2))


if __name__ == "__main__":
    main()
