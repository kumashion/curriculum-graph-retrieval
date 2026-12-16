import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest
from openai import AuthenticationError, RateLimitError

import generation.generate as generate_module
from generation.generate import (
    GeneratorAttemptsExhausted,
    NonRetryableGeneratorError,
    call_generator,
    generation_request,
    normalize_generation_config,
)
from generation.prompts_v3 import validate_v3_dialogue_content


MESSAGES = [{"role": "user", "content": "Write a dialogue."}]


def response(
    content: str,
    *,
    finish_reason: str = "stop",
    reasoning_content: str | None = None,
):
    message = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        model_extra={},
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        model="response-model",
        id="response-id",
        system_fingerprint="system-fingerprint",
        usage={"prompt_tokens": 11, "completion_tokens": 22},
    )


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


def install_client(monkeypatch, responses):
    completions = FakeCompletions(responses)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
    )
    monkeypatch.setattr(
        generate_module,
        "api_client",
        lambda: (client, "configured-model", "https://provider.example/v1"),
    )
    return completions


def api_status_error(error_type, status: int, message: str):
    request = httpx.Request(
        "POST", "https://provider.example/v1/chat/completions"
    )
    response_value = httpx.Response(status, request=request)
    return error_type(
        message,
        response=response_value,
        body={"error": {"message": message}},
    )


def test_generation_defaults_and_thinking_request_are_explicit():
    defaults = normalize_generation_config()
    assert defaults["max_tokens"] == 8192
    assert defaults["timeout_seconds"] == 300
    assert defaults["max_attempts"] == 5

    request = generation_request(
        "model",
        MESSAGES,
        {
            "thinking": "enabled",
            "reasoning_effort": "high",
            "temperature": None,
            "top_p": None,
        },
    )
    assert request["extra_body"] == {"thinking": {"type": "enabled"}}
    assert request["reasoning_effort"] == "high"
    assert "temperature" not in request
    assert "top_p" not in request


def test_thinking_call_records_reasoning_hash_without_raw_text(monkeypatch):
    reasoning = "private reasoning that must not be persisted"
    completions = install_client(
        monkeypatch,
        [response("A: Hello.\nB: Hi.", reasoning_content=reasoning)],
    )

    dialogue, metadata = call_generator(
        MESSAGES,
        {"thinking": "enabled", "max_attempts": 1},
        expected_model_name="configured-model",
        expected_base_url="https://provider.example/v1",
    )

    assert dialogue == "A: Hello.\nB: Hi."
    assert len(completions.calls) == 1
    assert "temperature" not in completions.calls[0]
    assert "top_p" not in completions.calls[0]
    assert metadata["thinking"] == "enabled"
    assert metadata["reasoning_effort"] == "high"
    assert metadata["system_fingerprint"] == "system-fingerprint"
    assert metadata["finish_reason"] == "stop"
    assert metadata["usage"] == {"prompt_tokens": 11, "completion_tokens": 22}
    assert metadata["attempt_count"] == 1
    assert metadata["reasoning_present"] is True
    assert metadata["reasoning_length"] == len(reasoning)
    assert metadata["reasoning_sha256"] == hashlib.sha256(
        reasoning.encode("utf-8")
    ).hexdigest()
    assert reasoning not in json.dumps(metadata)


def test_nonthinking_call_sends_sampling_controls(monkeypatch):
    completions = install_client(monkeypatch, [response("A: Hello.\nB: Hi.")])

    _, metadata = call_generator(
        MESSAGES,
        {
            "thinking": "disabled",
            "temperature": 0.25,
            "top_p": 0.8,
            "max_attempts": 1,
        },
    )

    request = completions.calls[0]
    assert request["temperature"] == 0.25
    assert request["top_p"] == 0.8
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "reasoning_effort" not in request
    assert metadata["thinking"] == "disabled"
    assert metadata["reasoning_effort"] is None
    assert metadata["reasoning_present"] is False
    assert metadata["reasoning_length"] == 0
    assert metadata["reasoning_sha256"] is None


def test_empty_and_nonstop_responses_retry_until_valid(monkeypatch):
    completions = install_client(
        monkeypatch,
        [
            response(""),
            response("partial", finish_reason="length"),
            response("A: Complete.\nB: Done."),
        ],
    )
    sleeps = []
    monkeypatch.setattr(generate_module.time, "sleep", sleeps.append)

    dialogue, metadata = call_generator(
        MESSAGES,
        {"thinking": "disabled", "max_attempts": 3},
    )

    assert dialogue == "A: Complete.\nB: Done."
    assert len(completions.calls) == 3
    assert sleeps == [2, 4]
    assert metadata["attempt_count"] == 3
    assert metadata["retry_counts"] == {
        "content_contract": 0,
        "finish_reason_length": 1,
        "finish_reason_other": 0,
        "empty_content": 1,
        "provider_or_timeout": 0,
    }


def test_invalid_responses_hard_fail_after_attempt_budget(monkeypatch):
    completions = install_client(
        monkeypatch,
        [response(""), response("partial", finish_reason="length")],
    )
    monkeypatch.setattr(generate_module.time, "sleep", lambda _: None)

    with pytest.raises(
        GeneratorAttemptsExhausted, match="failed after 2 attempts"
    ) as captured:
        call_generator(
            MESSAGES,
            {"thinking": "enabled", "max_attempts": 2},
        )

    assert len(completions.calls) == 2
    assert captured.value.retry_counts == {
        "content_contract": 0,
        "finish_reason_length": 1,
        "finish_reason_other": 0,
        "empty_content": 1,
        "provider_or_timeout": 0,
    }
    assert "partial" not in str(captured.value)


def test_authentication_error_is_sanitized_and_never_retried(monkeypatch):
    provider_message = "invalid API key sk-secret-fragment"
    completions = install_client(
        monkeypatch,
        [api_status_error(AuthenticationError, 401, provider_message)],
    )
    sleeps = []
    monkeypatch.setattr(generate_module.time, "sleep", sleeps.append)

    with pytest.raises(NonRetryableGeneratorError) as captured:
        call_generator(
            MESSAGES,
            {"thinking": "enabled", "max_attempts": 5},
        )

    assert len(completions.calls) == 1
    assert sleeps == []
    assert captured.value.root_error_type == "AuthenticationError"
    assert captured.value.status == 401
    assert str(captured.value) == "type=AuthenticationError status=401"
    assert provider_message not in str(captured.value)


def test_rate_limit_error_remains_retryable(monkeypatch):
    completions = install_client(
        monkeypatch,
        [
            api_status_error(RateLimitError, 429, "temporarily rate limited"),
            response("A: Complete.\nB: Done."),
        ],
    )
    sleeps = []
    monkeypatch.setattr(generate_module.time, "sleep", sleeps.append)

    dialogue, metadata = call_generator(
        MESSAGES,
        {"thinking": "disabled", "max_attempts": 2},
    )

    assert dialogue == "A: Complete.\nB: Done."
    assert len(completions.calls) == 2
    assert sleeps == [2]
    assert metadata["attempt_count"] == 2
    assert metadata["retry_counts"]["provider_or_timeout"] == 1


def test_content_validator_retries_bad_structure_and_records_monotonic_timing(
    monkeypatch,
):
    invalid = "\n".join(
        f"{'A' if index % 2 == 0 else 'B'}: I'm turn {index + 1}."
        for index in range(11)
    )
    valid = "\n".join(
        f"{'A' if index % 2 == 0 else 'B'}: I'm turn {index + 1}."
        for index in range(12)
    )
    completions = install_client(
        monkeypatch,
        [
            response(invalid, reasoning_content="discarded private reasoning"),
            response(valid, reasoning_content="kept private reasoning"),
        ],
    )
    ticks = iter((10.0, 11.0, 13.0, 20.0, 25.0, 30.0))
    monkeypatch.setattr(generate_module.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(generate_module.time, "sleep", lambda _: None)

    dialogue, metadata = call_generator(
        MESSAGES,
        {"thinking": "enabled", "max_attempts": 2},
        content_validator=validate_v3_dialogue_content,
    )

    assert dialogue == valid
    assert dialogue != invalid
    assert len(completions.calls) == 2
    assert metadata["attempt_count"] == 2
    assert metadata["content_validation_failures"] == 1
    assert metadata["retry_counts"]["content_contract"] == 1
    assert metadata["final_request_elapsed_seconds"] == 5.0
    assert metadata["total_call_elapsed_seconds"] == 20.0
    serialized = json.dumps(metadata)
    assert "discarded private reasoning" not in serialized
    assert "kept private reasoning" not in serialized


def test_content_contract_exhaustion_reports_only_sanitized_counts(monkeypatch):
    secret_output = "invalid output containing private-response-fragment"
    completions = install_client(
        monkeypatch,
        [response(secret_output, reasoning_content="private reasoning") for _ in range(5)],
    )
    monkeypatch.setattr(generate_module.time, "sleep", lambda _: None)

    with pytest.raises(GeneratorAttemptsExhausted) as captured:
        call_generator(
            MESSAGES,
            {"thinking": "enabled", "max_attempts": 5},
            content_validator=lambda _content: False,
        )

    assert len(completions.calls) == 5
    assert captured.value.retry_counts == {
        "content_contract": 5,
        "finish_reason_length": 0,
        "finish_reason_other": 0,
        "empty_content": 0,
        "provider_or_timeout": 0,
    }
    assert secret_output not in str(captured.value)
    assert "private reasoning" not in str(captured.value)
