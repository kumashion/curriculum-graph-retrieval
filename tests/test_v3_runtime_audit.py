from copy import deepcopy

from experiments.audit_v3_runtime import summarize_runtime_records


def _record(index: int) -> dict:
    dialogue = f"A: hello {index}\nB: hi {index}"
    return {
        "generated_at": f"2026-07-12T00:00:{index:02d}+00:00",
        "profile": "P",
        "scenario": "S",
        "condition": "C",
        "index": index,
        "prompt_sha256": "same-prompt",
        "dialogue": dialogue,
        "generation": {
            "response_id": f"response-{index}",
            "response_model": "model",
            "system_fingerprint": "fingerprint",
            "finish_reason": "stop",
            "attempt_count": 1,
            "total_call_elapsed_seconds": 10.0 + index,
            "retry_counts": {
                "content_contract": 0,
                "finish_reason_length": 0,
                "finish_reason_other": 0,
                "empty_content": 0,
                "provider_or_timeout": 0,
            },
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 100 + index,
                "prompt_cache_hit_tokens": 16,
                "prompt_cache_miss_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 16},
                "completion_tokens_details": {"reasoning_tokens": 80 + index},
            },
        },
    }


def test_runtime_audit_accepts_cached_prompts_with_unique_outputs():
    summary = summarize_runtime_records([_record(index) for index in range(8)])

    assert summary["status"] == "passed"
    assert summary["record_count"] == 8
    assert summary["max_records_per_prompt_hash"] == 8
    assert summary["within_prompt_exact_duplicate_excess_count"] == 0
    assert summary["cache_accounting_failure_count"] == 0
    assert len(summary["chronological_quartiles"]) == 4


def test_runtime_audit_rejects_duplicate_dialogue_and_bad_cache_accounting():
    records = [_record(index) for index in range(4)]
    duplicate = deepcopy(records[0])
    duplicate["index"] = 4
    duplicate["generated_at"] = "2026-07-12T00:00:04+00:00"
    duplicate["generation"]["response_id"] = "response-4"
    duplicate["generation"]["usage"]["prompt_cache_miss_tokens"] = 5
    records.append(duplicate)

    summary = summarize_runtime_records(records)

    assert summary["status"] == "failed"
    assert summary["exact_dialogue_duplicates"]["duplicate_excess_count"] == 1
    assert summary["within_prompt_exact_duplicate_excess_count"] == 1
    assert summary["cache_accounting_failure_count"] == 1
