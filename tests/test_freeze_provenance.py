import json

import pytest

import experiments.freeze as freeze_module
from experiments.analyze import (
    ANALYSIS_SOURCE_FILES,
    analysis_git_revision,
    analysis_source_sha256s,
    protocol_registry,
)
from experiments.freeze import (
    FULL_HUMAN_CROSSCHECK_FILES,
    OPTIONAL_RESULT_FILES,
    REQUIRED_RESULT_FILES,
    SOURCE_SNAPSHOT_FILES,
    validate_analysis_protocol,
    validate_current_generation_environment,
)
from experiments.run import HASHED_INPUTS


def test_freeze_allows_later_revision_but_rejects_generation_source_mismatch(
    monkeypatch,
):
    revision = "a" * 40
    source_hashes = {"generation/generate.py": "b" * 64}
    metadata = {
        "git_revision": revision,
        "source_sha256": source_hashes,
    }
    monkeypatch.setattr(freeze_module, "git_revision", lambda: revision)
    monkeypatch.setattr(freeze_module, "source_sha256s", lambda: source_hashes)
    validate_current_generation_environment(metadata)

    monkeypatch.setattr(freeze_module, "git_revision", lambda: "c" * 40)
    validate_current_generation_environment(metadata)

    monkeypatch.setattr(
        freeze_module,
        "source_sha256s",
        lambda: {"generation/generate.py": "d" * 64},
    )
    with pytest.raises(ValueError, match="source hashes differ"):
        validate_current_generation_environment(metadata)


def test_freeze_requires_readable_current_git_revision(monkeypatch):
    monkeypatch.setattr(freeze_module, "git_revision", lambda: "")
    monkeypatch.setattr(
        freeze_module,
        "source_sha256s",
        lambda: {"generation/generate.py": "b" * 64},
    )

    with pytest.raises(
        RuntimeError,
        match="cannot determine freeze-time Git revision",
    ):
        validate_current_generation_environment(
            {"source_sha256": {"generation/generate.py": "b" * 64}}
        )


def test_analysis_protocol_records_and_freeze_checks_revision_and_sources(
    tmp_path, monkeypatch
):
    protocol = protocol_registry()
    assert protocol["analysis_git_revision"] == analysis_git_revision()
    assert protocol["analysis_source_sha256"] == analysis_source_sha256s()
    assert set(protocol["analysis_source_sha256"]) == set(ANALYSIS_SOURCE_FILES)
    path = tmp_path / "analysis_protocol.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    validate_analysis_protocol(tmp_path)

    monkeypatch.setattr(
        freeze_module,
        "analysis_source_sha256s",
        lambda: {"experiments/analyze.py": "0" * 64},
    )
    with pytest.raises(ValueError, match="analysis source hashes differ"):
        validate_analysis_protocol(tmp_path)


def test_freeze_copy_contract_includes_protocol_and_provenance_sources():
    assert "analysis_protocol.json" in REQUIRED_RESULT_FILES
    assert "analysis_protocol.json" not in OPTIONAL_RESULT_FILES
    assert set(FULL_HUMAN_CROSSCHECK_FILES) == {
        "human_outcomes.csv",
        "confirmatory_comparisons.csv",
    }
    assert "experiments/freeze.py" in SOURCE_SNAPSHOT_FILES
    assert "experiments/audit_retrieval.py" in SOURCE_SNAPSHOT_FILES
    assert "eval/text.py" in HASHED_INPUTS
    assert "paper_output/ANNOTATION_CALIBRATION_LOG.md" in SOURCE_SNAPSHOT_FILES
    assert "paper_output/human_guardrail_role_lock.json" in SOURCE_SNAPSHOT_FILES
    assert "paper_output/REVIEWER_QUALIFICATIONS.md" in SOURCE_SNAPSHOT_FILES
    assert "paper_output/PILOT_REVISIONS.md" in SOURCE_SNAPSHOT_FILES
