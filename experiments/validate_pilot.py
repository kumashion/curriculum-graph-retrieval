"""Validate the complete pilot before a human approval can unlock the full run."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from experiments.run import (
    ROOT,
    enforce_mode_selection_lock,
    file_sha256,
    grid_items,
    load_config,
    normalize_generator_endpoint,
    reusable_run,
)
from generation.generate import sha256_json


DEFAULT_CONFIG = ROOT / "experiments" / "config-pilot.yaml"
EXPECTED_CALLS = 200
FORMAT_REQUIRED_RATE = 0.95
FORMAT_MIN_TURNS = 10
FORMAT_MAX_TURNS = 14
SPEAKER_LINE = re.compile(r"^([AB]):\s*\S.*$")


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid {label} JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")
    return payload


def dialogue_format_adherent(dialogue: Any) -> bool:
    """Return whether a dialogue has 10--14 strictly alternating A/B turns."""

    if not isinstance(dialogue, str) or not dialogue.strip():
        return False
    lines = [line.strip() for line in dialogue.splitlines() if line.strip()]
    if not FORMAT_MIN_TURNS <= len(lines) <= FORMAT_MAX_TURNS:
        return False
    for index, line in enumerate(lines):
        match = SPEAKER_LINE.fullmatch(line)
        expected_speaker = "A" if index % 2 == 0 else "B"
        if match is None or match.group(1) != expected_speaker:
            return False
    return True


def _context_from_provenance(provenance: dict[str, Any]) -> dict[str, Any]:
    """Remove coordinate/prompt fields while retaining the shared run context."""

    return {
        "model_name": provenance.get("model_name"),
        "endpoint": provenance.get("endpoint"),
        "generation": provenance.get("generation"),
        "config_sha256": provenance.get("config_sha256"),
        "git_revision": provenance.get("git_revision"),
        "source_sha256": provenance.get("source_sha256"),
    }


def _metadata_context(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_name": metadata.get("generator_model"),
        "endpoint": metadata.get("openai_base_url"),
        "generation": metadata.get("generation"),
        "config_sha256": metadata.get("config_sha256"),
        "git_revision": metadata.get("git_revision"),
        "source_sha256": metadata.get("source_sha256"),
    }


def _default_output_path(config: dict[str, Any]) -> Path:
    configured = config.get("pilot_validation_path")
    if isinstance(configured, str) and configured.strip():
        return _project_path(configured)
    raw_path = _project_path(str(config.get("results_raw", "results/pilot-v2/raw.csv")))
    return raw_path.parent / "pilot_validation.json"


def _validate_raw_grid(
    raw_path: Path,
    *,
    experiment_id: str,
    expected_coordinates: set[tuple[str, str, str, int]],
) -> int:
    if not raw_path.is_file():
        raise FileNotFoundError(f"missing pilot raw CSV: {raw_path}")
    with raw_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"experiment_id", "profile", "scenario", "condition", "i"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("pilot raw CSV is missing coordinate columns")
        rows = list(reader)
    if len(rows) != EXPECTED_CALLS:
        raise ValueError(
            f"pilot raw CSV row count mismatch: expected {EXPECTED_CALLS}, found {len(rows)}"
        )

    coordinates: set[tuple[str, str, str, int]] = set()
    for row_number, row in enumerate(rows, start=2):
        if row.get("experiment_id") != experiment_id:
            raise ValueError(f"pilot raw CSV experiment mismatch at row {row_number}")
        raw_index = row.get("i")
        try:
            if raw_index is None or not raw_index.strip().isdigit():
                raise ValueError
            index = int(raw_index)
        except (AttributeError, ValueError) as error:
            raise ValueError(
                f"pilot raw CSV has an invalid index at row {row_number}"
            ) from error
        coordinate = (
            row.get("profile", ""),
            row.get("scenario", ""),
            row.get("condition", ""),
            index,
        )
        if coordinate not in expected_coordinates:
            raise ValueError(
                f"pilot raw CSV has an unexpected coordinate at row {row_number}: "
                f"{coordinate}"
            )
        if coordinate in coordinates:
            raise ValueError(
                f"pilot raw CSV has a duplicate coordinate at row {row_number}: "
                f"{coordinate}"
            )
        coordinates.add(coordinate)
    if coordinates != expected_coordinates:
        missing = sorted(expected_coordinates - coordinates)
        raise ValueError(f"pilot raw CSV grid is incomplete: {missing[:3]}")
    return len(rows)


def validate_pilot(
    config_path: Path = DEFAULT_CONFIG,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Validate all 200 pilot records and write a deterministic signed input."""

    config_path = config_path.resolve()
    config = load_config(config_path)
    if config.get("strict_generation_provenance") is not True:
        raise ValueError("pilot validation requires strict_generation_provenance: true")
    expected_coordinates = set(grid_items(config))
    if len(expected_coordinates) != EXPECTED_CALLS:
        raise ValueError("pilot config must define exactly 200 unique calls")

    mode_lock_path = enforce_mode_selection_lock(config)
    if mode_lock_path is None:
        raise ValueError("pilot validation requires a mode-selection lock")
    config_hash = file_sha256(config_path)
    mode_lock_hash = file_sha256(mode_lock_path)

    runs_dir = _project_path(str(config.get("runs_dir", "runs/pilot-v2")))
    record_paths = sorted(runs_dir.glob("*.json"), key=lambda path: path.name)
    if len(record_paths) != EXPECTED_CALLS:
        raise ValueError(
            "pilot record count mismatch: "
            f"expected {EXPECTED_CALLS}, found {len(record_paths)}"
        )

    raw_path = _project_path(str(config.get("results_raw", "results/pilot-v2/raw.csv")))
    raw_row_count = _validate_raw_grid(
        raw_path,
        experiment_id=config["experiment_id"],
        expected_coordinates=expected_coordinates,
    )
    metadata_path = raw_path.parent / "run_metadata.json"
    metadata = _read_json_object(metadata_path, "pilot run metadata")
    metadata_values = {
        "experiment_id": config["experiment_id"],
        "config_sha256": config_hash,
        "generation": config["generation"],
        "run_fingerprint_schema_version": 1,
        "total_grid_calls": EXPECTED_CALLS,
        "completed_files": EXPECTED_CALLS,
        "error_count": 0,
    }
    for field, expected in metadata_values.items():
        if metadata.get(field) != expected:
            raise ValueError(
                f"pilot run metadata {field} mismatch: expected {expected!r}"
            )

    seen_coordinates: set[tuple[str, str, str, int]] = set()
    shared_contexts: dict[str, dict[str, Any]] = {}
    run_fingerprints: set[str] = set()
    record_manifest: list[dict[str, Any]] = []
    adherent_count = 0

    for path in record_paths:
        payload = _read_json_object(path, "pilot run record")
        coordinate = (
            payload.get("profile"),
            payload.get("scenario"),
            payload.get("condition"),
            payload.get("index"),
        )
        if coordinate not in expected_coordinates:
            raise ValueError(f"unexpected pilot coordinate in {path.name}: {coordinate}")
        if coordinate in seen_coordinates:
            raise ValueError(f"duplicate pilot coordinate in {path.name}: {coordinate}")
        seen_coordinates.add(coordinate)

        fingerprint = payload.get("run_fingerprint")
        if not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise ValueError(f"pilot record has an invalid fingerprint: {path.name}")
        if not reusable_run(
            path,
            experiment_id=config["experiment_id"],
            profile=str(coordinate[0]),
            scenario=str(coordinate[1]),
            condition=str(coordinate[2]),
            index=int(coordinate[3]),
            run_fingerprint_value=fingerprint,
        ):
            raise ValueError(f"pilot record failed strict provenance checks: {path.name}")

        provenance = payload["run_provenance"]
        if provenance.get("schema_version") != 1:
            raise ValueError(f"pilot record provenance schema mismatch: {path.name}")
        if provenance.get("config_sha256") != config_hash:
            raise ValueError(f"pilot record config hash mismatch: {path.name}")
        if provenance.get("generation") != config["generation"]:
            raise ValueError(f"pilot record generation policy mismatch: {path.name}")
        context = _context_from_provenance(provenance)
        if any(
            not isinstance(context[field], str) or not context[field]
            for field in ("model_name", "endpoint", "git_revision")
        ):
            raise ValueError(f"pilot record has an incomplete provenance context: {path.name}")
        if normalize_generator_endpoint(context["endpoint"]) != context["endpoint"]:
            raise ValueError(f"pilot record endpoint is not canonical: {path.name}")
        source_hashes = context["source_sha256"]
        if not isinstance(source_hashes, dict) or not source_hashes:
            raise ValueError(f"pilot record has no source hashes: {path.name}")
        if any(
            not isinstance(name, str)
            or not name
            or not isinstance(digest, str)
            or len(digest) != 64
            for name, digest in source_hashes.items()
        ):
            raise ValueError(f"pilot record has invalid source hashes: {path.name}")
        context_hash = sha256_json(context)
        shared_contexts[context_hash] = context
        run_fingerprints.add(fingerprint)
        record_manifest.append(
            {
                "coordinate": list(coordinate),
                "file_sha256": file_sha256(path),
            }
        )
        adherent_count += int(dialogue_format_adherent(payload.get("dialogue")))

    if seen_coordinates != expected_coordinates:
        missing = sorted(expected_coordinates - seen_coordinates)
        raise ValueError(f"pilot grid is incomplete; missing coordinates: {missing[:3]}")
    if len(shared_contexts) != 1:
        raise ValueError(
            "pilot records must share exactly one provenance context; "
            f"found {len(shared_contexts)}"
        )
    if len(run_fingerprints) != EXPECTED_CALLS:
        raise ValueError(
            "pilot records must retain one coordinate-specific fingerprint per call"
        )

    shared_context_hash, shared_context = next(iter(shared_contexts.items()))
    mode_lock = _read_json_object(mode_lock_path, "mode-selection lock")
    if shared_context.get("model_name") != mode_lock.get("generator_model"):
        raise ValueError("pilot generator model does not match the mode-selection lock")
    if shared_context.get("endpoint") != mode_lock.get("endpoint"):
        raise ValueError("pilot generator endpoint does not match the mode-selection lock")
    if _metadata_context(metadata) != shared_context:
        raise ValueError("pilot metadata does not match the records' shared provenance context")

    adherence_rate = adherent_count / EXPECTED_CALLS
    format_passed = adherence_rate >= FORMAT_REQUIRED_RATE
    summary = {
        "schema_version": 1,
        "status": "passed" if format_passed else "failed",
        "experiment_id": config["experiment_id"],
        "config_sha256": config_hash,
        "mode_selection_lock_sha256": mode_lock_hash,
        "expected_calls": EXPECTED_CALLS,
        "completed_calls": len(record_paths),
        "error_count": int(metadata["error_count"]),
        "shared_provenance_context_count": len(shared_contexts),
        "shared_provenance_context": shared_context,
        "shared_provenance_context_sha256": shared_context_hash,
        "unique_run_fingerprint_count": len(run_fingerprints),
        "run_metadata_sha256": file_sha256(metadata_path),
        "raw_csv_sha256": file_sha256(raw_path),
        "raw_row_count": raw_row_count,
        "record_manifest_sha256": sha256_json(record_manifest),
        "format_adherence": {
            "required_rate": FORMAT_REQUIRED_RATE,
            "adherent_count": adherent_count,
            "rate": adherence_rate,
            "passed": format_passed,
            "turn_count_min": FORMAT_MIN_TURNS,
            "turn_count_max": FORMAT_MAX_TURNS,
            "pattern": "10-14 non-empty lines, beginning with A and alternating A:/B:",
        },
    }
    destination = output_path.resolve() if output_path else _default_output_path(config)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if not format_passed:
        raise RuntimeError(
            "pilot dialogue-format adherence is below 0.95: "
            f"{adherent_count}/{EXPECTED_CALLS}"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    output = Path(args.output) if args.output else None
    summary = validate_pilot(Path(args.config), output_path=output)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
