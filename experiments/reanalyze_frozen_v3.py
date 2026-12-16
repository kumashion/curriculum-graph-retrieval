"""Recompute the automatic analysis of the 800 frozen v3 run records.

Copies the frozen run records into the working directories named by
``experiments/config-v3.yaml`` and points the working copy of
``run_metadata.json`` at this checkout's config file by absolute path, because
the analysis checks that the recorded path resolves to the config it is given.
It then reruns ``experiments.analyze_v3`` and compares the recomputed tables
with the frozen ones. The frozen bundle is not modified.

The analysis records the current git revision, so this needs a git checkout.
It recomputes the automatic metrics with spaCy, so an exact match needs the
package versions in ``requirements-lock.txt``. If the analysis fails, the
working directories created by this run are removed again.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import yaml

from experiments.analyze_v3 import analyze_v3


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results" / "frozen" / "english_personalization_v3"
CONFIG = ROOT / "experiments" / "config-v3.yaml"
LOCK = ROOT / "requirements-lock.txt"
CSV_OUTPUTS = ("condition_summary.csv", "automatic_comparisons.csv")
JSON_OUTPUTS = ("v3_summary.json",)
# Packages whose version can change the automatic metrics recomputed by spaCy.
METRIC_PACKAGES = ("spacy", "thinc", "numpy", "blis")


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _in_git_checkout() -> bool:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
    except OSError:
        return False
    return result.returncode == 0


def _version_differences() -> list[str]:
    pinned: dict[str, str] = {}
    if LOCK.exists():
        for line in LOCK.read_text(encoding="utf-8").splitlines():
            match = re.match(r"([A-Za-z0-9_.-]+)==(\S+)", line.strip())
            if match:
                pinned[re.sub(r"[-_.]+", "-", match.group(1)).lower()] = match.group(2)
    differences = []
    for name in METRIC_PACKAGES:
        expected = pinned.get(name)
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = "not installed"
        if expected and installed != expected:
            differences.append(f"{name} {installed} (original run: {expected})")
    return differences


def main() -> int:
    if not _in_git_checkout():
        print(
            "This needs a git checkout, because the analysis records the current "
            "git revision. Clone the repository or, in an unpacked archive, run "
            "'git init', 'git add -A' and 'git commit -m snapshot' first."
        )
        return 2
    differences = _version_differences()
    if differences:
        print("Note: package versions differ from the original run: " + "; ".join(differences))
        print(
            "Other versions can change the recomputed automatic metrics. For an "
            "exact reproduction, install requirements-lock.txt in a new environment."
        )

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    runs_dir = ROOT / config["runs_dir"]
    raw_path = ROOT / config["results_raw"]
    result_dir = raw_path.parent
    existing = [path for path in (runs_dir, result_dir) if path.exists()]
    if existing:
        names = ", ".join(str(path) for path in existing)
        print(f"Move or delete these working directories first: {names}")
        return 2

    try:
        shutil.copytree(BUNDLE / "runs", runs_dir)
        result_dir.mkdir(parents=True)
        shutil.copyfile(BUNDLE / "results" / "raw.csv", raw_path)
        run_metadata = _json(BUNDLE / "results" / "run_metadata.json")
        run_metadata["config_path"] = str(CONFIG.resolve())
        (result_dir / "run_metadata.json").write_text(
            json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8"
        )
        analyze_v3(CONFIG)
    except Exception as error:
        for path in (runs_dir, result_dir):
            shutil.rmtree(path, ignore_errors=True)
        print(f"Analysis failed: {type(error).__name__}: {error}")
        print("The working directories created by this run were removed.")
        return 1

    frozen = BUNDLE / "results"
    mismatched = [
        name
        for name in CSV_OUTPUTS
        if _csv_rows(result_dir / name) != _csv_rows(frozen / name)
    ]
    mismatched += [
        name
        for name in JSON_OUTPUTS
        if _json(result_dir / name) != _json(frozen / name)
    ]
    for name in CSV_OUTPUTS + JSON_OUTPUTS:
        status = "differs from" if name in mismatched else "matches"
        print(f"{name} {status} the frozen copy")
    return 1 if mismatched else 0


if __name__ == "__main__":
    sys.exit(main())
