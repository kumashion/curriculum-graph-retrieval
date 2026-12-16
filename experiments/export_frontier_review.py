"""Export deterministic, independent trained-review packets for all frontiers.

The frontier review is a pre-generation gate.  It covers the complete
4-profile by 5-scenario retrieval grid and deliberately contains no generated
text or generation-condition information.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import networkx as nx

from experiments.audit_retrieval import (
    K_GRAM,
    K_LEX,
    PROFILE_ORDER,
    SCENARIO_ORDER,
    THETA_HIGH,
    THETA_LOW,
    THETA_MASTERED,
)
from learner.profiles import COUNTERFACTUAL_PAIR, PROFILE_LABELS, PROFILES, TARGET, WEAK
from retrieval.frontier import GRAPH_PATH, load_graph, retrieve_lesson


ROOT = Path(__file__).resolve().parents[1]
REVIEWERS = ("R1", "R2")
SCHEMA_VERSION = 2

METADATA_FIELDS = (
    "schema_version",
    "frontier_review_id",
    "profile",
    "profile_label",
    "paired_profile",
    "target_cefr",
    "scenario",
    "declared_weakness_ids_json",
    "target_nodes_json",
    "support_nodes_json",
    "relations_json",
)
REVIEW_FIELDS = (
    *METADATA_FIELDS,
    "reviewer_id",
    "appropriateness_rating_1to5",
    "scenario_fit_rating_1to5",
    "missing_prerequisite",
    "reviewer_notes",
)
IMMUTABLE_PACKET_FIELDS = (*METADATA_FIELDS, "reviewer_id")


def _review_node(node: dict[str, Any]) -> dict[str, Any]:
    """Keep only fields that help a reviewer judge a curriculum frontier."""

    return {
        "id": node["id"],
        "label": node.get("label") or node["id"],
        "kind": node.get("kind") or "",
        "cefr": node.get("cefr") or "",
        "pos": node.get("pos") or "",
        "gloss": node.get("gloss") or "",
        "examples": node.get("examples") or [],
    }


def _json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def build_frontier_rows(graph: nx.DiGraph | None = None) -> list[dict[str, str]]:
    """Build the canonical 20-row frontier inventory used by both reviewers."""

    graph = load_graph() if graph is None else graph
    rows: list[dict[str, str]] = []
    for number, (profile, scenario) in enumerate(
        (
            (profile, scenario)
            for profile in PROFILE_ORDER
            for scenario in SCENARIO_ORDER
        ),
        start=1,
    ):
        lesson = retrieve_lesson(
            graph,
            PROFILES[profile],
            TARGET[profile],
            WEAK[profile],
            k_lex=K_LEX,
            k_gram=K_GRAM,
            theta_low=THETA_LOW,
            theta_high=THETA_HIGH,
            theta_mastered=THETA_MASTERED,
            scenario=scenario,
        )
        rows.append(
            {
                "schema_version": str(SCHEMA_VERSION),
                "frontier_review_id": f"F{number:03d}",
                "profile": profile,
                "profile_label": PROFILE_LABELS[profile],
                "paired_profile": COUNTERFACTUAL_PAIR[profile],
                "target_cefr": TARGET[profile],
                "scenario": scenario,
                "declared_weakness_ids_json": _json_cell(sorted(WEAK[profile])),
                "target_nodes_json": _json_cell(
                    [_review_node(node) for node in lesson["targets"]]
                ),
                "support_nodes_json": _json_cell(
                    [_review_node(node) for node in lesson["support"]]
                ),
                "relations_json": _json_cell(lesson["relations"]),
            }
        )

    expected_count = len(PROFILE_ORDER) * len(SCENARIO_ORDER)
    if len(rows) != expected_count or expected_count != 20:
        raise ValueError(
            f"frontier review must contain exactly 20 rows, found {len(rows)}"
        )
    if len({row["frontier_review_id"] for row in rows}) != len(rows):
        raise ValueError("frontier review ids are not unique")
    return rows


def _packet_rows(
    frontier_rows: list[dict[str, str]], reviewer_id: str
) -> list[dict[str, str]]:
    if reviewer_id not in REVIEWERS:
        raise ValueError(f"reviewer_id must be one of {REVIEWERS}, got {reviewer_id!r}")
    return [
        {
            **row,
            "reviewer_id": reviewer_id,
            "appropriateness_rating_1to5": "",
            "scenario_fit_rating_1to5": "",
            "missing_prerequisite": "",
            "reviewer_notes": "",
        }
        for row in frontier_rows
    ]


def _write_csv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_rows_sha256(
    rows: Iterable[Mapping[str, Any]],
    fields: tuple[str, ...],
) -> str:
    projected = []
    seen_ids: set[str] = set()
    for row in rows:
        missing = [field for field in fields if field not in row]
        if missing:
            raise ValueError(f"immutable hash input is missing fields: {missing}")
        item_id = str(row.get("frontier_review_id") or "")
        if not item_id:
            raise ValueError("immutable hash input has an empty frontier_review_id")
        if item_id in seen_ids:
            raise ValueError(f"duplicate immutable frontier row: {item_id}")
        seen_ids.add(item_id)
        projected.append(
            {
                field: "" if row[field] is None else str(row[field])
                for field in fields
            }
        )
    projected.sort(key=lambda row: row["frontier_review_id"])
    payload = {
        "fields": list(fields),
        "rows": projected,
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def frontier_inventory_sha256(rows: Iterable[Mapping[str, Any]]) -> str:
    """Hash only the canonical frontier inventory, independent of reviewer data."""

    return _canonical_rows_sha256(rows, METADATA_FIELDS)


def _read_review_packet(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(REVIEW_FIELDS):
            raise ValueError(
                f"unexpected frontier review columns in {path}; "
                f"expected {list(REVIEW_FIELDS)!r}"
            )
        rows = [dict(row) for row in reader]
    if len(rows) != 20:
        raise ValueError(f"{path} must contain exactly 20 rows, found {len(rows)}")
    return rows


def review_packet_immutable_sha256(path: Path, reviewer_id: str) -> str:
    """Hash blinded packet content while ignoring ratings and reviewer notes."""

    if reviewer_id not in REVIEWERS:
        raise ValueError(f"unknown reviewer id {reviewer_id!r}")
    rows = _read_review_packet(path)
    observed_reviewers = {row.get("reviewer_id") for row in rows}
    if observed_reviewers != {reviewer_id}:
        raise ValueError(
            f"{path} reviewer_id values must be exactly {reviewer_id!r}"
        )
    return _canonical_rows_sha256(rows, IMMUTABLE_PACKET_FIELDS)


def verify_review_packet_manifest(
    manifest_path: Path,
    packet_paths: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Verify completed R1/R2 packets against the export-time immutable hashes.

    Ratings and notes may change after export.  Any change to the blinded
    frontier inventory, reviewer identity, row ids, or packet structure fails.
    The returned report is suitable for a pilot/full generation gate.
    """

    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported frontier review manifest schema: "
            f"{manifest.get('schema_version')!r}"
        )
    if manifest.get("hash_algorithm") != "sha256":
        raise ValueError("frontier review manifest must use sha256")
    if manifest.get("reviewers") != list(REVIEWERS):
        raise ValueError("frontier review manifest has unexpected reviewers")

    inventory = manifest.get("frontier_inventory")
    if not isinstance(inventory, dict):
        raise ValueError("frontier review manifest is missing frontier_inventory")
    if inventory.get("fields") != list(METADATA_FIELDS):
        raise ValueError("frontier inventory fields do not match the schema")
    if inventory.get("row_count") != 20:
        raise ValueError("frontier inventory must contain exactly 20 rows")
    expected_inventory_hash = str(inventory.get("sha256") or "")

    packet_manifest = manifest.get("packets")
    if not isinstance(packet_manifest, dict) or set(packet_manifest) != set(REVIEWERS):
        raise ValueError("frontier review manifest must describe R1 and R2 packets")
    if packet_paths is not None and set(packet_paths) != set(REVIEWERS):
        raise ValueError("packet_paths must provide exactly R1 and R2")

    verified_packet_hashes: dict[str, str] = {}
    inventory_hashes: dict[str, str] = {}
    resolved_paths: dict[str, str] = {}
    for reviewer_id in REVIEWERS:
        record = packet_manifest[reviewer_id]
        if not isinstance(record, dict):
            raise ValueError(f"manifest packet record is invalid for {reviewer_id}")
        if record.get("immutable_fields") != list(IMMUTABLE_PACKET_FIELDS):
            raise ValueError(f"immutable packet fields differ for {reviewer_id}")
        if record.get("row_count") != 20:
            raise ValueError(f"manifest packet row count differs for {reviewer_id}")
        relative = str(record.get("path") or "")
        if not relative or Path(relative).name != relative:
            raise ValueError(f"unsafe packet path in manifest for {reviewer_id}")
        path = (
            Path(packet_paths[reviewer_id])
            if packet_paths is not None
            else manifest_path.parent / relative
        ).resolve()
        if path.name != relative:
            raise ValueError(f"packet path does not match manifest for {reviewer_id}")
        rows = _read_review_packet(path)
        immutable_hash = review_packet_immutable_sha256(path, reviewer_id)
        if immutable_hash != record.get("immutable_sha256"):
            raise ValueError(
                f"immutable packet hash mismatch for {reviewer_id}: "
                "blinded content or reviewer identity changed"
            )
        inventory_hash = frontier_inventory_sha256(rows)
        if inventory_hash != expected_inventory_hash:
            raise ValueError(
                f"frontier inventory hash mismatch for {reviewer_id}"
            )
        verified_packet_hashes[reviewer_id] = immutable_hash
        inventory_hashes[reviewer_id] = inventory_hash
        resolved_paths[reviewer_id] = str(path)

    if len(set(inventory_hashes.values())) != 1:
        raise ValueError("R1 and R2 packets contain different frontier inventories")
    return {
        "verified": True,
        "manifest_path": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "frontier_inventory_sha256": expected_inventory_hash,
        "packet_immutable_sha256": verified_packet_hashes,
        "packet_paths": resolved_paths,
    }


def export_review_packets(
    output_dir: Path,
    *,
    graph: nx.DiGraph | None = None,
) -> dict[str, Any]:
    """Write one independent packet for R1 and R2 plus a hash manifest."""

    frontier_rows = build_frontier_rows(graph)
    output_dir.mkdir(parents=True, exist_ok=True)
    packet_paths: dict[str, Path] = {}
    for reviewer_id in REVIEWERS:
        path = output_dir / f"frontier_review_{reviewer_id}.csv"
        _write_csv(_packet_rows(frontier_rows, reviewer_id), path)
        packet_paths[reviewer_id] = path

    manifest_path = output_dir / "frontier_review_manifest.json"
    inventory_hash = frontier_inventory_sha256(frontier_rows)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "hash_algorithm": "sha256",
        "frontier_count": len(frontier_rows),
        "frontier_inventory": {
            "fields": list(METADATA_FIELDS),
            "row_count": len(frontier_rows),
            "sha256": inventory_hash,
        },
        "reviewers": list(REVIEWERS),
        "profile_order": list(PROFILE_ORDER),
        "scenario_order": list(SCENARIO_ORDER),
        "packets": {
            reviewer: {
                "path": path.name,
                "immutable_fields": list(IMMUTABLE_PACKET_FIELDS),
                "row_count": len(frontier_rows),
                "immutable_sha256": review_packet_immutable_sha256(
                    path, reviewer
                ),
            }
            for reviewer, path in packet_paths.items()
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "frontier_count": len(frontier_rows),
        "frontier_inventory_sha256": inventory_hash,
        "packet_paths": packet_paths,
        "manifest_path": manifest_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export complete R1/R2 trained-review packets for retrieval frontiers."
    )
    parser.add_argument("--graph", default=str(GRAPH_PATH))
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "frontier_review"),
    )
    args = parser.parse_args()

    result = export_review_packets(
        Path(args.output_dir),
        graph=load_graph(args.graph),
    )
    print(
        f"Exported {result['frontier_count']} frontiers for "
        f"{', '.join(REVIEWERS)} to {Path(args.output_dir)}"
    )
    print(f"Manifest: {result['manifest_path']}")


if __name__ == "__main__":
    main()
