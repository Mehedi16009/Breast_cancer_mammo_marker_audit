#!/usr/bin/env python3
"""Apply a confirmed held-out review batch while preserving all other rows."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EDITABLE = {
    "review_marker_visible", "review_marker_text", "review_meaning_matches",
    "review_box_xyxy", "review_box_off_tissue_native_224", "review_legible_224",
    "review_clip_or_annotation", "review_sham_box_xyxy", "review_sham_magnitude_pass",
    "review_decision", "rejection_reason", "reviewer_identity", "reviewer_type",
    "review_evidence", "review_reason",
}
YES_NO_UNCERTAIN = {
    "review_marker_visible", "review_meaning_matches", "review_box_off_tissue_native_224",
    "review_legible_224", "review_clip_or_annotation", "review_sham_magnitude_pass",
}


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def validate_update(update: dict[str, Any], known_fields: set[str]) -> None:
    case_id = str(update.get("audit_id", ""))
    if not case_id:
        raise ValueError("Every update needs audit_id")
    unknown = set(update) - EDITABLE - {"audit_id"}
    if unknown:
        raise ValueError(f"{case_id}: attempted to change non-review fields: {sorted(unknown)}")
    absent = set(update) - known_fields
    if absent:
        raise ValueError(f"{case_id}: fields are absent from candidate CSV: {sorted(absent)}")
    for field in YES_NO_UNCERTAIN & set(update):
        value = str(update[field]).strip().lower()
        if value not in {"yes", "no", "uncertain", "pending"}:
            raise ValueError(f"{case_id}: {field} must be yes/no/uncertain/pending")
    if "review_decision" in update:
        value = str(update["review_decision"]).strip().lower()
        if value not in {"include", "exclude", "pending"}:
            raise ValueError(f"{case_id}: review_decision must be include/exclude/pending")
        if value == "exclude" and not str(update.get("rejection_reason", "")).strip():
            raise ValueError(f"{case_id}: exclusion requires a rejection_reason")
    if str(update.get("review_decision", "")).strip().lower() == "include":
        for field in ("review_marker_visible", "review_meaning_matches",
                      "review_box_off_tissue_native_224", "review_legible_224"):
            if str(update.get(field, "")).strip().lower() != "yes":
                raise ValueError(f"{case_id}: include requires confirmed {field}=yes")
        if str(update.get("review_clip_or_annotation", "")).strip().lower() != "no":
            raise ValueError(f"{case_id}: include requires review_clip_or_annotation=no")
        if not str(update.get("review_marker_text", "")).strip() or not str(update.get("review_box_xyxy", "")).strip():
            raise ValueError(f"{case_id}: include requires exact marker text and approved box coordinates")


def write_atomic(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-csv", type=Path, default=Path("runs/stage2/heldout_eligibility_v1/heldout_candidate_review.csv"))
    parser.add_argument("--decisions-json", type=Path, required=True)
    parser.add_argument("--snapshot-tag", required=True, help="Unique batch label, e.g. batch_01")
    parser.add_argument("--snapshot-dir", type=Path, default=Path("runs/stage2/heldout_eligibility_v1/progress_snapshots"))
    args = parser.parse_args()
    review_path = args.review_csv.expanduser().resolve()
    snapshot_dir = args.snapshot_dir.expanduser().resolve()
    snapshot_path = snapshot_dir / f"{args.snapshot_tag}.csv"
    if snapshot_path.exists():
        raise FileExistsError(f"Snapshot already exists; choose a new tag: {snapshot_path}")
    rows, fields = read_rows(review_path)
    for field in ("reviewer_identity", "reviewer_type", "review_evidence", "review_reason"):
        if field not in fields:
            fields.append(field)
            for row in rows:
                row[field] = ""
    index = {row["audit_id"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Candidate CSV audit_id values are not unique")
    updates = json.loads(args.decisions_json.expanduser().read_text(encoding="utf-8"))
    if not isinstance(updates, list) or not updates:
        raise ValueError("Decision JSON must be a non-empty list of objects")
    seen: set[str] = set()
    for update in updates:
        if not isinstance(update, dict):
            raise ValueError("Each decision update must be an object")
        validate_update(update, set(fields))
        case_id = str(update["audit_id"])
        if case_id not in index:
            raise ValueError(f"Unknown audit_id: {case_id}")
        if case_id in seen:
            raise ValueError(f"Duplicate audit_id in batch: {case_id}")
        seen.add(case_id)
        row = index[case_id]
        for field in EDITABLE & set(update):
            value = str(update[field]).strip()
            # A concise “include” is a marker decision, not final eligibility; sham checks remain pending.
            if field == "review_decision" and value.lower() == "include" and row.get("review_sham_magnitude_pass") != "yes":
                value = "pending"
            row[field] = value

    write_atomic(review_path, rows, fields)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(review_path, snapshot_path)
    pending = sum(row["review_decision"].strip().lower() == "pending" for row in rows)
    included = sum(row["review_decision"].strip().lower() == "include" for row in rows)
    excluded = sum(row["review_decision"].strip().lower() == "exclude" for row in rows)
    print(json.dumps({
        "updated_case_ids": sorted(seen),
        "review_csv": str(review_path),
        "progress_snapshot": str(snapshot_path),
        "decisions_after_batch": {"include_final": included, "exclude": excluded, "pending": pending},
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2))


if __name__ == "__main__":
    main()
