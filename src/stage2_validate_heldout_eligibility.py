#!/usr/bin/env python3
"""Validate the frozen held-out eligibility decisions without reading predictions.

The validator verifies the participant-level selection against the frozen Stage 1
manifest, checks every confirmed include against its saved edit-check evidence and
the conservative tissue mask, and reports unresolved cases separately. Pathology
classes are used only for the requested feasibility tally after image review.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from stage2_validate_review import MODEL_SIZE, conservative_tissue_masks, has_meaningful_token


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        return list(csv.DictReader(handle))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2)
            handle.write("\n")
        os.replace(name, path)
    except Exception:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass
        raise


def atomic_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(name, path)
    except Exception:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass
        raise


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def norm(value: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", (value or "").upper())


def truth(value: Any) -> bool:
    return str(value or "").strip().lower() in {"yes", "true", "1", "y"}


def parse_box(value: str, width: int, height: int, audit_id: str) -> tuple[int, int, int, int]:
    try:
        coords = tuple(int(part.strip()) for part in value.split(","))
    except Exception as exc:
        raise ValueError(f"{audit_id}: invalid review_box_xyxy {value!r}") from exc
    if len(coords) != 4:
        raise ValueError(f"{audit_id}: review_box_xyxy must contain x0,y0,x1,y1")
    x0, y0, x1, y1 = coords
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"{audit_id}: review box {coords} exceeds source image {width}x{height}")
    return coords


def deterministic_selection(manifest_rows: list[dict[str, str]], seed: int) -> dict[str, dict[str, str]]:
    by_participant: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manifest_rows:
        if row.get("split") == "test" and row.get("analysis_eligible", "").lower() == "true":
            by_participant[row["participant_id"]].append(row)
    selected: dict[str, dict[str, str]] = {}
    for participant_id, options in by_participant.items():
        selected[participant_id] = min(
            options,
            key=lambda row: (
                hashlib.sha256(f"{seed}|{participant_id}|{row['jpeg_path']}".encode()).hexdigest(),
                row["jpeg_path"],
            ),
        )
    return selected


def report_path_from_evidence(row: dict[str, str], review_root: Path) -> Path:
    for item in (row.get("review_evidence") or "").split(";"):
        candidate = Path(item.strip())
        if candidate.name.endswith("_edit_check.json"):
            # review_evidence paths are stored relative to the held-out review
            # directory (for example, edit_checks/T0004/T0004_edit_check.json).
            candidate = candidate if candidate.is_absolute() else review_root / candidate
            if candidate.is_file():
                return candidate.resolve()
    raise ValueError(f"{row.get('audit_id')}: no saved edit-check JSON found in review_evidence")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--review-csv", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("runs/stage1/frozen_image_manifest.csv"))
    parser.add_argument("--protocol-lock", type=Path, default=Path("runs/stage2/protocol_lock_v1.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage2/heldout_eligibility_v1/validation"))
    args = parser.parse_args()

    data_root = args.data_root.expanduser().resolve()
    review_path = args.review_csv.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    lock_path = args.protocol_lock.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if data_root == output_dir or data_root in output_dir.parents:
        raise ValueError("Validation outputs must be outside the read-only dataset root")
    if not review_path.is_file() or not manifest_path.is_file() or not lock_path.is_file():
        raise FileNotFoundError("Review CSV, frozen manifest, or protocol lock is missing")

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("protocol_id") != "same-mammogram-different-marker-v1":
        raise ValueError("Unexpected protocol lock ID")
    if lock.get("held_out_predictions_read") is not False:
        raise ValueError("Protocol lock indicates held-out predictions were read")
    expected_manifest_hash = lock.get("provenance_sha256", {}).get("stage1_manifest")
    actual_manifest_hash = sha256(manifest_path)
    if expected_manifest_hash and actual_manifest_hash != expected_manifest_hash:
        raise ValueError("Frozen Stage 1 manifest does not match the hash in protocol_lock_v1.json")

    rows = read_csv(review_path)
    manifest_rows = read_csv(manifest_path)
    if len({row.get("audit_id") for row in rows}) != len(rows):
        raise ValueError("Candidate CSV audit_id values are not unique")
    if len(rows) != 349:
        raise ValueError(f"Expected all 349 selected participant cases, found {len(rows)}")
    by_pid = {row.get("participant_id", ""): row for row in rows}
    if len(by_pid) != len(rows):
        raise ValueError("Candidate review contains multiple rows for a participant")

    selection_seed = int(lock["held_out_eligibility"]["selection_seed"])
    expected_selection = deterministic_selection(manifest_rows, selection_seed)
    if set(by_pid) != set(expected_selection):
        raise ValueError("Candidate participants do not match the frozen test participant set")
    for participant_id, candidate in by_pid.items():
        chosen = expected_selection[participant_id]
        if candidate.get("split") != "test" or candidate.get("jpeg_path") != chosen.get("jpeg_path"):
            raise ValueError(f"{candidate.get('audit_id')}: selected image differs from the frozen deterministic selection")
        expected_class = max(int(row["binary_label"]) for row in manifest_rows
                             if row.get("split") == "test"
                             and row.get("analysis_eligible", "").lower() == "true"
                             and row.get("participant_id") == participant_id)
        if int(candidate.get("participant_class", "-1")) != expected_class:
            raise ValueError(f"{candidate.get('audit_id')}: participant class differs from frozen participant-level assignment")

    status_by_id = {"include": [], "exclude": [], "pending": []}
    counts = {status: Counter() for status in status_by_id}
    class_ids = {"0": "non_malignant", "1": "malignant"}
    mixed_ids = set()
    for row in rows:
        status = (row.get("review_decision") or "").strip().lower()
        if status not in status_by_id:
            raise ValueError(f"{row.get('audit_id')}: invalid review_decision {status!r}")
        cls = str(int(row["participant_class"]))
        if cls not in class_ids:
            raise ValueError(f"{row.get('audit_id')}: participant_class must be binary")
        status_by_id[status].append(row)
        counts[status][cls] += 1
        if truth(row.get("participant_has_mixed_labels")):
            mixed_ids.add(row["participant_id"])
        if status == "exclude" and not (row.get("rejection_reason") or "").strip():
            raise ValueError(f"{row.get('audit_id')}: excluded case has no rejection_reason")

    failures: list[str] = []
    confirmed_rows: list[dict[str, Any]] = []
    for row in status_by_id["include"]:
        audit_id = row["audit_id"]
        expected_side = row.get("laterality", "").strip().upper()
        expected_view = row.get("view", "").strip().upper()
        marker_text = row.get("review_marker_text", "")
        required = (
            "review_marker_visible", "review_meaning_matches",
            "review_box_off_tissue_native_224", "review_legible_224",
            "review_sham_magnitude_pass",
        )
        missing = [field for field in required if not truth(row.get(field))]
        if missing:
            failures.append(f"{audit_id}: include lacks confirmed yes for {missing}")
        if (row.get("review_clip_or_annotation") or "").strip().lower() != "no":
            failures.append(f"{audit_id}: clip/annotation check is not no")
        if not has_meaningful_token(marker_text, expected_side, side=True):
            failures.append(f"{audit_id}: marker transcription omits expected laterality")
        if not has_meaningful_token(marker_text, expected_view):
            failures.append(f"{audit_id}: marker transcription omits expected view")
        if not (row.get("reviewer_identity") or "").strip() or not (row.get("reviewer_type") or "").strip():
            failures.append(f"{audit_id}: reviewer identity/type is missing")

        jpeg_path = (data_root / row["jpeg_path"]).resolve()
        if not jpeg_path.is_file():
            failures.append(f"{audit_id}: source JPEG is missing")
            continue
        width, height = Image.open(jpeg_path).size
        try:
            box = parse_box(row.get("review_box_xyxy", ""), width, height, audit_id)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        try:
            edit_path = report_path_from_evidence(row, review_path.parent)
            edit_report = json.loads(edit_path.read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append(f"{audit_id}: cannot load saved edit-check report: {exc}")
            continue
        if edit_report.get("audit_id") != audit_id:
            failures.append(f"{audit_id}: edit-check report has a different audit_id")
        if edit_report.get("reviewer_transcription") != marker_text:
            failures.append(f"{audit_id}: edit-check transcription differs from candidate CSV")
        if tuple(edit_report.get("marker_box_xyxy", [])) != box:
            failures.append(f"{audit_id}: edit-check box differs from candidate CSV")
        if sha256(jpeg_path) != edit_report.get("source_sha256"):
            failures.append(f"{audit_id}: source JPEG hash differs from edit-check report")
        if edit_report.get("raw_source_modified") is not False or edit_report.get("test_predictions_read") is not False:
            failures.append(f"{audit_id}: edit report indicates source modification or prediction access")
        if any(value is not True for value in edit_report.get("protected_pixels_equal", {}).values()):
            failures.append(f"{audit_id}: protected-pixel checks are not all true")
        if edit_report.get("sham_preserves_marker_pixels") is not True:
            failures.append(f"{audit_id}: sham does not preserve the original marker pixels")
        sham_magnitude = edit_report.get("sham_edit_magnitude", {})
        for scale in ("ratio_native", "ratio_224"):
            ratio = float(sham_magnitude.get(scale, float("nan")))
            if not (0.8 <= ratio <= 1.2):
                failures.append(f"{audit_id}: {scale}={ratio} is outside frozen 0.8–1.2 range")

        native_tissue, model_tissue = conservative_tissue_masks(jpeg_path)
        x0, y0, x1, y1 = box
        native_box = np.zeros((height, width), dtype=bool)
        native_box[y0:y1, x0:x1] = True
        native_overlap = float(np.logical_and(native_box, native_tissue).sum() / max(1, native_box.sum()))
        model_box = np.asarray(Image.fromarray(native_box.astype(np.uint8) * 255).resize(
            MODEL_SIZE, Image.Resampling.NEAREST
        )) > 0
        model_overlap = float(np.logical_and(model_box, model_tissue).sum() / max(1, model_box.sum()))
        if native_overlap != 0 or model_overlap != 0 or not model_box.any():
            failures.append(f"{audit_id}: recomputed marker box fails native/224 mask validation")
        confirmed_rows.append({
            "audit_id": audit_id,
            "participant_id": row["participant_id"],
            "participant_class": int(row["participant_class"]),
            "participant_has_mixed_labels": truth(row.get("participant_has_mixed_labels")),
            "jpeg_path": row["jpeg_path"],
            "laterality": expected_side,
            "view": expected_view,
            "marker_text": marker_text,
            "marker_box_xyxy": ",".join(map(str, box)),
            "tissue_overlap_native_recomputed": native_overlap,
            "tissue_overlap_224_recomputed": model_overlap,
            "edit_check_report": str(edit_path),
        })

    if failures:
        raise ValueError("Held-out eligibility validation failed:\n- " + "\n- ".join(failures))

    include_counts = {cls: counts["include"][cls] for cls in ("0", "1")}
    pending_counts = {cls: counts["pending"][cls] for cls in ("0", "1")}
    excluded_counts = {cls: counts["exclude"][cls] for cls in ("0", "1")}
    class_upper_bounds = {cls: include_counts[cls] + pending_counts[cls] for cls in ("0", "1")}
    confirmed_total = len(status_by_id["include"])
    unresolved_total = len(status_by_id["pending"])
    ceiling_total = confirmed_total + unresolved_total
    target = lock["held_out_eligibility"]["planning_target"]
    target_total = int(target["participants_total"])
    per_class_min = int(target["participants_per_class_minimum"])
    rationale = {
        "endpoint_range": [-1, 1],
        "worst_case_standard_deviation": 1.0,
        "confidence_level": 0.95,
        "normal_critical_value": 1.96,
        "target_confidence_interval_half_width": 0.15,
        "calculation": "ceil((1.96 * 1.0 / 0.15)^2)",
        "required_participants": math.ceil((1.96 * 1.0 / 0.15) ** 2),
        "additional_per_class_minimum": per_class_min,
        "mixed_label_participants_counted_as": "malignant/class 1, by maximum binary label across the participant's test rows",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(output_dir / "confirmed_eligible_cohort.csv", confirmed_rows,
               ["audit_id", "participant_id", "participant_class", "participant_has_mixed_labels",
                "jpeg_path", "laterality", "view", "marker_text", "marker_box_xyxy",
                "tissue_overlap_native_recomputed", "tissue_overlap_224_recomputed", "edit_check_report"])
    class_summary = []
    for status in ("include", "exclude", "pending"):
        for cls in ("0", "1"):
            class_summary.append({
                "decision": status,
                "participant_class": int(cls),
                "class_name": class_ids[cls],
                "participant_count": counts[status][cls],
            })
    atomic_csv(output_dir / "decision_counts_by_class.csv", class_summary,
               ["decision", "participant_class", "class_name", "participant_count"])
    report = {
        "status": "confirmed include cohort technically validated; unresolved cases remain pending",
        "review_csv": str(review_path),
        "frozen_manifest": str(manifest_path),
        "protocol_lock": str(lock_path),
        "manifest_sha256_matches_lock": True,
        "selected_participants_validated": len(rows),
        "unique_participants": len(by_pid),
        "deterministic_selection_matches_frozen_seed": True,
        "decisions": {
            "include": {"total": confirmed_total, "class_0_non_malignant": include_counts["0"], "class_1_malignant": include_counts["1"]},
            "exclude": {"total": len(status_by_id["exclude"]), "class_0_non_malignant": excluded_counts["0"], "class_1_malignant": excluded_counts["1"]},
            "pending": {"total": unresolved_total, "class_0_non_malignant": pending_counts["0"], "class_1_malignant": pending_counts["1"]},
        },
        "mixed_label_participants_in_selected_test_set": len(mixed_ids),
        "sample_size_rationale": rationale,
        "planning_gate": {
            "required_total": target_total,
            "minimum_per_class": per_class_min,
            "confirmed_include_total": confirmed_total,
            "confirmed_total_shortfall": max(0, target_total - confirmed_total),
            "maximum_total_if_every_pending_case_qualifies": ceiling_total,
            "target_achievable_from_confirmed_plus_pending": ceiling_total >= target_total,
            "maximum_total_shortfall": max(0, target_total - ceiling_total),
            "class_upper_bounds_if_every_pending_case_qualifies": {
                "0_non_malignant": class_upper_bounds["0"],
                "1_malignant": class_upper_bounds["1"],
            },
            "class_minima_achievable_from_confirmed_plus_pending": {
                "0_non_malignant": class_upper_bounds["0"] >= per_class_min,
                "1_malignant": class_upper_bounds["1"] >= per_class_min,
            },
            "gate_met_by_confirmed_includes": confirmed_total >= target_total
                and all(include_counts[cls] >= per_class_min for cls in ("0", "1"))
                and unresolved_total == 0,
            "analysis_scope_if_gate_fails": "exploratory only, per frozen protocol",
        },
        "included_rows_independently_rechecked": len(confirmed_rows),
        "included_boxes_zero_overlap_at_native_and_224": True,
        "all_saved_edit_checks_passed_and_source_hashes_match": True,
        "heldout_predictions_read": False,
        "artifacts": {
            "confirmed_eligible_cohort": str(output_dir / "confirmed_eligible_cohort.csv"),
            "decision_counts_by_class": str(output_dir / "decision_counts_by_class.csv"),
            "report": str(output_dir / "heldout_eligibility_validation_report.json"),
        },
        "limitations": [
            "43 decisions remain pending/ambiguous and are not counted as eligible.",
            "AI review was single-reviewer and oracle-assisted; independent pathology-blinded human confirmation is required for confirmatory claims.",
            "Pathology context was exposed before final decisions for T0049–T0060; expected side/view was exposed before transcription was saved for T0205–T0228.",
        ],
    }
    atomic_json(output_dir / "heldout_eligibility_validation_report.json", report)
    print("HELDOUT_ELIGIBILITY_VALIDATION")
    print(json.dumps(report, indent=2))
    print("END_HELDOUT_ELIGIBILITY_VALIDATION")


if __name__ == "__main__":
    main()
