#!/usr/bin/env python3
"""Eligibility-only pixel and sham check for one reviewed held-out candidate.

This utility reads a test JPEG and the frozen manifest-derived candidate row. It
does not load a malignancy model or any prediction file, and writes variants only
to the requested audit output directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from stage2_edit_protocol import l1_magnitudes, make_magnitude_matched_sham, select_sham_box
from stage2_preview_variants import make_marker_edit, make_preview, parse_bbox, box_mask, overlap
from stage2_validate_review import MODEL_SIZE, conservative_tissue_masks, has_meaningful_token


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--candidate-csv", type=Path, default=Path("runs/stage2/heldout_eligibility_v1/heldout_candidate_review.csv"))
    parser.add_argument("--audit-id", required=True)
    parser.add_argument("--marker-text", required=True)
    parser.add_argument("--marker-box", required=True, help="Approved x0,y0,x1,y1 in native JPEG pixels")
    parser.add_argument("--sham-box", default="auto", help="Optional manually inspected x0,y0,x1,y1 sham box; defaults to automatic selection")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage2/heldout_eligibility_v1/edit_checks"))
    args = parser.parse_args()

    data_root = args.data_root.expanduser().resolve()
    candidate_csv = args.candidate_csv.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    if data_root == out_dir or data_root in out_dir.parents:
        raise ValueError("Test edit-check outputs must stay outside the read-only raw dataset")
    row = next((x for x in read_csv(candidate_csv) if x.get("audit_id") == args.audit_id), None)
    if row is None:
        raise ValueError(f"Unknown held-out audit ID: {args.audit_id}")
    if row.get("split") != "test":
        raise ValueError(f"{args.audit_id} is not in the frozen test split")

    source = (data_root / row["jpeg_path"]).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Frozen test JPEG missing: {source}")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    original = Image.open(source).convert("L")
    width, height = original.size
    marker_box = parse_bbox(args.marker_box, width, height, "reviewer-approved marker box")
    marker_text = args.marker_text.strip()
    expected_side = row["laterality"].strip().upper()
    expected_view = row["view"].strip().upper()
    if not has_meaningful_token(marker_text, expected_side, side=True):
        raise ValueError(f"Transcribed text {marker_text!r} does not explicitly contain expected laterality {expected_side!r}")
    if not has_meaningful_token(marker_text, expected_view):
        raise ValueError(f"Transcribed text {marker_text!r} does not explicitly contain expected view {expected_view!r}")

    native_tissue, model_tissue = conservative_tissue_masks(source)
    marker_mask = box_mask(marker_box, (width, height))
    marker_native_overlap = overlap(marker_mask, native_tissue)
    model_marker_mask = np.asarray(Image.fromarray(marker_mask.astype(np.uint8) * 255).resize(MODEL_SIZE, Image.Resampling.NEAREST)) > 0
    marker_model_overlap = overlap(model_marker_mask, model_tissue)
    marker_model_pixels = int(model_marker_mask.sum())
    if marker_native_overlap != 0 or marker_model_overlap != 0 or marker_model_pixels == 0:
        raise ValueError(
            f"Marker box fails protected-mask check: native={marker_native_overlap:.8f}, "
            f"224={marker_model_overlap:.8f}, model pixels={marker_model_pixels}"
        )

    marker_edit = make_marker_edit(original, marker_box, marker_text)
    marker_magnitude = l1_magnitudes(original, marker_edit)
    sham_box_selection = "automatic"
    if args.sham_box.strip().lower() == "auto":
        sham_box = select_sham_box(original, marker_box, native_tissue, model_tissue)
    else:
        sham_box = parse_bbox(args.sham_box, width, height, "reviewer-approved sham box")
        sham_box_selection = "manual"
        marker_w, marker_h = marker_box[2] - marker_box[0], marker_box[3] - marker_box[1]
        sham_w, sham_h = sham_box[2] - sham_box[0], sham_box[3] - sham_box[1]
        if (marker_w, marker_h) != (sham_w, sham_h):
            raise ValueError("Manual sham box must match the marker box dimensions")
        dx = max(0, marker_box[0] - sham_box[2], sham_box[0] - marker_box[2])
        dy = max(0, marker_box[1] - sham_box[3], sham_box[1] - marker_box[3])
        minimum_gap = max(50, min(marker_w, marker_h) // 3)
        if math.hypot(dx, dy) < minimum_gap:
            raise ValueError(f"Manual sham box must be separated from the marker box by at least {minimum_gap} pixels")
    sham_mask = box_mask(sham_box, (width, height))
    sham_native_overlap = overlap(sham_mask, native_tissue)
    model_sham_mask = np.asarray(Image.fromarray(sham_mask.astype(np.uint8) * 255).resize(MODEL_SIZE, Image.Resampling.NEAREST)) > 0
    sham_model_overlap = overlap(model_sham_mask, model_tissue)
    sham_edit, amplitude, sham_magnitude = make_magnitude_matched_sham(
        original, sham_box, int(marker_magnitude["l1_native"]), int(marker_magnitude["l1_224"])
    )

    orig = np.asarray(original, dtype=np.uint8)
    m_edit = np.asarray(marker_edit, dtype=np.uint8)
    s_edit = np.asarray(sham_edit, dtype=np.uint8)
    if np.any((orig != m_edit) & ~marker_mask):
        raise AssertionError("Marker edit changed pixels outside approved marker box")
    if np.any((orig != s_edit) & ~sham_mask):
        raise AssertionError("Sham edit changed pixels outside its sham box")
    if not np.array_equal(orig[marker_mask], s_edit[marker_mask]):
        raise AssertionError("Sham changed original marker pixels")
    original_224 = np.asarray(original.resize(MODEL_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
    marker_224 = np.asarray(marker_edit.resize(MODEL_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
    sham_224 = np.asarray(sham_edit.resize(MODEL_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
    protected_checks = {
        "marker_native": bool(np.array_equal(orig[native_tissue], m_edit[native_tissue])),
        "sham_native": bool(np.array_equal(orig[native_tissue], s_edit[native_tissue])),
        "marker_224": bool(np.array_equal(original_224[model_tissue], marker_224[model_tissue])),
        "sham_224": bool(np.array_equal(original_224[model_tissue], sham_224[model_tissue])),
    }
    if not all(protected_checks.values()):
        raise AssertionError(f"Protected breast pixels differ: {protected_checks}")
    if sham_native_overlap or sham_model_overlap:
        raise AssertionError(f"Sham box intersects tissue: native={sham_native_overlap}, 224={sham_model_overlap}")
    if not (0.8 <= float(sham_magnitude["ratio_native"]) <= 1.2 and 0.8 <= float(sham_magnitude["ratio_224"]) <= 1.2):
        raise AssertionError(f"Sham magnitude outside frozen range: {sham_magnitude}")

    out_dir.mkdir(parents=True, exist_ok=True)
    case_dir = out_dir / args.audit_id
    case_dir.mkdir(parents=True, exist_ok=True)
    original.save(case_dir / f"{args.audit_id}_original.png")
    marker_edit.save(case_dir / f"{args.audit_id}_marker_edited.png")
    sham_edit.save(case_dir / f"{args.audit_id}_sham_edited.png")
    make_preview(
        [("Original", original, marker_box, "Original marker box"),
         ("Marker-edited", marker_edit, marker_box, f"Rendered text: {marker_text}"),
         ("Sham-edited", sham_edit, sham_box, "Background sham patch; original marker unchanged")],
        marker_text, args.audit_id, case_dir / f"{args.audit_id}_edit_check_triptych.png"
    )
    sx0, sy0, sx1, sy1 = sham_box
    sham_crop = ImageOps.autocontrast(original.crop(sham_box)).resize(((sx1-sx0)*2,(sy1-sy0)*2))
    ImageDraw.Draw(sham_crop).text((8, 8), f"Sham region {sham_box}", fill=255)
    sham_crop.save(case_dir / f"{args.audit_id}_sham_region.png")
    report: dict[str, Any] = {
        "status": "eligibility edit check passed; AI visual confirmation of sham region and marker legibility recorded separately",
        "audit_id": args.audit_id,
        "participant_id": row["participant_id"],
        "jpeg_path": row["jpeg_path"],
        "source_sha256": source_hash,
        "source_dimensions": [width, height],
        "metadata_expected": {"laterality": expected_side, "view": expected_view},
        "reviewer_transcription": marker_text,
        "marker_box_xyxy": list(marker_box),
        "marker_tissue_overlap_native": marker_native_overlap,
        "marker_tissue_overlap_224": marker_model_overlap,
        "marker_box_pixels_224": marker_model_pixels,
        "marker_edit_magnitude": marker_magnitude,
        "sham_box_xyxy": list(sham_box),
        "sham_box_selection": sham_box_selection,
        "sham_tissue_overlap_native": sham_native_overlap,
        "sham_tissue_overlap_224": sham_model_overlap,
        "sham_amplitude": amplitude,
        "sham_edit_magnitude": sham_magnitude,
        "protected_pixels_equal": protected_checks,
        "sham_preserves_marker_pixels": True,
        "test_predictions_read": False,
        "raw_source_modified": False,
        "artifacts": {
            "triptych": str((case_dir / f"{args.audit_id}_edit_check_triptych.png").resolve()),
            "sham_region": str((case_dir / f"{args.audit_id}_sham_region.png").resolve()),
        },
    }
    report_path = case_dir / f"{args.audit_id}_edit_check.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("HELDOUT_CANDIDATE_EDIT_CHECK")
    print(json.dumps(report, indent=2))
    print("END_HELDOUT_CANDIDATE_EDIT_CHECK")


if __name__ == "__main__":
    main()
