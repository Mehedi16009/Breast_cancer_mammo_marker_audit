#!/usr/bin/env python3
"""Validate human marker boxes against metadata and a conservative tissue mask."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

MODEL_SIZE = (224, 224)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def otsu_threshold(array: np.ndarray) -> int:
    histogram = np.bincount(array.ravel(), minlength=256).astype(np.float64)
    total = array.size
    bins = np.arange(256, dtype=np.float64)
    weight_background = np.cumsum(histogram)
    weight_foreground = total - weight_background
    mean_background = np.cumsum(histogram * bins)
    total_mean = mean_background[-1]
    safe_bg = np.maximum(weight_background, 1.0)
    safe_fg = np.maximum(weight_foreground, 1.0)
    between = (total_mean * safe_bg - mean_background * total) ** 2 / (safe_bg * safe_fg)
    between[(weight_background == 0) | (weight_foreground == 0)] = 0
    return int(np.argmax(between))


def conservative_tissue_masks(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(path) as opened:
        original = opened.convert("L")
        width, height = original.size
        scale = min(1.0, 768.0 / max(width, height))
        small = original.resize(
            (max(32, round(width * scale)), max(32, round(height * scale))),
            Image.Resampling.LANCZOS,
        )
    array = np.asarray(small, dtype=np.uint8)
    foreground = array > otsu_threshold(array)
    labels, count = ndi.label(foreground)
    tissue = np.zeros_like(foreground, dtype=bool)
    if count:
        areas = np.bincount(labels.ravel())
        areas[0] = 0
        tissue = labels == int(np.argmax(areas))
    tissue = ndi.binary_dilation(tissue, iterations=3)
    native = np.asarray(Image.fromarray(tissue.astype(np.uint8) * 255).resize(
        (width, height), Image.Resampling.NEAREST
    )) > 0
    model = np.asarray(Image.fromarray(tissue.astype(np.uint8) * 255).resize(
        MODEL_SIZE, Image.Resampling.NEAREST
    )) > 0
    return native, model


def parse_bbox(value: str, width: int, height: int, candidate_id: str) -> tuple[int, int, int, int]:
    try:
        coords = tuple(int(part.strip()) for part in value.split(","))
    except Exception as exc:
        raise ValueError(f"{candidate_id}: review_bbox_manual_xyxy must be four comma-separated integers") from exc
    if len(coords) != 4:
        raise ValueError(f"{candidate_id}: review_bbox_manual_xyxy must contain x0,y0,x1,y1")
    x0, y0, x1, y1 = coords
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"{candidate_id}: manual box {coords} is outside image dimensions {width}x{height}")
    return coords


def norm(value: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", (value or "").upper())


def has_meaningful_token(text: str, token: str, side: bool = False) -> bool:
    upper = (text or "").upper()
    if side:
        token = token.upper()
        long_form = "LEFT" if token in {"L", "LEFT"} else "RIGHT"
        short = "L" if long_form == "LEFT" else "R"
        return bool(re.search(rf"\b(?:{short}|{long_form})\b", upper))
    token = token.upper()
    return bool(re.search(rf"\b{re.escape(token)}\b", upper))


def yes(value: str) -> bool:
    return (value or "").strip().lower() in {"yes", "y", "true", "1"}


def no(value: str) -> bool:
    return (value or "").strip().lower() in {"no", "n", "false", "0"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--review-csv", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("runs/stage1/frozen_image_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage2/review_lock"))
    args = parser.parse_args()
    started = time.monotonic()
    data_root = args.data_root.expanduser().resolve()
    review_path = args.review_csv.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if data_root == output_dir or data_root in output_dir.parents:
        raise ValueError("Review outputs must be outside the read-only dataset root.")
    if not review_path.is_file():
        raise FileNotFoundError(f"Completed review CSV not found: {review_path}")

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen Stage 1 manifest missing: {manifest_path}")
    rows = read_csv(review_path)
    pending = [row.get("candidate_id", "") for row in rows
               if row.get("on_review_sheet", "").strip().lower() in {"true", "1", "yes"}
               and row.get("review_decision", "").strip().lower() not in {"include", "exclude"}]
    if pending:
        raise ValueError(f"Finish review_decision as include/exclude for sheet candidates: {pending}")
    selected = [row for row in rows if row.get("on_review_sheet", "").strip().lower() in {"true", "1", "yes"}]
    if not selected:
        raise ValueError("The CSV has no on_review_sheet candidates.")

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for row in selected:
        candidate_id = row.get("candidate_id", "<unknown>")
        if row["review_decision"].strip().lower() == "exclude":
            rejected.append({"candidate_id": candidate_id, "reason": row.get("rejection_reason", "excluded by reviewer")})
            continue
        required_yes = (
            "review_marker_visible", "review_text_legible", "review_outside_tissue", "review_bbox_approved"
        )
        if any(not yes(row.get(field, "")) for field in required_yes):
            raise ValueError(f"{candidate_id}: included row must mark {required_yes} as yes")
        if not no(row.get("review_clip_or_annotation", "")):
            raise ValueError(f"{candidate_id}: include only when review_clip_or_annotation is no")
        expected_side = str(row.get("laterality", "")).strip().upper()
        expected_view = str(row.get("view", "")).strip().upper()
        reviewer_side = str(row.get("review_laterality_meaning", "")).strip().upper()
        reviewer_view = str(row.get("review_view_meaning", "")).strip().upper()
        if reviewer_side not in {expected_side, "LEFT" if expected_side == "L" else "RIGHT" if expected_side == "R" else expected_side}:
            raise ValueError(f"{candidate_id}: reviewed laterality {reviewer_side!r} does not match metadata {expected_side!r}")
        if reviewer_view != expected_view:
            raise ValueError(f"{candidate_id}: reviewed view {reviewer_view!r} does not match metadata {expected_view!r}")
        marker_text = row.get("review_marker_text", "")
        if not has_meaningful_token(marker_text, expected_side, side=True):
            raise ValueError(f"{candidate_id}: review_marker_text must visibly include metadata laterality {expected_side!r}")
        if not has_meaningful_token(marker_text, expected_view):
            raise ValueError(f"{candidate_id}: review_marker_text must visibly include metadata view {expected_view!r}")

        width, height = int(row["width"]), int(row["height"])
        bbox = parse_bbox(row.get("review_bbox_manual_xyxy", ""), width, height, candidate_id)
        jpeg_path = data_root / row["jpeg_path"]
        if not jpeg_path.is_file():
            raise FileNotFoundError(f"{candidate_id}: mapped JPEG does not exist: {jpeg_path}")
        tissue_native, tissue_model = conservative_tissue_masks(jpeg_path)
        x0, y0, x1, y1 = bbox
        native_box = np.zeros((height, width), dtype=bool)
        native_box[y0:y1, x0:x1] = True
        native_overlap = float(np.logical_and(native_box, tissue_native).sum() / max(1, native_box.sum()))
        box_model = Image.fromarray(native_box.astype(np.uint8) * 255).resize(MODEL_SIZE, Image.Resampling.NEAREST)
        model_box = np.asarray(box_model) > 0
        model_overlap = float(np.logical_and(model_box, tissue_model).sum() / max(1, model_box.sum()))
        if native_overlap != 0 or model_overlap != 0:
            raise ValueError(
                f"{candidate_id}: manual marker box intersects conservative tissue mask "
                f"(native={native_overlap:.6f}, 224={model_overlap:.6f}); correct or reject it"
            )
        if not model_box.any():
            raise ValueError(f"{candidate_id}: manual marker box disappears at 224x224")
        accepted.append({
            "candidate_id": candidate_id,
            "participant_id": row["participant_id"],
            "jpeg_path": row["jpeg_path"],
            "split": row["split"],
            "binary_label": row["binary_label"],
            "laterality": expected_side,
            "view": expected_view,
            "marker_text": marker_text,
            "bbox_native_xyxy": ",".join(str(value) for value in bbox),
            "tissue_overlap_native": native_overlap,
            "tissue_overlap_224": model_overlap,
            "mask_pixels_at_224": int(model_box.sum()),
            "review_marker_style_family": row.get("review_marker_style_family", ""),
            "review_edit_style_lock": row.get("review_edit_style_lock", ""),
        })

    if len({row["participant_id"] for row in accepted}) != len(accepted):
        raise ValueError("Review sample contains multiple approved images per participant; resolve before locking.")
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = output_dir / "approved_marker_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    for row in accepted:
        candidate = next(item for item in selected if item["candidate_id"] == row["candidate_id"])
        width, height = int(candidate["width"]), int(candidate["height"])
        x0, y0, x1, y1 = (int(value) for value in row["bbox_native_xyxy"].split(","))
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).rectangle((x0, y0, x1 - 1, y1 - 1), fill=255)
        mask.save(mask_dir / f"{row['candidate_id']}_approved.png", optimize=True)

    write_csv(output_dir / "approved_review_boxes.csv", accepted)
    test_rows = read_csv(manifest_path)
    test_participants = len({row["participant_id"] for row in test_rows
                             if row.get("split") == "test" and row.get("analysis_eligible") == "True"})
    precision_n = int(np.ceil((1.96 / 0.15) ** 2))
    report = {
        "status": "development sample review validated; full test localization still pending",
        "review_csv": str(review_path),
        "frozen_manifest": str(manifest_path),
        "accepted_review_sample_images": len(accepted),
        "accepted_review_sample_participants": len({row["participant_id"] for row in accepted}),
        "excluded_review_sample_images": len(rejected),
        "excluded_candidates": rejected,
        "protected_pixel_check": "manual boxes have zero overlap with the conservative tissue segmentation at native and 224x224 resolution",
        "treatment_versions_created": False,
        "test_participant_count_from_stage1": test_participants,
        "planning_requirement_participants": precision_n,
        "test_go_no_go": "not determined: this review sample is development-only; test markers must be localized and checked before model predictions are read",
        "artifacts": {
            "approved_review_boxes": str(output_dir / "approved_review_boxes.csv"),
            "approved_marker_masks": str(mask_dir),
            "report": str(output_dir / "review_validation_report.json"),
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    (output_dir / "review_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("STAGE_2_REVIEW_VALIDATION")
    print(json.dumps(report, indent=2))
    print("END_STAGE_2_REVIEW_VALIDATION")


if __name__ == "__main__":
    main()
