#!/usr/bin/env python3
"""Create a preview-only marker edit and matched background sham for a reviewed case.

This script writes PNG variants under the requested output directory. It never
modifies the source JPEG or reads test images. The edit style is a preview
proposal and is not a locked treatment protocol.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from stage2_edit_protocol import (
    l1_magnitudes,
    make_magnitude_matched_sham,
    select_sham_box,
)
from stage2_validate_review import MODEL_SIZE, conservative_tissue_masks


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        return list(csv.DictReader(handle))


def parse_bbox(value: str, width: int, height: int, label: str) -> tuple[int, int, int, int]:
    try:
        box = tuple(int(part.strip()) for part in value.split(","))
    except Exception as exc:
        raise ValueError(f"{label} must be four comma-separated integers") from exc
    if len(box) != 4:
        raise ValueError(f"{label} must be x0,y0,x1,y1")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"{label} {box} is outside image size {width}x{height}")
    return box


def box_mask(box: tuple[int, int, int, int], size: tuple[int, int]) -> np.ndarray:
    width, height = size
    mask = np.zeros((height, width), dtype=bool)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = True
    return mask


def overlap(mask: np.ndarray, protected: np.ndarray) -> float:
    return float(np.logical_and(mask, protected).sum() / max(1, mask.sum()))


def font_for_text(text: str, width: int, height: int) -> ImageFont.FreeTypeFont:
    for size in range(min(height, 120), 15, -1):
        font = ImageFont.load_default(size=size)
        left, top, right, bottom = font.getbbox(text)
        if right - left <= width - 24 and bottom - top <= height - 24:
            return font
    raise ValueError("The reviewed marker text does not fit in the approved box")


def background_median(image: np.ndarray, box: tuple[int, int, int, int], pad: int = 16) -> int:
    x0, y0, x1, y1 = box
    height, width = image.shape
    ax0, ay0 = max(0, x0 - pad), max(0, y0 - pad)
    ax1, ay1 = min(width, x1 + pad), min(height, y1 + pad)
    ring = image[ay0:ay1, ax0:ax1].copy()
    ring_mask = np.ones(ring.shape, dtype=bool)
    ix0, iy0 = x0 - ax0, y0 - ay0
    ix1, iy1 = x1 - ax0, y1 - ay0
    ring_mask[iy0:iy1, ix0:ix1] = False
    values = ring[ring_mask]
    if values.size == 0:
        raise ValueError("Could not sample the approved box's surrounding background")
    return int(np.rint(np.median(values)))


def make_marker_edit(original: Image.Image, box: tuple[int, int, int, int], text: str) -> Image.Image:
    result = original.copy()
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    base = np.asarray(original, dtype=np.uint8)
    fill = background_median(base, box)
    draw = ImageDraw.Draw(result)
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=fill)
    font = font_for_text(text, width, height)
    left, top, right, bottom = font.getbbox(text)
    text_w, text_h = right - left, bottom - top
    tx = x0 + (width - text_w) // 2 - left
    ty = y0 + (height - text_h) // 2 - top
    draw.text((tx, ty), text, font=font, fill=255)
    return result


def make_preview(
    variants: list[tuple[str, Image.Image, tuple[int, int, int, int], str]],
    marker_text: str,
    candidate_id: str,
    output_path: Path,
) -> None:
    col_w, full_h, crop_h, model_h = 450, 700, 380, 245
    canvas = Image.new("RGB", (col_w * 3, 80 + full_h + crop_h + model_h + 40), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=24)
    small = ImageFont.load_default(size=16)
    draw.text((18, 14), f"{candidate_id}: original / marker-edited / sham-edited preview", fill="black", font=font)
    for index, (label, image, zoom_box, zoom_label) in enumerate(variants):
        x = index * col_w
        draw.text((x + 12, 50), label, fill="black", font=font)
        full = ImageOps.contain(image, (col_w - 24, full_h - 12), Image.Resampling.LANCZOS)
        canvas.paste(full.convert("RGB"), (x + (col_w - full.width) // 2, 82))
        draw.text((x + 12, 82 + full_h - 2), zoom_label, fill=(95, 45, 0), font=small)
        crop = ImageOps.autocontrast(image.crop(zoom_box))
        zoom = ImageOps.contain(crop, (col_w - 24, crop_h - 10), Image.Resampling.LANCZOS)
        canvas.paste(zoom.convert("RGB"), (x + (col_w - zoom.width) // 2, 82 + full_h + 20))
        model = image.resize(MODEL_SIZE, Image.Resampling.BILINEAR).convert("RGB")
        model.thumbnail((model_h, model_h), Image.Resampling.LANCZOS)
        model_y = 82 + full_h + 20 + crop_h + 25
        canvas.paste(model, (x + (col_w - model.width) // 2, model_y))
        draw.rectangle(
            (x + (col_w - model.width) // 2 - 2, model_y - 2,
             x + (col_w - model.width) // 2 + model.width + 1,
             model_y + model.height + 1),
            outline=(70, 70, 70),
            width=1,
        )
        draw.text((x + 12, model_y + model.height + 8), "224×224 bilinear model input", fill="black", font=small)
    canvas.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--review-csv", type=Path, required=True)
    parser.add_argument("--approved-boxes", type=Path, required=True)
    parser.add_argument("--candidate-id", default="M007")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sham-box", default="auto", help="x0,y0,x1,y1 or auto-select a blank off-tissue box")
    args = parser.parse_args()

    data_root = args.data_root.expanduser().resolve()
    review_path = args.review_csv.expanduser().resolve()
    approved_path = args.approved_boxes.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if data_root == output_dir or data_root in output_dir.parents:
        raise ValueError("Preview outputs must be outside the read-only dataset root")

    review_rows = read_csv(review_path)
    approved_rows = read_csv(approved_path)
    review = next((row for row in review_rows if row.get("candidate_id") == args.candidate_id), None)
    approved = next((row for row in approved_rows if row.get("candidate_id") == args.candidate_id), None)
    if review is None or approved is None:
        raise ValueError(f"{args.candidate_id} must exist in both the review table and approved boxes")
    if review.get("review_decision", "").strip().lower() != "include":
        raise ValueError(f"{args.candidate_id} is not human-approved for inclusion")
    if review.get("split", "").strip().lower() == "test":
        raise ValueError("Preview generation is limited to development images; test images are locked")
    marker_text = review.get("review_marker_text", "").strip()
    if not marker_text or marker_text != approved.get("marker_text", "").strip():
        raise ValueError("Approved box text and reviewer-confirmed marker text do not match")

    source_path = (data_root / review["jpeg_path"]).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Review image is missing: {source_path}")
    source_sha256_before = hashlib.sha256(source_path.read_bytes()).hexdigest()
    original = Image.open(source_path).convert("L")
    width, height = original.size
    marker_box = parse_bbox(approved["bbox_native_xyxy"], width, height, "approved marker box")
    native_tissue, model_tissue = conservative_tissue_masks(source_path)
    if args.sham_box.strip().lower() == "auto":
        sham_box = select_sham_box(original, marker_box, native_tissue, model_tissue)
    else:
        sham_box = parse_bbox(args.sham_box, width, height, "sham box")
    if np.any(box_mask(marker_box, (width, height)) & box_mask(sham_box, (width, height))):
        raise ValueError("Sham patch overlaps the approved marker box")

    marker_mask = box_mask(marker_box, (width, height))
    sham_mask = box_mask(sham_box, (width, height))
    marker_native_overlap = overlap(marker_mask, native_tissue)
    sham_native_overlap = overlap(sham_mask, native_tissue)

    marker_edit = make_marker_edit(original, marker_box, marker_text)
    marker_magnitude = l1_magnitudes(original, marker_edit)
    sham_edit, sham_amplitude, sham_magnitude = make_magnitude_matched_sham(
        original,
        sham_box,
        int(marker_magnitude["l1_native"]),
        int(marker_magnitude["l1_224"]),
    )
    original_array = np.asarray(original, dtype=np.uint8)
    marker_array = np.asarray(marker_edit, dtype=np.uint8)
    sham_array = np.asarray(sham_edit, dtype=np.uint8)
    if original_array.shape != marker_array.shape or original_array.shape != sham_array.shape:
        raise AssertionError("A variant changed the source image dimensions")

    marker_changed = np.any(original_array != marker_array, axis=0) if original_array.ndim == 3 else original_array != marker_array
    sham_changed = np.any(original_array != sham_array, axis=0) if original_array.ndim == 3 else original_array != sham_array
    if np.any(marker_changed & ~marker_mask):
        raise AssertionError("Marker edit changed pixels outside its approved box")
    if np.any(sham_changed & ~sham_mask):
        raise AssertionError("Sham edit changed pixels outside its sham box")

    model_marker_mask = np.asarray(
        Image.fromarray(marker_mask.astype(np.uint8) * 255).resize(MODEL_SIZE, Image.Resampling.NEAREST)
    ) > 0
    model_sham_mask = np.asarray(
        Image.fromarray(sham_mask.astype(np.uint8) * 255).resize(MODEL_SIZE, Image.Resampling.NEAREST)
    ) > 0
    model_marker_overlap = overlap(model_marker_mask, model_tissue)
    model_sham_overlap = overlap(model_sham_mask, model_tissue)
    if marker_native_overlap or model_marker_overlap or sham_native_overlap or model_sham_overlap:
        raise ValueError(
            "An edit box intersects the conservative protected tissue mask "
            f"(marker native={marker_native_overlap:.8f}, 224={model_marker_overlap:.8f}; "
            f"sham native={sham_native_overlap:.8f}, 224={model_sham_overlap:.8f})"
        )

    original_224 = np.asarray(original.resize(MODEL_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
    marker_224 = np.asarray(marker_edit.resize(MODEL_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
    sham_224 = np.asarray(sham_edit.resize(MODEL_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
    native_marker_equal = bool(np.array_equal(original_array[native_tissue], marker_array[native_tissue]))
    native_sham_equal = bool(np.array_equal(original_array[native_tissue], sham_array[native_tissue]))
    model_marker_equal = bool(np.array_equal(original_224[model_tissue], marker_224[model_tissue]))
    model_sham_equal = bool(np.array_equal(original_224[model_tissue], sham_224[model_tissue]))
    sham_marker_equal = bool(np.array_equal(original_array[marker_mask], sham_array[marker_mask]))
    if not all((native_marker_equal, native_sham_equal, model_marker_equal, model_sham_equal)):
        raise AssertionError(
            "Protected breast pixels changed: "
            f"native marker={native_marker_equal}, native sham={native_sham_equal}, "
            f"224 marker={model_marker_equal}, 224 sham={model_sham_equal}"
        )
    if not sham_marker_equal:
        raise AssertionError("The sham edit changed pixels inside the approved marker box")

    output_dir.mkdir(parents=True, exist_ok=True)
    original_out = output_dir / f"{args.candidate_id}_original.png"
    marker_out = output_dir / f"{args.candidate_id}_marker_edited.png"
    sham_out = output_dir / f"{args.candidate_id}_sham_edited.png"
    original.save(original_out)
    marker_edit.save(marker_out)
    sham_edit.save(sham_out)
    saved_original = np.asarray(Image.open(original_out).convert("L"), dtype=np.uint8)
    if not np.array_equal(saved_original, original_array):
        raise AssertionError("Lossless original PNG copy differs from the source pixels")

    preview_path = output_dir / f"{args.candidate_id}_preview_triptych.png"
    make_preview(
        [
            ("Original", original, marker_box, "Original marker box"),
            ("Marker-edited", marker_edit, marker_box, f"Rendered text: {marker_text}"),
            ("Sham-edited", sham_edit, sham_box, "Background sham patch; marker unchanged"),
        ],
        marker_text,
        args.candidate_id,
        preview_path,
    )
    source_sha256_after = hashlib.sha256(source_path.read_bytes()).hexdigest()
    source_unchanged = source_sha256_before == source_sha256_after
    if not source_unchanged:
        raise AssertionError("Raw source JPEG hash changed during preview generation")
    report: dict[str, Any] = {
        "status": "preview variants created; not a locked intervention protocol",
        "candidate_id": args.candidate_id,
        "participant_id": review.get("participant_id"),
        "split": review.get("split"),
        "source_jpeg": str(source_path),
        "source_sha256": source_sha256_before,
        "source_sha256_after_generation": source_sha256_after,
        "source_dimensions": [width, height],
        "reviewer_confirmed_marker_text": marker_text,
        "marker_edit": "erase approved marker box using median surrounding background and render the same text horizontally in Pillow's bundled scalable sans-serif font",
        "marker_box_xyxy": list(marker_box),
        "sham_edit": "add a smooth, feathered, low-frequency background perturbation in a blank off-tissue box; amplitude is tuned to match marker-edit L1 at native and 224x224 resolutions; original marker remains unchanged",
        "sham_box_xyxy": list(sham_box),
        "marker_box_tissue_overlap_native": marker_native_overlap,
        "marker_box_tissue_overlap_224": model_marker_overlap,
        "sham_box_tissue_overlap_native": sham_native_overlap,
        "sham_box_tissue_overlap_224": model_sham_overlap,
        "sham_amplitude": sham_amplitude,
        "marker_edit_magnitude": marker_magnitude,
        "sham_edit_magnitude": sham_magnitude,
        "protected_breast_pixels_equal_native": {
            "marker_edited": native_marker_equal,
            "sham_edited": native_sham_equal,
        },
        "protected_breast_pixels_equal_224_bilinear": {
            "marker_edited": model_marker_equal,
            "sham_edited": model_sham_equal,
        },
        "sham_preserves_original_marker_pixels": sham_marker_equal,
        "changed_pixel_counts_native": {
            "marker_edited": int(marker_changed.sum()),
            "sham_edited": int(sham_changed.sum()),
        },
        "artifacts": {
            "original": str(original_out.resolve()),
            "marker_edited": str(marker_out.resolve()),
            "sham_edited": str(sham_out.resolve()),
            "triptych_preview": str(preview_path.resolve()),
        },
        "test_set_read": False,
        "raw_source_modified": not source_unchanged,
    }
    report_path = output_dir / f"{args.candidate_id}_preview_verification.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
