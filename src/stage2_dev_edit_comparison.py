#!/usr/bin/env python3
"""Compare preview marker and sham edits across human-approved development cases."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from stage2_edit_protocol import (
    box_mask,
    l1_magnitudes,
    make_magnitude_matched_sham,
    model_box_mask,
    overlap,
    select_sham_box,
)
from stage2_preview_variants import make_marker_edit
from stage2_validate_review import MODEL_SIZE, conservative_tissue_masks


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fitted_full_with_masks(
    image: Image.Image,
    tissue: np.ndarray,
    marker_box: tuple[int, int, int, int],
    sham_box: tuple[int, int, int, int],
    size: tuple[int, int],
) -> Image.Image:
    width, height = image.size
    fitted = ImageOps.contain(image.convert("L"), size, Image.Resampling.LANCZOS).convert("RGB")
    mask_img = Image.fromarray(tissue.astype(np.uint8) * 255).resize(fitted.size, Image.Resampling.NEAREST)
    green = Image.new("RGB", fitted.size, (30, 220, 130))
    fitted = Image.composite(Image.blend(fitted, green, 0.30), fitted, mask_img)
    scale = min(size[0] / width, size[1] / height)
    d = ImageDraw.Draw(fitted)
    for box, color in ((marker_box, (255, 40, 40)), (sham_box, (255, 170, 0))):
        x0, y0, x1, y1 = box
        d.rectangle((x0 * scale, y0 * scale, x1 * scale, y1 * scale), outline=color, width=2)
    return fitted


def make_comparison_sheet(
    image_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    row_h = 250
    context_w, crop_w, metrics_w = 210, 230, 330
    gap = 8
    width = context_w + crop_w * 4 + metrics_w + gap * 6
    canvas = Image.new("RGB", (width, row_h * len(image_rows)), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=20)
    body_font = ImageFont.load_default(size=15)
    small_font = ImageFont.load_default(size=13)
    for index, item in enumerate(image_rows):
        y = index * row_h
        x = 0
        draw.text((x + 5, y + 5), f"{item['candidate_id']} {item['marker_text']}", fill="black", font=title_font)
        full = fitted_full_with_masks(
            item["original_image"], item["native_tissue"], item["marker_box"], item["sham_box"], (context_w - 12, row_h - 48)
        )
        canvas.paste(full, (x + 6, y + 34))
        d = ImageDraw.Draw(canvas)
        d.text((x + 7, y + row_h - 13), "green tissue · red marker · orange sham", fill="black", font=small_font)
        x += context_w + gap

        crops = [
            ("Original marker", item["original_image"].crop(item["marker_box"])),
            ("Edited marker", item["marker_edit"].crop(item["marker_box"])),
            ("Original sham", item["original_image"].crop(item["sham_box"])),
            ("Edited sham", item["sham_edit"].crop(item["sham_box"])),
        ]
        for label, crop in crops:
            draw.text((x + 5, y + 8), label, fill="black", font=body_font)
            preview = ImageOps.contain(ImageOps.autocontrast(crop), (crop_w - 12, row_h - 44), Image.Resampling.LANCZOS)
            canvas.paste(preview.convert("RGB"), (x + (crop_w - preview.width) // 2, y + 34 + (row_h - 44 - preview.height) // 2))
            x += crop_w + gap

        marker_n = item["marker_magnitude"]
        sham_n = item["sham_magnitude"]
        metrics_text = [
            f"Marker box {item['marker_box']}",
            f"Sham box   {item['sham_box']}",
            f"Marker native: {marker_n['l1_native']:,} L1; {marker_n['changed_native']:,} changed",
            f"Sham native:   {sham_n['l1_native']:,} L1; {sham_n['changed_native']:,} changed",
            f"Native sham/marker L1: {sham_n['ratio_native']:.3f}",
            f"Marker 224: {marker_n['l1_224']:,} L1; {marker_n['changed_224']:,} changed",
            f"Sham 224:   {sham_n['l1_224']:,} L1; {sham_n['changed_224']:,} changed",
            f"224 sham/marker L1: {sham_n['ratio_224']:.3f}",
            f"Tissue overlap N/224 M={item['marker_overlap_native']:.3f}/{item['marker_overlap_224']:.3f}",
            f"Tissue overlap N/224 S={item['sham_overlap_native']:.3f}/{item['sham_overlap_224']:.3f}",
        ]
        for line_no, line in enumerate(metrics_text):
            draw.text((x + 7, y + 12 + line_no * 21), line, fill="black", font=small_font)
        if index < len(image_rows) - 1:
            draw.line((0, y + row_h - 1, width, y + row_h - 1), fill=(150, 150, 150), width=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--review-csv", type=Path, required=True)
    parser.add_argument("--approved-boxes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--match-tolerance", type=float, default=0.20)
    args = parser.parse_args()

    data_root = args.data_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if data_root == output_dir or data_root in output_dir.parents:
        raise ValueError("Development comparison output must be outside the read-only data root")
    table = {row["candidate_id"]: row for row in read_csv(args.review_csv.expanduser().resolve())}
    approved_rows = read_csv(args.approved_boxes.expanduser().resolve())
    results: list[dict[str, Any]] = []
    visuals: list[dict[str, Any]] = []

    for approved in approved_rows:
        candidate_id = approved["candidate_id"]
        review = table[candidate_id]
        if review.get("review_decision", "").strip().lower() != "include":
            raise ValueError(f"{candidate_id} no longer has an include decision in the review table")
        if review.get("split", "").strip().lower() == "test":
            raise ValueError("Development comparison must not read test images")
        if review.get("review_marker_text", "").strip() != approved.get("marker_text", "").strip():
            raise ValueError(f"{candidate_id}: approved marker text disagrees with the completed review table")

        source_path = data_root / review["jpeg_path"]
        original = Image.open(source_path).convert("L")
        width, height = original.size
        marker_box = tuple(int(value) for value in approved["bbox_native_xyxy"].split(","))
        native_tissue, model_tissue = conservative_tissue_masks(source_path)
        sham_box = select_sham_box(original, marker_box, native_tissue, model_tissue)
        marker_edit = make_marker_edit(original, marker_box, approved["marker_text"])
        marker_magnitude = l1_magnitudes(original, marker_edit)
        sham_edit, amplitude, sham_magnitude = make_magnitude_matched_sham(
            original,
            sham_box,
            int(marker_magnitude["l1_native"]),
            int(marker_magnitude["l1_224"]),
            tolerance=args.match_tolerance,
        )

        marker_mask = box_mask(marker_box, (width, height))
        sham_mask = box_mask(sham_box, (width, height))
        marker_model_mask = model_box_mask(marker_box, (width, height))
        sham_model_mask = model_box_mask(sham_box, (width, height))
        marker_native_overlap = overlap(marker_mask, native_tissue)
        marker_224_overlap = overlap(marker_model_mask, model_tissue)
        sham_native_overlap = overlap(sham_mask, native_tissue)
        sham_224_overlap = overlap(sham_model_mask, model_tissue)
        original_array = np.asarray(original, dtype=np.uint8)
        marker_array = np.asarray(marker_edit, dtype=np.uint8)
        sham_array = np.asarray(sham_edit, dtype=np.uint8)
        source_224 = np.asarray(original.resize(MODEL_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
        marker_224 = np.asarray(marker_edit.resize(MODEL_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
        sham_224 = np.asarray(sham_edit.resize(MODEL_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
        model_marker_equal = bool(np.array_equal(source_224[model_tissue], marker_224[model_tissue]))
        model_sham_equal = bool(np.array_equal(source_224[model_tissue], sham_224[model_tissue]))
        native_marker_equal = bool(np.array_equal(original_array[native_tissue], marker_array[native_tissue]))
        native_sham_equal = bool(np.array_equal(original_array[native_tissue], sham_array[native_tissue]))
        sham_keeps_marker = bool(np.array_equal(original_array[marker_mask], sham_array[marker_mask]))
        marker_changed_outside = bool(np.any((original_array != marker_array) & ~marker_mask))
        sham_changed_outside = bool(np.any((original_array != sham_array) & ~sham_mask))

        checks = (
            marker_native_overlap == 0,
            marker_224_overlap == 0,
            sham_native_overlap == 0,
            sham_224_overlap == 0,
            native_marker_equal,
            native_sham_equal,
            model_marker_equal,
            model_sham_equal,
            sham_keeps_marker,
            not marker_changed_outside,
            not sham_changed_outside,
        )
        if not all(checks):
            raise AssertionError(f"{candidate_id}: a tissue-preservation or edit-footprint check failed")

        row: dict[str, Any] = {
            "candidate_id": candidate_id,
            "participant_id": review["participant_id"],
            "split": review["split"],
            "binary_label": review["binary_label"],
            "laterality": review["laterality"],
            "view": review["view"],
            "marker_text": approved["marker_text"],
            "marker_box_xyxy": ",".join(map(str, marker_box)),
            "sham_box_xyxy": ",".join(map(str, sham_box)),
            "sham_amplitude": amplitude,
            "marker_tissue_overlap_native": marker_native_overlap,
            "marker_tissue_overlap_224": marker_224_overlap,
            "sham_tissue_overlap_native": sham_native_overlap,
            "sham_tissue_overlap_224": sham_224_overlap,
            "marker_changed_native": marker_magnitude["changed_native"],
            "sham_changed_native": sham_magnitude["changed_native"],
            "marker_l1_native": marker_magnitude["l1_native"],
            "sham_l1_native": sham_magnitude["l1_native"],
            "marker_mae_native_full_image": marker_magnitude["mae_native"],
            "sham_mae_native_full_image": sham_magnitude["mae_native"],
            "sham_to_marker_l1_ratio_native": sham_magnitude["ratio_native"],
            "marker_changed_224": marker_magnitude["changed_224"],
            "sham_changed_224": sham_magnitude["changed_224"],
            "marker_l1_224": marker_magnitude["l1_224"],
            "sham_l1_224": sham_magnitude["l1_224"],
            "marker_mae_224_full_image": marker_magnitude["mae_224"],
            "sham_mae_224_full_image": sham_magnitude["mae_224"],
            "sham_to_marker_l1_ratio_224": sham_magnitude["ratio_224"],
            "protected_native_marker_equal": native_marker_equal,
            "protected_native_sham_equal": native_sham_equal,
            "protected_224_marker_equal": model_marker_equal,
            "protected_224_sham_equal": model_sham_equal,
            "sham_preserves_original_marker": sham_keeps_marker,
            "text_preserved": approved["marker_text"] == review["review_marker_text"],
        }
        results.append(row)
        visuals.append(
            {
                "candidate_id": candidate_id,
                "marker_text": approved["marker_text"],
                "original_image": original,
                "marker_edit": marker_edit,
                "sham_edit": sham_edit,
                "marker_box": marker_box,
                "sham_box": sham_box,
                "native_tissue": native_tissue,
                "marker_magnitude": marker_magnitude,
                "sham_magnitude": sham_magnitude,
                "marker_overlap_native": marker_native_overlap,
                "marker_overlap_224": marker_224_overlap,
                "sham_overlap_native": sham_native_overlap,
                "sham_overlap_224": sham_224_overlap,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "development_edit_magnitude.csv"
    write_csv(csv_path, results)
    image_path = output_dir / "development_edit_comparison_sheet.png"
    make_comparison_sheet(visuals, image_path)
    report = {
        "status": "development edit comparison passed" if all(
            0.8 <= float(r["sham_to_marker_l1_ratio_native"]) <= 1.2
            and 0.8 <= float(r["sham_to_marker_l1_ratio_224"]) <= 1.2
            for r in results
        ) else "development edit comparison requires revision",
        "cases": len(results),
        "case_ids": [r["candidate_id"] for r in results],
        "matched_l1_ratio_target": [0.8, 1.2],
        "all_protected_pixel_checks_passed": all(
            r["protected_native_marker_equal"]
            and r["protected_native_sham_equal"]
            and r["protected_224_marker_equal"]
            and r["protected_224_sham_equal"]
            and r["sham_preserves_original_marker"]
            for r in results
        ),
        "results_csv": str(csv_path.resolve()),
        "comparison_sheet": str(image_path.resolve()),
        "test_images_or_predictions_read": False,
        "cases_detail": results,
    }
    report_path = output_dir / "development_edit_comparison_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases_detail"}, indent=2))
    for row in results:
        print(
            row["candidate_id"],
            "native ratio", f"{row['sham_to_marker_l1_ratio_native']:.3f}",
            "224 ratio", f"{row['sham_to_marker_l1_ratio_224']:.3f}",
            "protected", row["protected_native_marker_equal"], row["protected_native_sham_equal"],
            row["protected_224_marker_equal"], row["protected_224_sham_equal"],
        )


if __name__ == "__main__":
    main()
