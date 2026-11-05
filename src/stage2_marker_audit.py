#!/usr/bin/env python3
"""Development-only marker feasibility screen; all proposed edits remain unapproved drafts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage as ndi


MODEL_SIZE = (224, 224)
PLANNING_CI_HALF_WIDTH = 0.15
PLANNING_WORST_CASE_SD = 1.0  # Paired endpoint lies in [-1, 1]; SD is bounded by 1.
MIN_PER_PATHOLOGY_CLASS = 30


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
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


def connected_component_boxes(binary: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    labels, count = ndi.label(binary)
    if count == 0:
        return []
    objects = ndi.find_objects(labels)
    areas = np.bincount(labels.ravel())
    boxes = []
    for label_id, slices in enumerate(objects, start=1):
        if slices is None:
            continue
        area = int(areas[label_id])
        if area < 2 or area > 1200:
            continue
        y0, y1 = slices[0].start, slices[0].stop
        x0, x1 = slices[1].start, slices[1].stop
        boxes.append((x0, y0, x1, y1, area))
    return boxes


def screen_image(path: Path) -> dict[str, Any]:
    with Image.open(path) as opened:
        original = opened.convert("L")
        width, height = original.size
        scale = min(1.0, 768.0 / max(width, height))
        small_size = (max(32, round(width * scale)), max(32, round(height * scale)))
        small = original.resize(small_size, Image.Resampling.LANCZOS)
    array = np.asarray(small, dtype=np.uint8)
    threshold = otsu_threshold(array)
    tissue_binary = array > threshold
    labels, n_labels = ndi.label(tissue_binary)
    if n_labels:
        component_sizes = np.bincount(labels.ravel())
        component_sizes[0] = 0
        largest = int(np.argmax(component_sizes))
        tissue = labels == largest
    else:
        tissue = np.zeros_like(array, dtype=bool)
    expanded_tissue = ndi.binary_dilation(tissue, iterations=3)
    sx, sy = width / small_size[0], height / small_size[1]

    grad_x = ndi.sobel(array.astype(np.float32), axis=1)
    grad_y = ndi.sobel(array.astype(np.float32), axis=0)
    edge_strength = np.hypot(grad_x, grad_y)
    edge_threshold = max(18.0, float(np.percentile(edge_strength, 92)))
    edge_map = (edge_strength >= edge_threshold) & ~expanded_tissue
    edge_boxes = connected_component_boxes(edge_map)

    h, w = array.shape
    zones = {
        "top_left": (0, 0, round(w * .26), round(h * .20)),
        "top_center": (round(w * .30), 0, round(w * .70), round(h * .16)),
        "top_right": (round(w * .74), 0, w, round(h * .20)),
        "bottom_left": (0, round(h * .80), round(w * .26), h),
        "bottom_center": (round(w * .30), round(h * .84), round(w * .70), h),
        "bottom_right": (round(w * .74), round(h * .80), w, h),
        "left_center": (0, round(h * .34), round(w * .16), round(h * .66)),
        "right_center": (round(w * .84), round(h * .34), w, round(h * .66)),
    }
    zone_results = []
    for zone_name, (zx0, zy0, zx1, zy1) in zones.items():
        zone_boxes = [box for box in edge_boxes
                      if zx0 <= (box[0] + box[2]) / 2 < zx1
                      and zy0 <= (box[1] + box[3]) / 2 < zy1]
        roi_tissue = tissue[zy0:zy1, zx0:zx1]
        tissue_fraction = float(roi_tissue.mean()) if roi_tissue.size else 1.0
        roi_edge = edge_map[zy0:zy1, zx0:zx1]
        edge_density = float(roi_edge.mean()) if roi_edge.size else 0.0
        small_components = [box for box in zone_boxes if box[4] <= 300]
        score = (min(len(small_components), 12) * 1.0 + min(edge_density * 1000.0, 10.0))
        score *= max(0.0, 1.0 - tissue_fraction)
        zone_results.append({
            "zone": zone_name,
            "bounds_small": [zx0, zy0, zx1, zy1],
            "score": score,
            "tissue_fraction": tissue_fraction,
            "edge_density": edge_density,
            "component_count": len(small_components),
            "components": small_components,
        })
    best = max(zone_results, key=lambda item: item["score"])
    zx0, zy0, zx1, zy1 = best["bounds_small"]
    components = best["components"]
    if components:
        x0 = min(item[0] for item in components)
        y0 = min(item[1] for item in components)
        x1 = max(item[2] for item in components)
        y1 = max(item[3] for item in components)
        pad_x = max(3, round((x1 - x0) * .25))
        pad_y = max(3, round((y1 - y0) * .50))
        x0, y0 = max(zx0, x0 - pad_x), max(zy0, y0 - pad_y)
        x1, y1 = min(zx1, x1 + pad_x), min(zy1, y1 + pad_y)
    else:
        x0, y0 = zx0, zy0
        x1, y1 = zx1, zy1

    bbox_native = [
        max(0, int(math.floor(x0 * sx))), max(0, int(math.floor(y0 * sy))),
        min(width, int(math.ceil(x1 * sx))), min(height, int(math.ceil(y1 * sy))),
    ]
    nx0, ny0, nx1, ny1 = bbox_native
    native_area = max(1, (nx1 - nx0) * (ny1 - ny0))
    tissue_native = np.asarray(
        Image.fromarray((expanded_tissue.astype(np.uint8) * 255), mode="L").resize(
            (width, height), Image.Resampling.NEAREST
        )
    ) > 0
    overlap_native = float(tissue_native[ny0:ny1, nx0:nx1].sum() / native_area)

    # The intended later model resize is a full-frame 224x224 bilinear resize.
    # This audit only checks whether the proposed region survives as at least one input pixel;
    # human review must confirm that the marker itself remains legible.
    mask_small = Image.new("L", (width, height), 0)
    from PIL import ImageDraw
    ImageDraw.Draw(mask_small).rectangle((nx0, ny0, max(nx0, nx1 - 1), max(ny0, ny1 - 1)), fill=255)
    mask_model = mask_small.resize(MODEL_SIZE, Image.Resampling.NEAREST)
    mask_model_pixels = int(np.count_nonzero(np.asarray(mask_model)))
    tissue_model = Image.fromarray((tissue.astype(np.uint8) * 255), mode="L").resize(
        MODEL_SIZE, Image.Resampling.NEAREST
    )
    proposed_model_array = np.asarray(mask_model) > 0
    tissue_model_array = np.asarray(tissue_model) > 0
    overlap_model = float(np.logical_and(proposed_model_array, tissue_model_array).sum()
                          / max(1, proposed_model_array.sum()))

    return {
        "width": width, "height": height,
        "score": round(float(best["score"]), 5),
        "zone": best["zone"],
        "bbox_native_xyxy": bbox_native,
        "bbox_normalized_xyxy": [round(nx0 / width, 6), round(ny0 / height, 6),
                                  round(nx1 / width, 6), round(ny1 / height, 6)],
        "tissue_fraction_in_zone": round(best["tissue_fraction"], 5),
        "proposed_mask_tissue_overlap_native": round(overlap_native, 5),
        "proposed_mask_tissue_overlap_224": round(overlap_model, 5),
        "mask_pixels_at_224": mask_model_pixels,
        "threshold_otsu": threshold,
        "zones": [{key: value for key, value in item.items() if key != "components"}
                  for item in zone_results],
    }


def sample_development(rows: list[dict[str, str]], n_participants: int, seed: int) -> list[dict[str, str]]:
    development = [row for row in rows if row.get("analysis_eligible") == "True"
                   and row.get("split") in {"train", "val"}]
    by_participant: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in development:
        by_participant[row["participant_id"]].append(row)
    labels = {
        pid: max(int(row["binary_label"]) for row in values)
        for pid, values in by_participant.items()
    }
    rng = random.Random(seed)
    n_positive = round(n_participants * sum(labels.values()) / max(1, len(labels)))
    sampled_ids = []
    for label, n in ((1, n_positive), (0, n_participants - n_positive)):
        options = [pid for pid, value in labels.items() if value == label]
        rng.shuffle(options)
        sampled_ids.extend(options[:min(n, len(options))])
    if len(sampled_ids) < n_participants:
        remaining = [pid for pid in labels if pid not in set(sampled_ids)]
        rng.shuffle(remaining)
        sampled_ids.extend(remaining[:n_participants - len(sampled_ids)])
    sampled = []
    for pid in sorted(sampled_ids):
        options = sorted(by_participant[pid], key=lambda row: row["jpeg_path"])
        sampled.append(rng.choice(options))
    return sampled


def draw_fit(image: Image.Image, size: tuple[int, int], background: int = 245) -> Image.Image:
    fitted = ImageOps.contain(image.convert("L"), size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", size, background)
    canvas.paste(fitted, ((size[0] - fitted.width) // 2, (size[1] - fitted.height) // 2))
    return canvas.convert("RGB")


def make_review_sheet(candidates: list[dict[str, Any]], data_root: Path, out_path: Path,
                      review_count: int) -> None:
    chosen = candidates[:review_count]
    card_w, card_h = 500, 280
    cols = 4
    rows = math.ceil(len(chosen) / cols)
    sheet = Image.new("RGB", (cols * card_w, rows * card_h), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for i, record in enumerate(chosen):
        x0, y0 = (i % cols) * card_w, (i // cols) * card_h
        card = Image.new("RGB", (card_w - 8, card_h - 8), (248, 248, 248))
        card_draw = ImageDraw.Draw(card)
        path = data_root / record["jpeg_path"]
        with Image.open(path) as opened:
            original = opened.convert("L")
            full = draw_fit(original, (100, 180))
            w, h = original.size
            boxes = {
                "TL": (0, 0, int(w * .28), int(h * .22)),
                "TR": (int(w * .72), 0, w, int(h * .22)),
                "BL": (0, int(h * .78), int(w * .28), h),
                "BR": (int(w * .72), int(h * .78), w, h),
            }
            corner_previews = {}
            for label, box in boxes.items():
                crop = ImageOps.autocontrast(original.crop(box))
                corner_previews[label] = draw_fit(crop, (132, 76))
            thumbnail = original.resize(MODEL_SIZE, Image.Resampling.BILINEAR)
            model_preview = draw_fit(thumbnail, (84, 84))
        card_draw.text((6, 5), f"{record['candidate_id']}  {record['participant_id']}  {record['laterality']} {record['view']}", fill="black", font=font)
        card_draw.text((6, 18), f"label={record['binary_label']}  auto-zone={record['zone']}  score={record['edge_score']}", fill="black", font=font)
        card.paste(full, (6, 36))
        corner_positions = {"TL": (116, 38), "TR": (254, 38), "BL": (116, 121), "BR": (254, 121)}
        for label, preview in corner_previews.items():
            px, py = corner_positions[label]
            card.paste(preview, (px, py))
            card_draw.rectangle((px, py, px + 131, py + 75), outline=(100, 100, 100), width=1)
            card_draw.text((px + 2, py + 2), label, fill=(200, 0, 0), font=font)
        card.paste(model_preview, (405, 70))
        card_draw.rectangle((404, 69, 490, 155), outline=(0, 0, 180), width=2)
        card_draw.text((404, 158), "224 resize", fill="black", font=font)
        card_draw.text((6, 222), f"proposal tissue overlap: native={record['tissue_overlap_native']}, 224={record['tissue_overlap_224']}", fill="black", font=font)
        card_draw.text((6, 236), f"proposal bbox px: {record['bbox_native_xyxy']}", fill="black", font=font)
        card_draw.text((6, 250), "Confirm marker meaning and tissue boundary; auto box is not approved.", fill=(110, 0, 0), font=font)
        sheet.paste(card, (x0 + 4, y0 + 4))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("runs/stage1/frozen_image_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage2/marker_audit"))
    parser.add_argument("--seed", type=int, default=202608)
    parser.add_argument("--sample-participants", type=int, default=160)
    parser.add_argument("--review-count", type=int, default=24)
    args = parser.parse_args()
    started = time.monotonic()
    data_root = args.data_root.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen Stage 1 manifest missing: {manifest_path}")
    if data_root == output_dir or data_root in output_dir.parents:
        raise ValueError("Audit output must be outside the read-only dataset root.")

    frozen_rows = read_csv(manifest_path)
    sampled = sample_development(frozen_rows, args.sample_participants, args.seed)
    if len(sampled) < 30:
        raise RuntimeError(f"Only {len(sampled)} development participants could be sampled.")

    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = output_dir / "proposed_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    audit_rows = []
    for index, row in enumerate(sampled, start=1):
        jpeg_path = data_root / row["jpeg_path"]
        if not jpeg_path.is_file():
            raise FileNotFoundError(f"Frozen manifest image is missing: {jpeg_path}")
        feature = screen_image(jpeg_path)
        candidate_id = f"M{index:03d}"
        bbox = feature["bbox_native_xyxy"]
        record = {
            "candidate_id": candidate_id,
            "participant_id": row["participant_id"],
            "jpeg_path": row["jpeg_path"],
            "split": row["split"],
            "binary_label": row["binary_label"],
            "laterality": row["laterality"],
            "view": row["view"],
            "width": feature["width"],
            "height": feature["height"],
            "zone": feature["zone"],
            "edge_score": feature["score"],
            "tissue_fraction_in_zone": feature["tissue_fraction_in_zone"],
            "tissue_overlap_native": feature["proposed_mask_tissue_overlap_native"],
            "tissue_overlap_224": feature["proposed_mask_tissue_overlap_224"],
            "mask_pixels_at_224": feature["mask_pixels_at_224"],
            "bbox_native_xyxy": ",".join(str(value) for value in bbox),
            "bbox_normalized_xyxy": ",".join(str(value) for value in feature["bbox_normalized_xyxy"]),
            "proposed_mask_path": "",
            "auto_status": "provisional_edge_texture_candidate",
            "review_marker_visible": "",
            "review_text_legible": "",
            "review_marker_text": "",
            "review_laterality_meaning": "",
            "review_view_meaning": "",
            "review_outside_tissue": "",
            "review_clip_or_annotation": "",
            "review_bbox_approved": "",
            "review_bbox_manual_xyxy": "",
            "review_marker_style_family": "",
            "review_edit_style_lock": "",
            "review_decision": "",
            "review_notes": "",
            "rejection_reason": "needs human review",
        }
        audit_rows.append(record)

    candidates = sorted(audit_rows, key=lambda row: (-float(row["edge_score"]), row["candidate_id"]))
    for priority, record in enumerate(candidates, start=1):
        record["review_priority"] = priority
        record["on_review_sheet"] = priority <= args.review_count
        if priority <= args.review_count:
            bbox = [int(value) for value in record["bbox_native_xyxy"].split(",")]
            mask = Image.new("L", (int(record["width"]), int(record["height"])), 0)
            ImageDraw.Draw(mask).rectangle(
                (bbox[0], bbox[1], max(bbox[0], bbox[2] - 1), max(bbox[1], bbox[3] - 1)),
                fill=255,
            )
            mask_path = mask_dir / f"{record['candidate_id']}_proposal.png"
            mask.save(mask_path, optimize=True)
            record["proposed_mask_path"] = str(mask_path)
    # The candidate records already contain these fields after priority assignment.
    # Keeping names unique is important because DictReader otherwise hides duplicates.
    review_fields = list(audit_rows[0])
    write_csv(output_dir / "development_review_table.csv", candidates, review_fields)

    top_candidates = candidates[:args.review_count]
    make_review_sheet(top_candidates, data_root, output_dir / "marker_review_sheet.png", args.review_count)

    # Summarize the precision rule before predictions exist. The primary outcome is bounded in [-1, 1].
    z = 1.96
    n_required = math.ceil((z * PLANNING_WORST_CASE_SD / PLANNING_CI_HALF_WIDTH) ** 2)
    test_rows = [row for row in frozen_rows if row.get("split") == "test" and row.get("analysis_eligible") == "True"]
    test_participant_labels = defaultdict(list)
    for row in test_rows:
        test_participant_labels[row["participant_id"]].append(int(row["binary_label"]))
    max_test_participants = len(test_participant_labels)

    report = {
        "status": "automated screen complete; marker/tissue decisions pending human review",
        "data_root": str(data_root),
        "development_manifest": str(manifest_path),
        "seed": args.seed,
        "sampled_unique_development_participants": len(sampled),
        "sampled_records_by_label": dict(__import__("collections").Counter(row["binary_label"] for row in sampled)),
        "candidate_review_table_rows": len(audit_rows),
        "review_sheet_candidate_count": len(top_candidates),
        "candidate_counts_by_zone": dict(__import__("collections").Counter(row["zone"] for row in audit_rows)),
        "proposed_masks_with_no_detected_tissue_overlap_at_native": sum(float(row["tissue_overlap_native"]) == 0 for row in audit_rows),
        "proposed_masks_with_no_detected_tissue_overlap_at_224": sum(float(row["tissue_overlap_224"]) == 0 for row in audit_rows),
        "candidate_markers_confirmed": 0,
        "usable_participants_confirmed": 0,
        "treatment_versions_created": False,
        "treatment_versions_reason": "Human review is required to confirm marker meaning and approve complete off-tissue bounding boxes; no image variants were written.",
        "go_no_go_rule": {
            "primary_endpoint": "participant-level mean(|edited-original| - |sham-original|)",
            "planning_ci_half_width_target": PLANNING_CI_HALF_WIDTH,
            "paired_outcome_bounds": [-1.0, 1.0],
            "planning_sd_bound": PLANNING_WORST_CASE_SD,
            "minimum_eligible_test_participants_for_precision": n_required,
            "minimum_participants_per_pathology_class": MIN_PER_PATHOLOGY_CLASS,
            "go": "human-reviewed eligible test participants >= 171 and >= 30 per binary pathology class; otherwise report feasibility/precision limits and do not make confirmatory claims",
            "max_test_participants_available": max_test_participants,
        },
        "protected_pixel_check": "not passable until a human confirms or corrects the marker bbox and breast-tissue boundary; proposals have zero detected overlap only when the saved mask does not overlap the conservative automated tissue mask",
        "review_completion_fields": [
            "review_marker_visible", "review_text_legible", "review_marker_text",
            "review_laterality_meaning", "review_view_meaning", "review_outside_tissue",
            "review_clip_or_annotation", "review_bbox_approved", "review_bbox_manual_xyxy",
            "review_decision", "rejection_reason", "review_notes",
        ],
        "saved_artifacts": {
            "review_sheet": str(output_dir / "marker_review_sheet.png"),
            "review_table": str(output_dir / "development_review_table.csv"),
            "proposed_masks_dir": str(mask_dir),
            "audit_report": str(output_dir / "marker_audit_report.json"),
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    (output_dir / "marker_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
