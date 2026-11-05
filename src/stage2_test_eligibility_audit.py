#!/usr/bin/env python3
"""Create a prediction-blind held-out marker eligibility review packet."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from stage2_marker_audit import draw_fit, screen_image


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Refusing to write a headerless empty candidate table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def select_one_per_participant(rows: list[dict[str, str]], seed: int) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("split") == "test" and row.get("analysis_eligible", "").lower() == "true":
            grouped[row["participant_id"]].append(row)
    selected = []
    for participant_id, options in grouped.items():
        def key(row: dict[str, str]) -> tuple[str, str]:
            identity = f"{seed}|{participant_id}|{row['jpeg_path']}".encode("utf-8")
            return hashlib.sha256(identity).hexdigest(), row["jpeg_path"]

        selected.append(min(options, key=key))
    return sorted(selected, key=lambda row: row["participant_id"])


def pathology_by_participant(rows: list[dict[str, str]]) -> tuple[dict[str, int], set[str]]:
    labels: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        if row.get("split") == "test" and row.get("analysis_eligible", "").lower() == "true":
            labels[row["participant_id"]].add(int(row["binary_label"]))
    assigned = {pid: max(values) for pid, values in labels.items()}
    mixed = {pid for pid, values in labels.items() if len(values) > 1}
    return assigned, mixed


def draw_review_packet(rows: list[dict[str, Any]], data_root: Path, out_dir: Path,
                       per_page: int = 12, prefix: str = "heldout_review_sheet",
                       hide_metadata: bool = False) -> list[str]:
    card_w, card_h = 520, 300
    columns = 4
    pages: list[str] = []
    font = ImageFont.load_default()
    for start in range(0, len(rows), per_page):
        page_rows = rows[start:start + per_page]
        page_index = start // per_page + 1
        page = Image.new("RGB", (columns * card_w, math.ceil(len(page_rows) / columns) * card_h), "white")
        for idx, rec in enumerate(page_rows):
            gx, gy = (idx % columns) * card_w, (idx // columns) * card_h
            card = Image.new("RGB", (card_w - 8, card_h - 8), (248, 248, 248))
            d = ImageDraw.Draw(card)
            header = rec["audit_id"] if hide_metadata else f"{rec['audit_id']}  {rec['participant_id']}  {rec['laterality']} {rec['view']}"
            d.text((5, 4), header, fill="black", font=font)
            d.text((5, 18), f"auto-zone={rec['zone']} score={rec['edge_score']}  bbox={rec['bbox_native_xyxy']}", fill=(130, 0, 0), font=font)
            with Image.open(data_root / rec["jpeg_path"]) as opened:
                original = opened.convert("L")
                full = draw_fit(original, (105, 242)).convert("RGB")
                width, height = original.size
                boxes = {
                    "TL": (0, 0, round(width * .30), round(height * .25)),
                    "TR": (round(width * .70), 0, width, round(height * .25)),
                    "BL": (0, round(height * .75), round(width * .30), height),
                    "BR": (round(width * .70), round(height * .75), width, height),
                }
                corners = {name: draw_fit(ImageOps.autocontrast(original.crop(box)), (187, 104)).convert("RGB")
                           for name, box in boxes.items()}
                bbox = tuple(int(v) for v in rec["bbox_native_xyxy"].split(","))
                scale = min(105 / width, 242 / height)
                fitted_w, fitted_h = round(width * scale), round(height * scale)
                bx0, by0, bx1, by1 = bbox
                pad_x, pad_y = (105 - fitted_w) // 2, (242 - fitted_h) // 2
                full_draw = ImageDraw.Draw(full)
                full_draw.rectangle((pad_x + round(bx0 * scale), pad_y + round(by0 * scale),
                                     pad_x + round(bx1 * scale), pad_y + round(by1 * scale)),
                                    outline=(255, 0, 0), width=2)
            card.paste(full, (5, 43))
            positions = {"TL": (120, 43), "TR": (311, 43), "BL": (120, 150), "BR": (311, 150)}
            for name, crop in corners.items():
                px, py = positions[name]
                card.paste(crop, (px, py))
                ImageDraw.Draw(card).rectangle((px, py, px + 186, py + 103), outline=(120, 120, 120), width=1)
                ImageDraw.Draw(card).text((px + 2, py + 2), name, fill=(220, 0, 0), font=font)
            d.text((5, 270), f"proposal native/model overlap={rec['tissue_overlap_native']}/{rec['tissue_overlap_224']}; auto box is unapproved", fill=(100, 0, 0), font=font)
            page.paste(card, (gx + 4, gy + 4))
        path = out_dir / f"{prefix}_{page_index:02d}.png"
        page.save(path, optimize=True)
        pages.append(str(path.resolve()))
    return pages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("runs/stage1/frozen_image_manifest.csv"))
    parser.add_argument("--protocol-lock", type=Path, default=Path("runs/stage2/protocol_lock_v1.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage2/heldout_eligibility_v1"))
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    lock_path = args.protocol_lock.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    if data_root == out_dir or data_root in out_dir.parents:
        raise ValueError("Held-out audit outputs must stay outside the read-only raw dataset.")
    if not lock_path.is_file():
        raise FileNotFoundError(f"Protocol lock missing: {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("protocol_id") != "same-mammogram-different-marker-v1" or lock.get("held_out_predictions_read") is not False:
        raise ValueError("Protocol lock is not the expected prediction-blind v1 lock")
    rows = read_csv(manifest_path)
    test_rows = [row for row in rows if row.get("split") == "test" and row.get("analysis_eligible", "").lower() == "true"]
    labels, mixed_ids = pathology_by_participant(test_rows)
    seed = int(lock["held_out_eligibility"]["selection_seed"])
    selected = select_one_per_participant(test_rows, seed)
    if len(selected) != len(labels):
        raise RuntimeError("Deterministic participant selection did not produce one image per participant")

    out_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    for index, row in enumerate(selected, start=1):
        path = data_root / row["jpeg_path"]
        if not path.is_file():
            raise FileNotFoundError(f"Held-out image missing from frozen manifest: {path}")
        feature = screen_image(path)
        candidates.append({
            "audit_id": f"T{index:04d}",
            "participant_id": row["participant_id"],
            "jpeg_path": row["jpeg_path"],
            "selection_sha256": hashlib.sha256(f"{seed}|{row['participant_id']}|{row['jpeg_path']}".encode()).hexdigest(),
            "selected_row_binary_label": row["binary_label"],
            "participant_class": labels[row["participant_id"]],
            "participant_has_mixed_labels": row["participant_id"] in mixed_ids,
            "laterality": row["laterality"],
            "view": row["view"],
            "split": row["split"],
            "width": feature["width"],
            "height": feature["height"],
            "zone": feature["zone"],
            "edge_score": feature["score"],
            "tissue_fraction_in_zone": feature["tissue_fraction_in_zone"],
            "tissue_overlap_native": feature["proposed_mask_tissue_overlap_native"],
            "tissue_overlap_224": feature["proposed_mask_tissue_overlap_224"],
            "mask_pixels_at_224": feature["mask_pixels_at_224"],
            "bbox_native_xyxy": ",".join(map(str, feature["bbox_native_xyxy"])),
            "review_marker_visible": "pending",
            "review_marker_text": "",
            "review_meaning_matches": "pending",
            "review_box_xyxy": "",
            "review_box_off_tissue_native_224": "pending",
            "review_legible_224": "pending",
            "review_clip_or_annotation": "pending",
            "review_sham_box_xyxy": "",
            "review_sham_magnitude_pass": "pending",
            "review_decision": "pending",
            "rejection_reason": "",
        })
    csv_path = out_dir / "heldout_candidate_review.csv"
    write_csv(csv_path, candidates)
    sheets = draw_review_packet(candidates, data_root, out_dir)
    class_counts = Counter(labels.values())
    auto_zero_native_by_class = Counter(
        int(r["participant_class"]) for r in candidates if float(r["tissue_overlap_native"]) == 0
    )
    auto_zero_both_by_class = Counter(
        int(r["participant_class"]) for r in candidates
        if float(r["tissue_overlap_native"]) == 0 and float(r["tissue_overlap_224"]) == 0
    )
    report = {
        "status": "prediction-blind candidate screen complete; all marker decisions pending independent review",
        "protocol_lock": str(lock_path),
        "frozen_manifest": str(manifest_path),
        "data_root": str(data_root),
        "test_images_in_manifest": len(test_rows),
        "distinct_test_participants": len(labels),
        "selected_one_image_per_participant": len(candidates),
        "participant_class_counts_before_marker_eligibility": {str(k): class_counts.get(k, 0) for k in (0, 1)},
        "eligibility_decisions_by_class": {
            str(k): {"confirmed_eligible": 0, "pending_review": class_counts.get(k, 0)} for k in (0, 1)
        },
        "participants_with_mixed_test_labels": len(mixed_ids),
        "automated_screen_zero_overlap_proposals_native": sum(float(r["tissue_overlap_native"]) == 0 for r in candidates),
        "automated_screen_zero_overlap_proposals_224": sum(float(r["tissue_overlap_224"]) == 0 for r in candidates),
        "automated_screen_zero_overlap_proposals_both_resolutions": sum(
            float(r["tissue_overlap_native"]) == 0 and float(r["tissue_overlap_224"]) == 0 for r in candidates
        ),
        "automated_zero_overlap_proposals_by_class": {
            str(k): {"native": auto_zero_native_by_class.get(k, 0),
                     "native_and_224": auto_zero_both_by_class.get(k, 0)} for k in (0, 1)
        },
        "eligible_participants_confirmed": 0,
        "eligible_participants_pending_review": len(candidates),
        "planning_target": {"total": 171, "minimum_per_class": 30},
        "test_predictions_read": False,
        "artifacts": {"candidate_csv": str(csv_path.resolve()), "review_sheets": sheets},
    }
    (out_dir / "heldout_eligibility_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("HELDOUT_ELIGIBILITY_AUDIT")
    print(json.dumps(report, indent=2))
    print("END_HELDOUT_ELIGIBILITY_AUDIT")


if __name__ == "__main__":
    main()
