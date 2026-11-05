#!/usr/bin/env python3
"""Build an image-only contact sheet from one contiguous held-out review batch."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def fit_gray(source: Image.Image, size: tuple[int, int]) -> Image.Image:
    fitted = ImageOps.contain(source.convert("L"), size, method=Image.Resampling.BILINEAR)
    canvas = Image.new("L", size, 255)
    canvas.paste(fitted, ((size[0] - fitted.width) // 2, (size[1] - fitted.height) // 2))
    return canvas


def numeric_id(audit_id: str) -> int:
    match = re.fullmatch(r"T(\d{4})", audit_id)
    if not match:
        raise ValueError(f"Unexpected audit_id: {audit_id}")
    return int(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True, help="First audit ID, e.g. T0133")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--review-csv", type=Path, default=Path("runs/stage2/heldout_eligibility_v1/heldout_candidate_review.csv"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage2/heldout_eligibility_v1"))
    args = parser.parse_args()
    start_n = numeric_id(args.start)
    if args.count < 1 or args.count > 48:
        raise ValueError("count must be between 1 and 48")

    # Use only the ID/path fields. Side/view, labels, pathology, and predictions are never rendered.
    with args.review_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = [
            {"audit_id": row["audit_id"], "jpeg_path": row["jpeg_path"]}
            for row in reader
            if start_n <= numeric_id(row["audit_id"]) < start_n + args.count
        ]
    rows.sort(key=lambda row: numeric_id(row["audit_id"]))
    if len(rows) != args.count or [numeric_id(row["audit_id"]) for row in rows] != list(range(start_n, start_n + args.count)):
        raise ValueError(f"Expected {args.count} contiguous cases starting at {args.start}; found {[r['audit_id'] for r in rows]}")

    columns, card_w, card_h, header_h = 4, 720, 430, 42
    sheet = Image.new("RGB", (columns * card_w, header_h + ((len(rows) + columns - 1) // columns) * card_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 9), f"Held-out marker review — image-only contact sheet — {args.start} to {rows[-1]['audit_id']}", fill="black", font=font(22))
    title_font, corner_font = font(17), font(12)

    for idx, row in enumerate(rows):
        case_id = row["audit_id"]
        source_path = args.data_root / row["jpeg_path"]
        with Image.open(source_path) as opened:
            source = opened.convert("L")
        width, height = source.size
        x0 = (idx % columns) * card_w
        y0 = header_h + (idx // columns) * card_h
        draw.rectangle((x0 + 1, y0 + 1, x0 + card_w - 2, y0 + card_h - 2), outline=(185, 185, 185), width=1)
        draw.text((x0 + 9, y0 + 7), case_id, fill="black", font=title_font)

        main = fit_gray(source, (142, 366))
        sheet.paste(main.convert("RGB"), (x0 + 8, y0 + 42))
        crop_w, crop_h = max(1, int(width * 0.18)), max(1, int(height * 0.18))
        corners = [
            ("TL", (0, 0, crop_w, crop_h)),
            ("TR", (width - crop_w, 0, width, crop_h)),
            ("BL", (0, height - crop_h, crop_w, height)),
            ("BR", (width - crop_w, height - crop_h, width, height)),
        ]
        for j, (label, box) in enumerate(corners):
            cx = x0 + 158 + (j % 2) * 172
            cy = y0 + 42 + (j // 2) * 177
            crop = fit_gray(source.crop(box), (164, 164))
            sheet.paste(crop.convert("RGB"), (cx, cy))
            draw.rectangle((cx, cy, cx + 163, cy + 163), outline=(205, 205, 205), width=1)
            draw.text((cx + 3, cy + 2), label, fill=(190, 0, 0), font=corner_font)

        preview = source.resize((224, 224), Image.Resampling.BILINEAR)
        preview = preview.resize((128, 128), Image.Resampling.NEAREST)
        px, py = x0 + 528, y0 + 166
        sheet.paste(preview.convert("RGB"), (px, py))
        draw.rectangle((px, py, px + 127, py + 127), outline=(205, 205, 205), width=1)
        draw.text((px, py - 21), "224 view", fill="black", font=corner_font)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    first, last = rows[0]["audit_id"], rows[-1]["audit_id"]
    image_path = args.output_dir / f"blinded_contact_sheet_{first}_{last}.png"
    sheet.save(image_path)
    metadata_path = image_path.with_suffix(".json")
    metadata_path.write_text(json.dumps({
        "reviewer_identity": "Codex AI visual reviewer (GPT-6)",
        "purpose": "Image-only batch contact sheet; consult expected side/view only after image-first transcription is saved.",
        "pathology_labels_hidden": True,
        "model_predictions_withheld": True,
        "expected_side_view_hidden": True,
        "audit_ids": [row["audit_id"] for row in rows],
        "image": image_path.name,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"image": str(image_path.resolve()), "metadata": str(metadata_path.resolve()), "case_count": len(rows), "audit_ids": [r["audit_id"] for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
