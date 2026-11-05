#!/usr/bin/env python3
"""Build a compact, image-only sheet for ambiguous held-out marker cases."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def fit_gray(source: Image.Image, size: tuple[int, int], resample: Image.Resampling) -> Image.Image:
    gray = source.convert("L")
    fitted = ImageOps.contain(gray, size, method=resample)
    canvas = Image.new("L", size, 255)
    canvas.paste(fitted, ((size[0] - fitted.width) // 2, (size[1] - fitted.height) // 2))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-csv", type=Path, default=Path("runs/stage2/heldout_eligibility_v1/heldout_candidate_review.csv"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage2/heldout_eligibility_v1"))
    args = parser.parse_args()

    rows: list[dict[str, str]] = []
    with args.review_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("review_decision") == "pending" and (
                row.get("review_marker_visible") == "uncertain"
                or row.get("review_meaning_matches") == "uncertain"
            ):
                rows.append({key: row.get(key, "") for key in ("audit_id", "jpeg_path")})

    columns, card_w, card_h = 4, 620, 400
    sheet = Image.new("RGB", (columns * card_w, 38 + ((len(rows) + columns - 1) // columns) * card_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), "Ambiguous held-out cases — image-only review", fill="black", font=load_font(20))
    title_font, corner_font, small_font = load_font(16), load_font(13), load_font(14)

    for idx, row in enumerate(rows):
        case_id = row["audit_id"]
        image_path = args.data_root / row["jpeg_path"]
        with Image.open(image_path) as opened:
            source = opened.convert("L")
        w, h = source.size
        resized = source.resize((224, 224), Image.Resampling.BILINEAR)
        x0, y0 = (idx % columns) * card_w, 38 + (idx // columns) * card_h
        draw.rectangle((x0 + 1, y0 + 1, x0 + card_w - 2, y0 + card_h - 2), outline=(190, 190, 190), width=1)
        draw.text((x0 + 8, y0 + 6), case_id, fill="black", font=title_font)

        main = fit_gray(source, (145, 335), Image.Resampling.BILINEAR)
        sheet.paste(main.convert("RGB"), (x0 + 6, y0 + 38))

        crop_w, crop_h = max(1, int(w * 0.18)), max(1, int(h * 0.18))
        corners = [
            ("TL", (0, 0, crop_w, crop_h)),
            ("TR", (w - crop_w, 0, w, crop_h)),
            ("BL", (0, h - crop_h, crop_w, h)),
            ("BR", (w - crop_w, h - crop_h, w, h)),
        ]
        for j, (label, box) in enumerate(corners):
            cx = x0 + 160 + (j % 2) * 124
            cy = y0 + 38 + (j // 2) * 164
            crop = fit_gray(source.crop(box), (112, 150), Image.Resampling.BILINEAR)
            sheet.paste(crop.convert("RGB"), (cx, cy))
            draw.rectangle((cx, cy, cx + 111, cy + 149), outline=(210, 210, 210), width=1)
            draw.text((cx + 2, cy + 1), label, fill=(210, 0, 0), font=corner_font)

        px, py = x0 + 488, y0 + 138
        preview = fit_gray(resized, (120, 120), Image.Resampling.NEAREST)
        sheet.paste(preview.convert("RGB"), (px, py))
        draw.rectangle((px, py, px + 119, py + 119), outline=(210, 210, 210), width=1)
        draw.text((px, py - 23), "224 view", fill="black", font=small_font)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_path = args.output_dir / "ambiguous_cases_review_sheet_current.png"
    sheet.save(image_path)
    metadata_path = args.output_dir / "ambiguous_cases_review_sheet_current.json"
    metadata_path.write_text(json.dumps({
        "purpose": "Compact image-only follow-up sheet for pending ambiguous cases; no expected side/view, participant class, pathology, or model predictions shown.",
        "reviewer_identity": "Codex AI visual reviewer (GPT-6)",
        "pathology_labels_hidden": True,
        "model_predictions_withheld": True,
        "audit_ids": [row["audit_id"] for row in rows],
        "selection_rule": "pending cases with review_marker_visible=uncertain or review_meaning_matches=uncertain",
        "image": image_path.name,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"image": str(image_path.resolve()), "metadata": str(metadata_path.resolve()), "case_count": len(rows), "audit_ids": [row["audit_id"] for row in rows]}, indent=2))


if __name__ == "__main__":
    main()
