#!/usr/bin/env python3
"""Render pathology-blinded held-out review panels without editing review decisions."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        return sorted(list(csv.DictReader(handle)), key=lambda row: row["audit_id"])


def fitted(image: Image.Image, size: tuple[int, int], background: int = 245) -> tuple[Image.Image, float, int, int]:
    gray = image.convert("L")
    scale = min(size[0] / gray.width, size[1] / gray.height)
    new_size = (max(1, round(gray.width * scale)), max(1, round(gray.height * scale)))
    resized = gray.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", size, background)
    offset = ((size[0] - new_size[0]) // 2, (size[1] - new_size[1]) // 2)
    canvas.paste(resized, offset)
    return canvas.convert("RGB"), scale, offset[0], offset[1]


def render_grid_crop(image: Image.Image, box: tuple[int, int, int, int], size: tuple[int, int],
                     *, step: int = 250) -> Image.Image:
    x0, y0, x1, y1 = box
    crop = ImageOps.autocontrast(image.crop(box).convert("L"))
    output, scale, _, _ = fitted(crop, size)
    draw = ImageDraw.Draw(output, "RGBA")
    font = ImageFont.load_default()
    # Coordinate lines are in source-image pixels, with the crop origin shown in the labels.
    first_x = math.ceil(x0 / step) * step
    for source_x in range(first_x, x1, step):
        px = round((source_x - x0) * scale + (size[0] - crop.width * scale) / 2)
        draw.line((px, 0, px, size[1]), fill=(0, 220, 255, 115), width=1)
        draw.rectangle((px + 1, 2, px + 45, 14), fill=(0, 0, 0, 170))
        draw.text((px + 2, 3), str(source_x), fill=(255, 255, 0, 255), font=font)
    first_y = math.ceil(y0 / step) * step
    for source_y in range(first_y, y1, step):
        py = round((source_y - y0) * scale + (size[1] - crop.height * scale) / 2)
        draw.line((0, py, size[0], py), fill=(0, 220, 255, 115), width=1)
        draw.rectangle((2, py + 1, 44, py + 13), fill=(0, 0, 0, 170))
        draw.text((3, py + 2), str(source_y), fill=(255, 255, 0, 255), font=font)
    return output


def render_one(row: dict[str, str], data_root: Path, out_path: Path, hide_expected: bool = False) -> None:
    image_path = data_root / row["jpeg_path"]
    if not image_path.is_file():
        raise FileNotFoundError(f"Missing selected JPEG: {image_path}")
    with Image.open(image_path) as opened:
        image = opened.convert("L")
        width, height = image.size
        bbox = tuple(int(value) for value in row["bbox_native_xyxy"].split(","))
        bx0, by0, bx1, by1 = bbox
        canvas = Image.new("RGB", (1460, 1010), "white")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        expected = "Expected side/view hidden until after transcription" if hide_expected else f"Expected marker: {row['laterality']} {row['view']}"
        draw.text((18, 8), f"{row['audit_id']}   {expected}   Image: {width} x {height}", fill="black", font=font)
        draw.text((18, 25), f"Automated proposal (UNAPPROVED): {bx0},{by0},{bx1},{by1}   Red box = proposal; cyan grid ticks = source pixels", fill=(160, 0, 0), font=font)

        full, scale, pad_x, pad_y = fitted(image, (255, 890))
        ImageDraw.Draw(full).rectangle(
            (pad_x + round(bx0 * scale), pad_y + round(by0 * scale),
             pad_x + round(bx1 * scale), pad_y + round(by1 * scale)),
            outline=(255, 0, 0), width=3,
        )
        canvas.paste(full, (12, 55))
        draw.text((15, 945), "Full mammogram", fill="black", font=font)

        # Enlarge the proposed box with context and preserve source-pixel coordinate ticks.
        box_w, box_h = bx1 - bx0, by1 - by0
        pad_w, pad_h = max(80, box_w // 2), max(80, box_h // 2)
        zoom_box = (max(0, bx0 - pad_w), max(0, by0 - pad_h), min(width, bx1 + pad_w), min(height, by1 + pad_h))
        zoom = render_grid_crop(image, zoom_box, (365, 515), step=250)
        zx0, zy0, zx1, zy1 = zoom_box
        zoom_scale = min(365 / (zx1-zx0), 515 / (zy1-zy0))
        zoom_offset_x = (365 - (zx1-zx0)*zoom_scale)/2
        zoom_offset_y = (515 - (zy1-zy0)*zoom_scale)/2
        ImageDraw.Draw(zoom).rectangle(
            (zoom_offset_x + (bx0-zx0)*zoom_scale, zoom_offset_y + (by0-zy0)*zoom_scale,
             zoom_offset_x + (bx1-zx0)*zoom_scale, zoom_offset_y + (by1-zy0)*zoom_scale),
            outline=(255, 0, 0), width=3,
        )
        canvas.paste(zoom, (282, 66))
        draw.text((285, 47), "Enlarged proposed-box region", fill="black", font=font)

        corners = {
            "Top-left": (0, 0, round(width * .30), round(height * .25)),
            "Top-right": (round(width * .70), 0, width, round(height * .25)),
            "Bottom-left": (0, round(height * .75), round(width * .30), height),
            "Bottom-right": (round(width * .70), round(height * .75), width, height),
        }
        positions = [(665, 66), (1060, 66), (665, 505), (1060, 505)]
        for (name, crop_box), (px, py) in zip(corners.items(), positions):
            crop = render_grid_crop(image, crop_box, (375, 395), step=250)
            canvas.paste(crop, (px, py + 22))
            draw.text((px + 2, py + 3), f"{name} locator (source-pixel grid)", fill="black", font=font)
        # Show the actual full-frame model-size image with the proposal, without labels.
        model = image.resize((224, 224), Image.Resampling.BILINEAR).convert("RGB")
        model = model.resize((154, 154), Image.Resampling.NEAREST)
        model_draw = ImageDraw.Draw(model)
        model_draw.rectangle((round(bx0 / width * 154), round(by0 / height * 154),
                              round(bx1 / width * 154), round(by1 / height * 154)), outline=(255, 0, 0), width=2)
        canvas.paste(model, (285, 640))
        draw.text((285, 800), "224×224 resize", fill="black", font=font)
        draw.text((285, 820), "Expected side/view shown; pathology hidden.", fill=(70, 70, 70), font=font)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--candidate-csv", type=Path, default=Path("runs/stage2/heldout_eligibility_v1/heldout_candidate_review.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage2/heldout_eligibility_v1/blinded_review_images"))
    parser.add_argument("--start", default="T0001")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--hide-expected", action="store_true", help="Hide expected side/view during first-pass transcription")
    args = parser.parse_args()
    rows = read_rows(args.candidate_csv.expanduser().resolve())
    start_index = next((i for i, row in enumerate(rows) if row["audit_id"] == args.start), None)
    if start_index is None:
        raise ValueError(f"Start ID not found: {args.start}")
    chosen = rows[start_index:start_index + args.count]
    data_root = args.data_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    for row in chosen:
        render_one(row, data_root, output_dir / f"{row['audit_id']}_review.png", hide_expected=args.hide_expected)
    print(f"Rendered {len(chosen)} pathology-blinded review panels")
    for row in chosen:
        expected = "hidden" if args.hide_expected else f"{row['laterality']} {row['view']}"
        print(f"{row['audit_id']} expected={expected} proposed_box={row['bbox_native_xyxy']} image={output_dir / (row['audit_id'] + '_review.png')}")


if __name__ == "__main__":
    main()
