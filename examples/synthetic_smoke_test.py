#!/usr/bin/env python3
"""Generate a fully synthetic review fixture and smoke-test the review validator."""
from __future__ import annotations
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mammo-marker-smoke-") as temporary:
        temp = Path(temporary)
        data_root = temp / "data"
        jpeg_dir = data_root / "jpeg"
        jpeg_dir.mkdir(parents=True)
        image = Image.new("L", (256, 256), 24)
        draw = ImageDraw.Draw(image)
        draw.ellipse((90, 45, 245, 250), fill=130)
        draw.text((8, 5), "R MLO", fill=245, font=ImageFont.load_default())
        jpeg = jpeg_dir / "synthetic.jpg"
        image.save(jpeg, quality=95)
        review = temp / "synthetic_review.csv"
        write_csv(review, [{
            "candidate_id": "SYNTHETIC_001", "participant_id": "SYNTHETIC_PARTICIPANT_001",
            "jpeg_path": "jpeg/synthetic.jpg", "split": "test", "binary_label": 1,
            "laterality": "RIGHT", "view": "MLO", "width": 256, "height": 256,
            "on_review_sheet": "True", "review_decision": "include",
            "review_marker_visible": "yes", "review_text_legible": "yes",
            "review_outside_tissue": "yes", "review_bbox_approved": "yes",
            "review_clip_or_annotation": "no", "review_laterality_meaning": "RIGHT",
            "review_view_meaning": "MLO", "review_marker_text": "R MLO",
            "review_bbox_manual_xyxy": "5,2,72,31", "review_marker_style_family": "synthetic",
            "review_edit_style_lock": "synthetic",
        }])
        manifest = temp / "synthetic_manifest.csv"
        write_csv(manifest, [{"participant_id": "SYNTHETIC_PARTICIPANT_001", "split": "test", "analysis_eligible": "True"}])
        output = temp / "validator_output"
        command = [sys.executable, str(ROOT / "src" / "stage2_validate_review.py"),
                   "--data-root", str(data_root), "--review-csv", str(review),
                   "--manifest", str(manifest), "--output-dir", str(output)]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        report = json.loads((output / "review_validation_report.json").read_text(encoding="utf-8"))
        if report.get("accepted_review_sample_images") != 1:
            raise RuntimeError("Synthetic validation did not accept exactly one image")
        print("SYNTHETIC SMOKE TEST PASS")
        print("Verified imports, CSV parsing, synthetic JPEG loading, text checks, mask checks, and aggregate validator output.")
        print("No CBIS-DDSM images, labels, manifests, or review annotations were used.")
        print(completed.stdout.split("END_STAGE_2_REVIEW_VALIDATION")[0].strip().splitlines()[0])


if __name__ == "__main__":
    main()
