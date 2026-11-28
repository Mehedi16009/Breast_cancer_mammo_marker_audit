#!/usr/bin/env python3
"""Rebuild the frozen validation cohort and verify Stage 6 model compatibility."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from contrast_rotation import variants  # noqa: E402
from stage6_contrast_rotation import infer_validation_compatible  # noqa: E402
from stage3_compare_models import (  # noqa: E402
    build_model,
    participant_labels,
    read_development_rows,
    select_one_per_participant,
    val_logits,
)
from stage4_locked_evaluation import preprocess  # noqa: E402

SELECTION_SEED = 20261105
MODEL_SIZE = (224, 224)
MODEL_CONFIGS = {
    "locked_stage3_resnet18": {
        "checkpoint": Path("runs/stage3/model_comparisons_20261105/resnet18_best_validation.pt"),
        "threshold": 0.5806064183708874,
        "threshold_source": Path("runs/stage3/model_comparisons_20261105/model_lock.json"),
        "report": Path("runs/stage3/model_comparisons_20261105/model_comparison_report.json"),
    },
    "standard_simsiam_resnet18": {
        "checkpoint": Path("runs/simsiam_extension/classifiers/standard/seed_20261110/classifier_best_validation.pt"),
        "threshold": 0.40849856948222957,
        "threshold_source": Path("runs/simsiam_extension/classifiers/standard/seed_20261110/finetune_report.json"),
        "report": Path("runs/simsiam_extension/classifiers/standard/seed_20261110/finetune_report.json"),
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(checkpoint: Path, threshold: float, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model("resnet18")
    model.load_state_dict(payload.get("state_dict", payload), strict=True)
    if payload.get("threshold") is not None and not np.isclose(float(payload["threshold"]), threshold, rtol=0, atol=1e-12):
        raise ValueError(f"Saved checkpoint threshold {payload['threshold']} differs from frozen threshold {threshold}")
    model.to(device).eval()
    return model, payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("runs/stage1/frozen_image_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/extra_credit"))
    parser.add_argument("--bootstrap-seed", type=int, default=20261127)
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    if out == data_root or data_root in out.parents:
        raise ValueError("All extension outputs must remain outside the raw dataset")

    train_rows, all_val_rows = read_development_rows(manifest)
    selected = select_one_per_participant(all_val_rows, SELECTION_SEED)
    labels_by_participant = participant_labels(all_val_rows)
    selected = [dict(row, binary_label=labels_by_participant[row["participant_id"]]) for row in selected]
    if len(selected) != 244 or len({row["participant_id"] for row in selected}) != 244:
        raise ValueError(f"Expected the frozen 244-participant validation cohort, found {len(selected)}")
    if len({row["participant_id"] for row in train_rows} & {row["participant_id"] for row in selected}):
        raise ValueError("Frozen train/validation participant leakage detected")
    if {int(row["binary_label"]) for row in selected} != {0, 1}:
        raise ValueError("Frozen validation cohort must contain both classes")
    class_counts = {str(label): sum(int(row["binary_label"]) == label for row in selected) for label in (0, 1)}
    cohort_path = out / "frozen_validation_cohort.csv"
    cohort_path.parent.mkdir(parents=True, exist_ok=True)
    cohort_rows = [{
        "participant_id": row["participant_id"],
        "jpeg_path": row["jpeg_path"],
        "label": int(row["binary_label"]),
        "split": "val",
    } for row in selected]
    with cohort_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["participant_id", "jpeg_path", "label", "split"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(cohort_rows)

    # Every generated 0-degree input is checked against the original locked
    # pipeline; no transformed score is read in this preparation stage.
    quality_rows: list[dict[str, Any]] = []
    preview_indices = sorted(set([0, len(selected) // 3, (2 * len(selected)) // 3, len(selected) - 1]))
    preview_images: list[tuple[str, dict[str, np.ndarray]]] = []
    conditions = ["original", "clahe", "padded_0", "rotation_-5", "rotation_+5"]
    for index, row in enumerate(selected):
        path = (data_root / row["jpeg_path"]).resolve()
        if data_root not in path.parents or not path.is_file():
            raise FileNotFoundError(f"Frozen validation JPEG is missing or unsafe: {row['jpeg_path']}")
        source_hash_before = sha256(path)
        with Image.open(path) as opened:
            transformed, geometry = variants(opened, [-5, 5], 2.0, 8)
        locked_original = preprocess(path)
        np.testing.assert_array_equal(transformed["original"], locked_original)
        if any(value.shape != (224, 224) or value.dtype != np.uint8 for value in transformed.values()):
            raise AssertionError(f"Unexpected transformed image type/size for validation row {index}")
        if not (geometry["canvas_size"][0] >= geometry["source_size"][0] + 4
                and geometry["canvas_size"][1] >= geometry["source_size"][1] + 4):
            raise AssertionError(f"Common rotation canvas lacks required four-pixel margin for row {index}")
        changed = {name: int(np.count_nonzero(transformed[name] != transformed["original"])) for name in conditions}
        control_mass = float(transformed["padded_0"].astype(np.float64).sum())
        rotation_mass_ratios = {
            name: float(transformed[name].astype(np.float64).sum() / control_mass) if control_mass else 1.0
            for name in ("rotation_-5", "rotation_+5")
        }
        if source_hash_before != sha256(path):
            raise AssertionError("Raw JPEG changed during read-only quality checks")
        quality_rows.append({
            "validation_row_index": index,
            "source_size": geometry["source_size"],
            "canvas_size": geometry["canvas_size"],
            "changed_pixels_from_original_at_224": changed,
            "rotation_to_padded0_intensity_sum_ratio": rotation_mass_ratios,
            "source_hash_unchanged": True,
        })
        if index in preview_indices:
            preview_images.append((f"Development example {len(preview_images) + 1}", transformed))

    # Image-only contact sheet: no participant identifiers, labels or outcomes.
    tile, gap, label_h, margin = 224, 10, 24, 16
    sheet = Image.new("RGB", (margin * 2 + len(conditions) * tile + (len(conditions) - 1) * gap,
                               margin * 2 + len(preview_images) * (tile + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for row_idx, (title, transformed) in enumerate(preview_images):
        y = margin + row_idx * (tile + label_h)
        draw.text((margin, y), title, fill="#222222", font=font)
        for col_idx, name in enumerate(conditions):
            x = margin + col_idx * (tile + gap)
            draw.text((x, y + label_h - 6), name, fill="#222222", font=font)
            sheet.paste(Image.fromarray(transformed[name]).convert("RGB"), (x, y + label_h + 2))
    preview_dir = out / "validation_quality"
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_path = preview_dir / "development_preview_contact_sheet.png"
    sheet.save(preview_path, optimize=True)
    quality_report = {
        "status": "development image quality checks passed; no model predictions generated",
        "participant_count": len(selected),
        "class_counts": class_counts,
        "cohort_sha256": sha256(cohort_path),
        "manifest_sha256": sha256(manifest),
        "selection_rule": "one image per validation participant by minimum SHA256(20261105|participant_id|jpeg_path); participant label is max binary label over frozen validation rows",
        "quality_settings": {"clahe_clip_limit": 2.0, "clahe_grid": [8, 8], "rotation_angles_degrees": [-5, 5], "rotation_interpolation": "bilinear", "resize": "224x224 bilinear", "common_canvas_extra_margin_pixels": 4, "padding": "black"},
        "source_to_locked_preprocessor_pixel_exact": True,
        "raw_source_hashes_unchanged": True,
        "examples_in_contact_sheet": len(preview_images),
        "contact_sheet": str(preview_path),
        "per_image_geometry_and_pixel_checks": quality_rows,
    }
    (preview_dir / "quality_report.json").write_text(json.dumps(quality_report, indent=2), encoding="utf-8")

    model_reports: dict[str, Any] = {}
    device = torch.device("cpu")
    for name, config in MODEL_CONFIGS.items():
        checkpoint = (ROOT / config["checkpoint"]).resolve()
        threshold_source = (ROOT / config["threshold_source"]).resolve()
        report_source = (ROOT / config["report"]).resolve()
        source_report = json.loads(report_source.read_text(encoding="utf-8"))
        if name == "locked_stage3_resnet18":
            lock = json.loads(threshold_source.read_text(encoding="utf-8"))
            expected_hash = lock["checkpoint_sha256"]
            threshold = float(lock["threshold"])
            if lock["checkpoint"] != str(checkpoint):
                raise ValueError("Stage 3 lock points at a different checkpoint")
            if source_report.get("validation_participants_evaluated") != 244:
                raise ValueError("Stage 3 report does not match frozen validation cohort size")
            if source_report["input_preprocessing"] != "grayscale JPEG, bilinear resize to 224x224, scaled to [-1,1]; replicated to three channels for ResNet-18":
                raise ValueError("Stage 3 preprocessing differs from the CLAHE/rotation evaluator assumptions")
        else:
            expected_hash = source_report["checkpoint_sha256"]
            threshold = float(source_report["validation_metrics"]["youden_threshold"])
            if source_report.get("validation_metrics", {}).get("validation_participants") != 244:
                raise ValueError("SimSiam fine-tuning report does not match frozen validation cohort size")
            if source_report.get("initialization") != "SimSiam ResNet-18 encoder":
                raise ValueError("Expected a supervised fine-tuned standard SimSiam ResNet-18 checkpoint")
        actual_hash = sha256(checkpoint)
        if actual_hash != expected_hash or not np.isclose(threshold, float(config["threshold"]), rtol=0, atol=1e-12):
            raise ValueError(f"{name}: checkpoint hash or threshold differs from saved lock/report")
        model, payload = load_model(checkpoint, threshold, device)
        val_rows_for_logits = [{**row, "binary_label": int(row["binary_label"])} for row in selected]
        logits = val_logits(model, val_rows_for_logits, data_root, device, three_channel=True)
        stage6_probs = infer_validation_compatible(model, [{"image_224": preprocess((data_root / row["jpeg_path"]).resolve())} for row in selected], device)
        direct_probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
        max_abs_difference = float(np.max(np.abs(stage6_probs - direct_probs)))
        # The legacy inference path uses Torch sigmoid in float32 while the
        # development metric helper converts logits to NumPy float64 first.
        if max_abs_difference > 1e-12:
            raise AssertionError(f"{name}: extension original inference differs from locked classifier preprocessing")
        model_reports[name] = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": actual_hash,
            "threshold": threshold,
            "threshold_rule": lock.get("threshold_rule") if name == "locked_stage3_resnet18" else "validation Youden J; ties nearest 0.5 then lower",
            "architecture_state_dict_strict_load": True,
            "state_dict_parameters": len(payload.get("state_dict", payload)),
            "validation_participants": len(selected),
            "original_condition_probability_max_abs_difference_vs_existing_pipeline": max_abs_difference,
        }

    compatibility = {
        "status": "frozen cohort and both ResNet-18 checkpoints are compatible with extension evaluator",
        "cohort_csv": str(cohort_path),
        "cohort_sha256": sha256(cohort_path),
        "participant_count": len(selected),
        "class_counts": class_counts,
        "manifest_sha256": sha256(manifest),
        "models": model_reports,
        "preprocessing": "native grayscale JPEG; native CLAHE before 224x224 bilinear resize; common-canvas bilinear rotation then 224x224 bilinear resize; divide by 255; scale to [-1,1]; repeat grayscale into three channels",
        "no_new_model_training": True,
        "no_heldout_images_or_scores_accessed": True,
    }
    (out / "validation_compatibility_report.json").write_text(json.dumps(compatibility, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": compatibility["status"],
        "cohort": str(cohort_path),
        "participants": len(selected),
        "class_counts": class_counts,
        "quality_preview": str(preview_path),
        "models": model_reports,
    }, indent=2))


if __name__ == "__main__":
    main()
