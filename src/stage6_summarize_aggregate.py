#!/usr/bin/env python3
"""Create public aggregate tables and comparison figures from private runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", type=Path, default=Path("runs/extra_credit/contrast_rotation_stage3_val_batch32"))
    parser.add_argument("--simsiam-run", type=Path, default=Path("runs/extra_credit/contrast_rotation_simsiam_val_batch32"))
    parser.add_argument("--compatibility-report", type=Path, default=Path("runs/extra_credit/precheck/validation_compatibility_report.json"))
    parser.add_argument("--quality-report", type=Path, default=Path("runs/extra_credit/precheck/validation_quality/quality_report.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/aggregate"))
    args = parser.parse_args()

    compatibility = read_json(args.compatibility_report)
    quality = read_json(args.quality_report)
    if compatibility.get("status", "").startswith("frozen cohort and both ResNet-18 checkpoints are compatible") is False:
        raise ValueError("Compatibility report does not record a successful checkpoint/cohort preflight")
    if quality.get("source_to_locked_preprocessor_pixel_exact") is not True:
        raise ValueError("Development quality report does not verify the original pixels")
    models = {
        "Locked ResNet-18": (args.baseline_run, "locked_stage3_resnet18"),
        "Standard SimSiam + ResNet-18": (args.simsiam_run, "standard_simsiam_resnet18"),
    }
    rows: list[dict[str, Any]] = []
    for display_name, (run_dir, compat_key) in models.items():
        if not (run_dir / "COMPLETE").is_file():
            raise ValueError(f"{display_name}: evaluation lacks COMPLETE marker")
        plan = read_json(run_dir / "plan.json")
        if plan.get("split") != "val" or plan.get("angles") != [-5.0, 5.0] or float(plan.get("clip_limit")) != 2.0 or int(plan.get("grid")) != 8:
            raise ValueError(f"{display_name}: run settings differ from the documented validation settings")
        if plan.get("cohort_sha256") != compatibility["cohort_sha256"]:
            raise ValueError(f"{display_name}: cohort hash differs from the frozen validation cohort")
        metrics = read_json(run_dir / "aggregate.json")
        expected_n = compatibility["participant_count"]
        if any(int(item["participants"]) != expected_n for item in metrics):
            raise ValueError(f"{display_name}: participant count differs from verified cohort")
        model_lock = compatibility["models"][compat_key]
        for item in metrics:
            rows.append({
                "model": display_name,
                "condition": item["condition"],
                "reference_condition": item["reference"],
                "participants": item["participants"],
                "threshold": model_lock["threshold"],
                "checkpoint_sha256": model_lock["checkpoint_sha256"],
                "cohort_sha256": compatibility["cohort_sha256"],
                "auroc": item["auroc"],
                "log_loss": item["log_loss"],
                "accuracy_at_locked_validation_threshold": item["accuracy"],
                "mean_signed_score_change": item["mean_signed_change"],
                "signed_change_ci95_low": item["signed_change_ci95"][0],
                "signed_change_ci95_high": item["signed_change_ci95"][1],
                "mean_absolute_score_change": item["mean_absolute_change"],
                "absolute_change_ci95_low": item["absolute_change_ci95"][0],
                "absolute_change_ci95_high": item["absolute_change_ci95"][1],
                "fraction_classification_flipped": item["class_flip_fraction"],
                "auroc_difference_vs_reference": item["auroc_difference"],
                "auroc_difference_ci95_low": item["auroc_difference_ci95"][0],
                "auroc_difference_ci95_high": item["auroc_difference_ci95"][1],
                "bootstrap_replicates": 2000,
                "scope": "development validation; fixed model/threshold; exploratory robustness analysis",
            })

    output = args.output_dir.expanduser().resolve()
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    csv_path = output / "clahe_rotation_validation_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    quality_rows = quality["per_image_geometry_and_pixel_checks"]
    quality_fields = ["measure", "value", "unit", "interpretation"]
    quality_summary = [
        {"measure": "validation_participants", "value": compatibility["participant_count"], "unit": "participants", "interpretation": "Frozen one-image-per-participant validation cohort; no held-out test images"},
        {"measure": "non_malignant", "value": compatibility["class_counts"]["0"], "unit": "participants", "interpretation": "Participant-level frozen label"},
        {"measure": "malignant", "value": compatibility["class_counts"]["1"], "unit": "participants", "interpretation": "Participant-level frozen label"},
        {"measure": "original_model_input_pixel_difference", "value": 0, "unit": "pixels per image", "interpretation": "Extension original condition exactly matches existing 224x224 bilinear preprocessing"},
    ]
    for condition in ("clahe", "padded_0", "rotation_-5", "rotation_+5"):
        values = [r["changed_pixels_from_original_at_224"][condition] for r in quality_rows]
        quality_summary.append({"measure": f"mean_changed_pixels_{condition}", "value": sum(values) / len(values), "unit": "224x224 pixels", "interpretation": "Mean number of pixel locations differing from original across the 244 development images"})
    for angle in ("rotation_-5", "rotation_+5"):
        ratios = [r["rotation_to_padded0_intensity_sum_ratio"][angle] for r in quality_rows]
        quality_summary.append({"measure": f"mean_intensity_sum_ratio_{angle}_vs_padded_0", "value": sum(ratios) / len(ratios), "unit": "ratio", "interpretation": "Mean resized-pixel sum ratio; near one indicates small aggregate intensity change under interpolation, not anatomical equality"})
    with (output / "clahe_rotation_development_quality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=quality_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(quality_summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    model_names = list(models)
    colors = {model_names[0]: "#42617A", model_names[1]: "#D17A22"}
    movement_conditions = ["clahe", "rotation_-5", "rotation_+5"]
    movement_labels = ["CLAHE", "Rotation −5°", "Rotation +5°"]
    auc_conditions = ["clahe", "padded_0", "rotation_-5", "rotation_+5"]
    auc_labels = ["CLAHE", "Padded 0°\n(control)", "Rotation −5°", "Rotation +5°"]
    lookup = {(row["model"], row["condition"]): row for row in rows}
    x = np.arange(len(movement_conditions), dtype=float)
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4))
    fig.subplots_adjust(top=.78, bottom=.22, wspace=.22)
    for index, model in enumerate(model_names):
        offset = (index - (len(model_names) - 1) / 2) * width
        movements = [float(lookup[(model, cond)]["mean_absolute_score_change"]) * 100 for cond in movement_conditions]
        lows = [float(lookup[(model, cond)]["absolute_change_ci95_low"]) * 100 for cond in movement_conditions]
        highs = [float(lookup[(model, cond)]["absolute_change_ci95_high"]) * 100 for cond in movement_conditions]
        errors = np.array([[v - lo for v, lo in zip(movements, lows)], [hi - v for v, hi in zip(movements, highs)]])
        axes[0].bar(x + offset, movements, width, yerr=errors, capsize=3, label=model, color=colors[model], alpha=.9)
        auc_diff = [float(lookup[(model, cond)]["auroc_difference_vs_reference"]) for cond in auc_conditions]
        auc_low = [float(lookup[(model, cond)]["auroc_difference_ci95_low"]) for cond in auc_conditions]
        auc_high = [float(lookup[(model, cond)]["auroc_difference_ci95_high"]) for cond in auc_conditions]
        auc_errors = np.array([[v - lo for v, lo in zip(auc_diff, auc_low)], [hi - v for v, hi in zip(auc_diff, auc_high)]])
        auc_x = np.arange(len(auc_conditions), dtype=float)
        auc_offset = (index - (len(model_names) - 1) / 2) * width
        axes[1].errorbar(auc_x + auc_offset, auc_diff, yerr=auc_errors, fmt="o", capsize=3, color=colors[model], label=model)
    axes[0].set_xticks(x, movement_labels)
    axes[0].set_ylabel("Mean absolute score movement (percentage points)")
    axes[0].set_title("Paired score movement")
    axes[0].grid(axis="y", alpha=.22)
    axes[1].axhline(0, color="#555555", linewidth=1, linestyle="--")
    axes[1].set_xticks(np.arange(len(auc_conditions), dtype=float), ["CLAHE", "Pad 0°\ncontrol", "−5° rot.", "+5° rot."])
    axes[1].tick_params(axis="x", labelsize=9)
    axes[1].set_ylabel("AUROC difference from reference condition")
    axes[1].set_title("Paired AUROC difference")
    axes[1].grid(axis="y", alpha=.22)
    fig.legend(model_names, loc="upper center", bbox_to_anchor=(.5, .94), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("CLAHE and digital rotation on 244 frozen validation participants\n95% participant-bootstrap intervals; thresholds selected before this extension", fontsize=12, y=.99)
    fig.text(.5, .05, "References: original for CLAHE/padded 0°; padded 0° control for rotations. Pad-control mean absolute movement: 14.2% locked / 17.5% SimSiam (table).", ha="center", fontsize=8, color="#555555")
    fig_path = figures / "clahe_rotation_validation_comparison.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(json.dumps({"aggregate_csv": str(csv_path), "quality_csv": str(output / "clahe_rotation_development_quality.csv"), "figure": str(fig_path), "rows": len(rows), "participants": compatibility["participant_count"]}, indent=2))


if __name__ == "__main__":
    main()
