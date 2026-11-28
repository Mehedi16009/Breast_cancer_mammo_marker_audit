#!/usr/bin/env python3
"""Reconcile Stage 6 predictions and add participant-paired model contrasts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

CONDITIONS = ["original", "clahe", "padded_0", "rotation_-5", "rotation_+5"]
MODEL_NAMES = {
    "locked": "Locked Stage 3 ResNet-18",
    "simsiam": "Standard SimSiam + ResNet-18 fine-tuning",
}
PRIMARY_CSV_NAMES = {
    "locked": "Locked ResNet-18",
    "simsiam": "Standard SimSiam + ResNet-18",
}


def read_predictions(path: Path) -> dict[str, Any]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"participant_id", "label", *CONDITIONS}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Prediction file {path} lacks required columns")
    ids = [row["participant_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Prediction file {path} contains duplicate participants")
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int8)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError(f"Prediction file {path} must contain both classes")
    probabilities = {
        condition: np.asarray([float(row[condition]) for row in rows], dtype=np.float64)
        for condition in CONDITIONS
    }
    if any(np.any((values < 0) | (values > 1)) for values in probabilities.values()):
        raise ValueError(f"Prediction file {path} has probabilities outside [0, 1]")
    return {"ids": ids, "labels": labels, "probabilities": probabilities}


def bootstrap_auc(probability: np.ndarray, labels: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Weighted participant bootstrap AUROC, preserving tied-score midranks."""
    order = np.argsort(probability, kind="stable")
    sorted_scores = probability[order]
    sorted_labels = labels[order]
    boundaries = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(order)]
    positive_totals = counts @ (labels == 1).astype(np.int16)
    negative_totals = counts @ (labels == 0).astype(np.int16)
    wins = np.zeros(len(counts), dtype=np.float64)
    negatives_below = np.zeros(len(counts), dtype=np.float64)
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        participant_indices = order[start:stop]
        positives = counts[:, participant_indices] @ (labels[participant_indices] == 1).astype(np.int16)
        negatives = counts[:, participant_indices] @ (labels[participant_indices] == 0).astype(np.int16)
        wins += positives * (negatives_below + 0.5 * negatives)
        negatives_below += negatives
    valid = (positive_totals > 0) & (negative_totals > 0)
    return wins[valid] / (positive_totals[valid] * negative_totals[valid])


def percentile(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def mean_bootstrap(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.mean(values[indices], axis=1)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty aggregate table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-predictions", type=Path, default=Path("runs/extra_credit/contrast_rotation_stage3_val_aligned/predictions.csv"))
    parser.add_argument("--simsiam-predictions", type=Path, default=Path("runs/extra_credit/contrast_rotation_simsiam_val_aligned/predictions.csv"))
    parser.add_argument("--baseline-aggregate", type=Path, default=Path("runs/extra_credit/contrast_rotation_stage3_val_aligned/aggregate.json"))
    parser.add_argument("--simsiam-aggregate", type=Path, default=Path("runs/extra_credit/contrast_rotation_simsiam_val_aligned/aggregate.json"))
    parser.add_argument("--published-aggregate-csv", type=Path, default=Path("results/aggregate/clahe_rotation_validation_results.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/aggregate"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    if args.bootstrap < 1000:
        raise ValueError("Use at least 1,000 participant bootstrap replicates")

    model_data = {
        "locked": read_predictions(args.baseline_predictions),
        "simsiam": read_predictions(args.simsiam_predictions),
    }
    base = model_data["locked"]
    sim = model_data["simsiam"]
    if base["ids"] != sim["ids"]:
        raise ValueError("Model prediction rows are not participant-aligned in the same order")
    if not np.array_equal(base["labels"], sim["labels"]):
        raise ValueError("Model prediction files have different participant labels")
    n = len(base["ids"])

    with args.published_aggregate_csv.open(newline="", encoding="utf-8-sig") as handle:
        published = {(row["model"], row["condition"]): row for row in csv.DictReader(handle)}
    if len(published) != 10:
        raise ValueError(f"Expected 10 saved model-condition rows, found {len(published)}")

    run_aggregates = {
        "locked": {row["condition"]: row for row in json.loads(args.baseline_aggregate.read_text(encoding="utf-8"))},
        "simsiam": {row["condition"]: row for row in json.loads(args.simsiam_aggregate.read_text(encoding="utf-8"))},
    }
    thresholds = {key: {} for key in model_data}
    primary_rows: list[dict[str, Any]] = []
    for key, name in PRIMARY_CSV_NAMES.items():
        data = model_data[key]
        probabilities = data["probabilities"]
        labels = data["labels"]
        for condition in CONDITIONS:
            reference = "padded_0" if condition.startswith("rotation_") else "original"
            saved = published[(name, condition)]
            threshold = float(saved["threshold"])
            thresholds[key][condition] = threshold
            score = probabilities[condition]
            ref_score = probabilities[reference]
            signed = score - ref_score
            absolute = np.abs(signed)
            flip = (score >= threshold) != (ref_score >= threshold)
            auroc = float(roc_auc_score(labels, score))
            ref_auc = float(roc_auc_score(labels, ref_score))
            point_estimates = {
                "auroc": auroc,
                "log_loss": float(log_loss(labels, score, labels=[0, 1])),
                "accuracy_at_locked_validation_threshold": float(accuracy_score(labels, score >= threshold)),
                "mean_signed_score_change": float(signed.mean()),
                "mean_absolute_score_change": float(absolute.mean()),
                "fraction_classification_flipped": float(flip.mean()),
                "auroc_difference_vs_reference": auroc - ref_auc,
            }
            for field, value in point_estimates.items():
                if not np.isclose(value, float(saved[field]), rtol=0, atol=2e-12):
                    raise AssertionError(f"Predictions disagree with saved aggregate for {name}/{condition}/{field}")

            saved_run = run_aggregates[key][condition]
            saved_cis = {
                "signed_change_ci95": [float(saved["signed_change_ci95_low"]), float(saved["signed_change_ci95_high"])],
                "absolute_change_ci95": [float(saved["absolute_change_ci95_low"]), float(saved["absolute_change_ci95_high"])],
                "auroc_difference_ci95": [float(saved["auroc_difference_ci95_low"]), float(saved["auroc_difference_ci95_high"])],
            }
            for field, csv_ci in saved_cis.items():
                if not np.allclose(saved_run[field], csv_ci, rtol=0, atol=2e-12):
                    raise AssertionError(f"Saved CSV confidence interval differs from run aggregate for {name}/{condition}/{field}")

            primary_rows.append({
                "model": MODEL_NAMES[key],
                "checkpoint_sha256": saved["checkpoint_sha256"],
                "condition": condition,
                "primary_reference": reference,
                "participants": n,
                "threshold": threshold,
                "auroc": auroc,
                "auroc_ci95_low": "",
                "auroc_ci95_high": "",
                "log_loss": point_estimates["log_loss"],
                "accuracy_at_locked_validation_threshold": point_estimates["accuracy_at_locked_validation_threshold"],
                "mean_signed_change_vs_primary_reference": point_estimates["mean_signed_score_change"],
                "signed_change_ci95_low": saved_cis["signed_change_ci95"][0],
                "signed_change_ci95_high": saved_cis["signed_change_ci95"][1],
                "mean_absolute_movement_vs_primary_reference": point_estimates["mean_absolute_score_change"],
                "absolute_movement_ci95_low": saved_cis["absolute_change_ci95"][0],
                "absolute_movement_ci95_high": saved_cis["absolute_change_ci95"][1],
                "decision_flip_rate_vs_primary_reference": point_estimates["fraction_classification_flipped"],
                "decision_flip_rate_primary_ci95_low": "",
                "decision_flip_rate_primary_ci95_high": "",
                "auroc_difference_vs_primary_reference": point_estimates["auroc_difference_vs_reference"],
                "auroc_difference_ci95_low": saved_cis["auroc_difference_ci95"][0],
                "auroc_difference_ci95_high": saved_cis["auroc_difference_ci95"][1],
                "auroc_difference_primary_paired_ci95_low": "",
                "auroc_difference_primary_paired_ci95_high": "",
                "mean_absolute_movement_vs_original": float(np.abs(score - probabilities["original"]).mean()),
                "movement_vs_original_ci95_low": "",
                "movement_vs_original_ci95_high": "",
                "decision_flip_rate_vs_original": float(np.mean((score >= threshold) != (probabilities["original"] >= thresholds[key].get("original", threshold)))) if condition == "original" else "",
                "flip_rate_vs_original_ci95_low": "",
                "flip_rate_vs_original_ci95_high": "",
                "auroc_difference_vs_original": auroc - float(roc_auc_score(labels, probabilities["original"])),
                "auroc_difference_vs_original_ci95_low": "",
                "auroc_difference_vs_original_ci95_high": "",
                "scope": "development validation; no test images scored; exploratory",
            })

    # Create one shared set of participant resamples for direct-original and
    # cross-model contrasts. Same index vectors preserve alignment across models.
    rng = np.random.default_rng(args.seed)
    bootstrap_indices = rng.integers(0, n, size=(args.bootstrap, n))
    bootstrap_counts = np.zeros((args.bootstrap, n), dtype=np.int16)
    for index, sample in enumerate(bootstrap_indices):
        bootstrap_counts[index] = np.bincount(sample, minlength=n)

    auc_samples = {
        key: {
            condition: bootstrap_auc(data["probabilities"][condition], data["labels"], bootstrap_counts)
            for condition in CONDITIONS
        }
        for key, data in model_data.items()
    }
    for key, name in PRIMARY_CSV_NAMES.items():
        model_rows = {row["condition"]: row for row in primary_rows if row["model"] == MODEL_NAMES[key]}
        data = model_data[key]
        probs = data["probabilities"]
        labels = data["labels"]
        for condition in CONDITIONS:
            row = model_rows[condition]
            reference = row["primary_reference"]
            movement = np.abs(probs[condition] - probs["original"])
            flip = ((probs[condition] >= thresholds[key][condition]) !=
                    (probs["original"] >= thresholds[key]["original"])).astype(np.float64)
            reference_flip = ((probs[condition] >= thresholds[key][condition]) !=
                              (probs[reference] >= thresholds[key][reference])).astype(np.float64)
            movement_ci = percentile(mean_bootstrap(movement, bootstrap_indices))
            flip_ci = percentile(mean_bootstrap(flip, bootstrap_indices))
            primary_flip_ci = percentile(mean_bootstrap(reference_flip, bootstrap_indices))
            auc_ci = percentile(auc_samples[key][condition])
            direct_auc_difference = auc_samples[key][condition] - auc_samples[key]["original"]
            direct_auc_ci = percentile(direct_auc_difference)
            primary_auc_difference = auc_samples[key][condition] - auc_samples[key][reference]
            primary_auc_ci = percentile(primary_auc_difference)
            row.update({
                "auroc_ci95_low": auc_ci[0],
                "auroc_ci95_high": auc_ci[1],
                "mean_absolute_movement_vs_original": float(movement.mean()),
                "movement_vs_original_ci95_low": movement_ci[0],
                "movement_vs_original_ci95_high": movement_ci[1],
                "decision_flip_rate_vs_original": float(flip.mean()),
                "flip_rate_vs_original_ci95_low": flip_ci[0],
                "flip_rate_vs_original_ci95_high": flip_ci[1],
                "decision_flip_rate_primary_ci95_low": primary_flip_ci[0],
                "decision_flip_rate_primary_ci95_high": primary_flip_ci[1],
                "auroc_difference_primary_paired_ci95_low": primary_auc_ci[0],
                "auroc_difference_primary_paired_ci95_high": primary_auc_ci[1],
                "auroc_difference_vs_original": float(roc_auc_score(labels, probs[condition]) - roc_auc_score(labels, probs["original"])),
                "auroc_difference_vs_original_ci95_low": direct_auc_ci[0],
                "auroc_difference_vs_original_ci95_high": direct_auc_ci[1],
            })

    cross_model_rows: list[dict[str, Any]] = []
    locked = model_data["locked"]["probabilities"]
    simsiam = model_data["simsiam"]["probabilities"]
    labels = base["labels"]
    for condition in CONDITIONS:
        reference = "padded_0" if condition.startswith("rotation_") else "original"
        locked_movement = np.abs(locked[condition] - locked[reference])
        simsiam_movement = np.abs(simsiam[condition] - simsiam[reference])
        movement_difference = simsiam_movement - locked_movement
        locked_flips = ((locked[condition] >= thresholds["locked"][condition]) !=
                        (locked[reference] >= thresholds["locked"][reference])).astype(np.float64)
        simsiam_flips = ((simsiam[condition] >= thresholds["simsiam"][condition]) !=
                         (simsiam[reference] >= thresholds["simsiam"][reference])).astype(np.float64)
        flip_difference = simsiam_flips - locked_flips
        movement_ci = percentile(mean_bootstrap(movement_difference, bootstrap_indices))
        flip_ci = percentile(mean_bootstrap(flip_difference, bootstrap_indices))
        auc_difference = float(roc_auc_score(labels, simsiam[condition]) - roc_auc_score(labels, locked[condition]))
        auc_difference_ci = percentile(auc_samples["simsiam"][condition] - auc_samples["locked"][condition])
        cross_model_rows.append({
            "condition": condition,
            "primary_reference_for_movement": reference,
            "participants": n,
            "simsiam_minus_locked_mean_absolute_movement": float(movement_difference.mean()),
            "movement_difference_ci95_low": movement_ci[0],
            "movement_difference_ci95_high": movement_ci[1],
            "simsiam_minus_locked_decision_flip_rate": float(flip_difference.mean()),
            "flip_rate_difference_ci95_low": flip_ci[0],
            "flip_rate_difference_ci95_high": flip_ci[1],
            "simsiam_minus_locked_auroc": auc_difference,
            "auroc_difference_ci95_low": auc_difference_ci[0],
            "auroc_difference_ci95_high": auc_difference_ci[1],
            "bootstrap_replicates": args.bootstrap,
            "bootstrap_seed": args.seed,
            "scope": "paired participant bootstrap; exploratory validation cohort",
        })

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "clahe_rotation_validation_reconciled.csv", primary_rows)
    write_csv(output / "clahe_rotation_paired_model_comparison.csv", cross_model_rows)
    audit = {
        "status": "saved predictions reconciled with aggregate CSV and run JSON",
        "participant_count": n,
        "prediction_ids_aligned_between_models": True,
        "labels_identical_between_models": True,
        "condition_rows_reconciled": len(primary_rows),
        "all_point_estimates_recomputed_from_predictions": True,
        "saved_csv_confidence_intervals_match_run_json": True,
        "additional_paired_bootstrap_replicates": args.bootstrap,
        "additional_paired_bootstrap_seed": args.seed,
        "heldout_images_or_scores_accessed": False,
    }
    (output / "clahe_rotation_prediction_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Compact, screen-readable aggregate figure. Paired model contrasts are
    # published as their own table rather than inferred from separate CIs.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Locked Stage 3 ResNet-18": "#42617A", "Standard SimSiam + ResNet-18 fine-tuning": "#D17A22"}
    display = ["Original", "CLAHE", "Padded 0°", "Rotation −5°\n(vs padded 0°)", "Rotation +5°\n(vs padded 0°)"]
    lookup = {(row["model"], row["condition"]): row for row in primary_rows}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    x = np.arange(len(CONDITIONS), dtype=float)
    width = 0.35
    for index, model in enumerate(MODEL_NAMES.values()):
        offset = (index - 0.5) * width
        rows = [lookup[(model, c)] for c in CONDITIONS]
        values = [r["mean_absolute_movement_vs_primary_reference"] * 100 for r in rows]
        lows = [r["absolute_movement_ci95_low"] * 100 for r in rows]
        highs = [r["absolute_movement_ci95_high"] * 100 for r in rows]
        error = np.asarray([[v-lo for v,lo in zip(values,lows)],[hi-v for v,hi in zip(values,highs)]])
        axes[0].bar(x + offset, values, width, yerr=error, capsize=3, color=colors[model], label=model)
    axes[0].set_xticks(x, display, fontsize=9)
    axes[0].set_ylabel("Mean absolute score movement (percentage points)")
    axes[0].set_title("Score movement from each reference")
    axes[0].grid(axis="y", alpha=.2)
    axes[0].set_axisbelow(True)

    offsets = {"Locked Stage 3 ResNet-18": -0.08, "Standard SimSiam + ResNet-18 fine-tuning": 0.08}
    for model in MODEL_NAMES.values():
        rows = [lookup[(model, c)] for c in CONDITIONS]
        values = np.asarray([r["auroc"] for r in rows])
        lows = np.asarray([r["auroc_ci95_low"] for r in rows])
        highs = np.asarray([r["auroc_ci95_high"] for r in rows])
        axes[1].errorbar(x + offsets[model], values,
                         yerr=np.asarray([values-lows, highs-values]),
                         fmt="o", markersize=5, capsize=3, linewidth=1.6,
                         color=colors[model], label=model)
    axes[1].set_xticks(x, ["Original", "CLAHE", "Padded 0°", "Rotation −5°", "Rotation +5°"], fontsize=9)
    axes[1].set_ylabel("AUROC (95% participant-bootstrap CI)")
    axes[1].set_ylim(0.40, 0.82)
    axes[1].set_title("Classification by image condition")
    axes[1].grid(axis="y", alpha=.2)
    axes[1].set_axisbelow(True)
    fig.suptitle("CLAHE and digital rotations · 244 frozen validation participants", fontsize=16, y=.99)
    fig.text(.5,.012,"Movement references: CLAHE and padded 0° vs original; rotations vs padded 0°. The table reports paired model contrasts and direct-original totals.",ha="center",fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5,.925), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=[0,.06,1,.86], w_pad=3.0)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "figures/clahe_rotation_validation_comparison.png",dpi=300)
    plt.close(fig)
    print(json.dumps({"status": audit["status"], "participants": n, "rows": len(primary_rows), "cross_model_rows": len(cross_model_rows), "output_dir": str(output)}, indent=2))


if __name__ == "__main__":
    main()
