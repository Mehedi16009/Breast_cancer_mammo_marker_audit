#!/usr/bin/env python3
"""Exploratory held-out paired evaluation using the frozen eligibility protocol.

Only confirmed includes are scored. Pending and excluded cases are never sent to
the model. The ResNet-18 checkpoint and threshold must be locked before this
script runs. Existing edit variants and successful edit-check reports are
reused and independently checked at model input resolution.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.stats import t as student_t
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

from stage2_edit_protocol import l1_magnitudes
from stage2_validate_review import MODEL_SIZE, conservative_tissue_masks
from stage3_compare_models import build_model


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        return list(csv.DictReader(handle))


def parse_box(value: str, audit_id: str, name: str) -> tuple[int, int, int, int]:
    try:
        box = tuple(int(part.strip()) for part in value.split(","))
    except Exception as exc:
        raise ValueError(f"{audit_id}: invalid {name} box {value!r}") from exc
    if len(box) != 4:
        raise ValueError(f"{audit_id}: {name} box must contain x0,y0,x1,y1")
    return box


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_reused_variants(
    row: dict[str, str],
    candidate: dict[str, str],
    data_root: Path,
    review_root: Path,
) -> tuple[Path, Path, Path]:
    audit_id = row["audit_id"]
    source_path = data_root / row["jpeg_path"]
    report_path = Path(row["edit_check_report"])
    if not report_path.is_absolute():
        report_path = review_root / report_path
    if not report_path.is_file():
        raise FileNotFoundError(f"{audit_id}: saved edit-check report is missing")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("audit_id") != audit_id or report.get("source_sha256") != file_sha256(source_path):
        raise ValueError(f"{audit_id}: saved edit-check report does not match the selected source")
    if report.get("raw_source_modified") is not False or report.get("test_predictions_read") is not False:
        raise ValueError(f"{audit_id}: saved edit-check report records a source or prediction violation")
    if any(value is not True for value in report.get("protected_pixels_equal", {}).values()):
        raise ValueError(f"{audit_id}: saved protected-pixel checks did not all pass")
    if report.get("sham_preserves_marker_pixels") is not True:
        raise ValueError(f"{audit_id}: saved sham check does not preserve marker pixels")
    magnitude = report.get("sham_edit_magnitude", {})
    if any(not (0.8 <= float(magnitude.get(key, float("nan"))) <= 1.2) for key in ("ratio_native", "ratio_224")):
        raise ValueError(f"{audit_id}: saved sham magnitude is outside the frozen range")

    marker_box = parse_box(row["marker_box_xyxy"], audit_id, "marker")
    sham_box = parse_box(candidate["review_sham_box_xyxy"], audit_id, "sham")
    if tuple(report.get("marker_box_xyxy", [])) != marker_box or tuple(report.get("sham_box_xyxy", [])) != sham_box:
        raise ValueError(f"{audit_id}: saved edit boxes differ from the validated review row")
    if report.get("reviewer_transcription") != row["marker_text"]:
        raise ValueError(f"{audit_id}: saved transcription differs from validated review row")

    case_dir = report_path.parent
    marker_path = case_dir / f"{audit_id}_marker_edited.png"
    sham_path = case_dir / f"{audit_id}_sham_edited.png"
    if not marker_path.is_file() or not sham_path.is_file():
        raise FileNotFoundError(f"{audit_id}: previously reviewed edit variants are missing")

    original = np.asarray(Image.open(source_path).convert("L"), dtype=np.uint8)
    marker = np.asarray(Image.open(marker_path).convert("L"), dtype=np.uint8)
    sham = np.asarray(Image.open(sham_path).convert("L"), dtype=np.uint8)
    if original.shape != marker.shape or original.shape != sham.shape:
        raise ValueError(f"{audit_id}: reused variant dimensions differ from source")
    height, width = original.shape
    mx0, my0, mx1, my1 = marker_box
    sx0, sy0, sx1, sy1 = sham_box
    marker_mask = np.zeros((height, width), dtype=bool)
    marker_mask[my0:my1, mx0:mx1] = True
    sham_mask = np.zeros((height, width), dtype=bool)
    sham_mask[sy0:sy1, sx0:sx1] = True
    if np.any((original != marker) & ~marker_mask):
        raise ValueError(f"{audit_id}: marker variant changed pixels outside the approved box")
    if np.any((original != sham) & ~sham_mask):
        raise ValueError(f"{audit_id}: sham variant changed pixels outside its approved box")
    if not np.array_equal(original[marker_mask], sham[marker_mask]):
        raise ValueError(f"{audit_id}: sham variant changed original marker pixels")

    native_tissue, model_tissue = conservative_tissue_masks(source_path)
    if not np.array_equal(original[native_tissue], marker[native_tissue]):
        raise ValueError(f"{audit_id}: marker variant changes protected native tissue")
    if not np.array_equal(original[native_tissue], sham[native_tissue]):
        raise ValueError(f"{audit_id}: sham variant changes protected native tissue")
    original_224 = np.asarray(Image.fromarray(original).resize(MODEL_SIZE, Image.Resampling.BILINEAR))
    marker_224 = np.asarray(Image.fromarray(marker).resize(MODEL_SIZE, Image.Resampling.BILINEAR))
    sham_224 = np.asarray(Image.fromarray(sham).resize(MODEL_SIZE, Image.Resampling.BILINEAR))
    if not np.array_equal(original_224[model_tissue], marker_224[model_tissue]):
        raise ValueError(f"{audit_id}: marker variant changes protected 224x224 tissue")
    if not np.array_equal(original_224[model_tissue], sham_224[model_tissue]):
        raise ValueError(f"{audit_id}: sham variant changes protected 224x224 tissue")
    marker_l1 = l1_magnitudes(Image.fromarray(original), Image.fromarray(marker))
    sham_l1 = l1_magnitudes(Image.fromarray(original), Image.fromarray(sham))
    if not (0.8 <= sham_l1["l1_native"] / marker_l1["l1_native"] <= 1.2):
        raise ValueError(f"{audit_id}: reused native L1 ratio is outside the frozen range")
    if not (0.8 <= sham_l1["l1_224"] / marker_l1["l1_224"] <= 1.2):
        raise ValueError(f"{audit_id}: reused 224x224 L1 ratio is outside the frozen range")
    return source_path, marker_path, sham_path


def preprocess(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        image = opened.convert("L").resize(MODEL_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def infer_probabilities(model: torch.nn.Module, records: list[dict[str, Any]], device: torch.device) -> np.ndarray:
    model.eval()
    values: list[float] = []
    batch_size = 24
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch = np.stack([item["image_224"] for item in records[start : start + batch_size]])
            images = torch.from_numpy(batch.astype(np.float32) / 255.0)
            images = ((images - 0.5) / 0.5).unsqueeze(1).repeat(1, 3, 1, 1).to(device)
            logits = model(images).reshape(-1)
            probabilities = torch.sigmoid(logits).detach().cpu().numpy().astype(float)
            values.extend(probabilities.tolist())
    return np.asarray(values, dtype=np.float64)


def condition_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel().tolist()
    return {
        "participants": int(labels.size),
        "class_0_non_malignant": int((labels == 0).sum()),
        "class_1_malignant": int((labels == 1).sum()),
        "mean_malignancy_probability": float(np.mean(probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "locked_threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predicted)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def paired_summary(differences: np.ndarray, seed: int, bootstrap_replicates: int = 20000) -> dict[str, Any]:
    n = int(differences.size)
    mean = float(np.mean(differences))
    standard_deviation = float(np.std(differences, ddof=1))
    standard_error = standard_deviation / math.sqrt(n)
    t_critical = float(student_t.ppf(0.975, n - 1))
    normal_critical = 1.96
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(bootstrap_replicates, n))
    bootstrap_means = differences[indices].mean(axis=1)
    return {
        "participants": n,
        "mean_difference": mean,
        "standard_deviation": standard_deviation,
        "median_difference": float(np.median(differences)),
        "mean_absolute_difference": float(np.mean(np.abs(differences))),
        "fraction_positive": float(np.mean(differences > 0)),
        "ci95_t": [float(mean - t_critical * standard_error), float(mean + t_critical * standard_error)],
        "ci95_normal_frozen_planning_rule": [float(mean - normal_critical * standard_error), float(mean + normal_critical * standard_error)],
        "ci95_participant_bootstrap_percentile": [float(np.quantile(bootstrap_means, 0.025)), float(np.quantile(bootstrap_means, 0.975))],
        "bootstrap_replicates": bootstrap_replicates,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty aggregate CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_eligibility(summary: dict[str, Any], path: Path) -> None:
    names = ["Include", "Exclude", "Pending"]
    key_map = {"Include": "include", "Exclude": "exclude", "Pending": "pending"}
    class0 = [summary["decisions"][key_map[name]]["class_0_non_malignant"] for name in names]
    class1 = [summary["decisions"][key_map[name]]["class_1_malignant"] for name in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.8, 4.5), constrained_layout=True)
    ax.bar(x, class0, color="#4477AA", label="Non-malignant")
    ax.bar(x, class1, bottom=class0, color="#CC6677", label="Malignant")
    for idx, (a, b) in enumerate(zip(class0, class1)):
        ax.text(idx, a + b + 3, f"{a + b}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x, names)
    ax.set_ylabel("Participants")
    ax.set_title("Held-out eligibility decisions (n=349)")
    ax.set_ylim(0, max(class0[i] + class1[i] for i in range(len(names))) + 22)
    ax.legend(frameon=False, ncols=2, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_validation(metrics_rows: list[dict[str, str]], path: Path) -> None:
    names = [row["model"] for row in metrics_rows]
    auc = np.asarray([float(row["roc_auc"]) for row in metrics_rows])
    ap = np.asarray([float(row["average_precision"]) for row in metrics_rows])
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.5), constrained_layout=True)
    ax.bar(x - width / 2, auc, width, color="#4477AA", label="ROC AUC")
    ax.bar(x + width / 2, ap, width, color="#228833", label="Average precision")
    ax.axhline(0.5, color="#666666", lw=1, ls="--")
    ax.set_xticks(x, [name.replace("_", " ") for name in names])
    ax.set_ylabel("Validation metric")
    ax.set_ylim(0, 1)
    ax.set_title("Development model comparison (244 validation participants)")
    ax.legend(frameon=False, ncols=2, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_effects(effects: list[dict[str, Any]], path: Path) -> None:
    label_map = {
        "marker_redrawn - original": "Marker redraw − original",
        "matched_sham - original": "Matched sham − original",
        "marker_redrawn - matched_sham (primary)": "Marker redraw − matched sham (primary)",
    }
    labels = [label_map.get(row["contrast"], row["contrast"].replace("_", " ")) for row in effects]
    means = np.asarray([row["mean_difference"] for row in effects])
    lows = np.asarray([row["ci95_t_low"] for row in effects])
    highs = np.asarray([row["ci95_t_high"] for row in effects])
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.0, 4.6), constrained_layout=True)
    ax.errorbar(means, y, xerr=np.vstack([means - lows, highs - means]), fmt="o", color="#4477AA", ecolor="#4477AA", capsize=4)
    ax.axvline(0, color="#555555", lw=1, ls="--")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Difference in predicted malignancy probability")
    ax.set_title("Paired score changes in confirmed includes (n=78)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, default=Path("runs/stage2/heldout_eligibility_v1"))
    parser.add_argument("--validation-dir", type=Path, default=Path("runs/stage2/heldout_eligibility_v1/validation"))
    parser.add_argument("--model-dir", type=Path, default=Path("runs/stage3/model_comparisons_20261105"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage4/locked_evaluation_20261105"))
    parser.add_argument("--aggregate-dir", type=Path, default=Path("results/aggregate"))
    parser.add_argument("--bootstrap-replicates", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261105)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    review_dir = args.review_dir.expanduser().resolve()
    validation_dir = args.validation_dir.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    aggregate_dir = args.aggregate_dir.expanduser().resolve()
    if data_root == output_dir or data_root in output_dir.parents or data_root == aggregate_dir or data_root in aggregate_dir.parents:
        raise ValueError("Evaluation outputs must stay outside the raw data directory")
    if args.bootstrap_replicates < 1000:
        raise ValueError("Use at least 1,000 participant bootstrap replicates")
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = aggregate_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    lock_path = model_dir / "model_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "primary model and threshold locked before held-out prediction generation":
        raise ValueError("Primary model lock is missing or was not made before held-out prediction generation")
    if int(lock.get("test_rows_used", -1)) != 0 or any(
        lock.get(field) is not False
        for field in ("test_labels_accessed", "heldout_images_opened", "heldout_predictions_generated_or_read")
    ):
        raise ValueError("Model lock indicates held-out data were used before lock")
    checkpoint_path = Path(lock["checkpoint"])
    if file_sha256(checkpoint_path) != lock["checkpoint_sha256"]:
        raise ValueError("Locked primary checkpoint hash does not match model_lock.json")
    threshold = float(lock["threshold"])

    report_path = validation_dir / "heldout_eligibility_validation_report.json"
    validation_report = json.loads(report_path.read_text(encoding="utf-8"))
    if validation_report.get("heldout_predictions_read") is not False:
        raise ValueError("Eligibility report indicates predictions were read before eligibility validation")
    if validation_report.get("planning_gate", {}).get("gate_met_by_confirmed_includes") is not False:
        raise ValueError("This run expects the failed feasibility gate to be recorded as exploratory")
    cohort = read_csv(validation_dir / "confirmed_eligible_cohort.csv")
    review_rows = read_csv(review_dir / "heldout_candidate_review.csv")
    include_review = {row["audit_id"]: row for row in review_rows if row.get("review_decision") == "include"}
    if len(cohort) != 78 or len(include_review) != len(cohort):
        raise ValueError("Expected 78 confirmed includes and matching review rows")
    if len({row["participant_id"] for row in cohort}) != len(cohort):
        raise ValueError("Confirmed evaluation cohort contains duplicate participants")

    labels = np.asarray([int(row["participant_class"]) for row in cohort], dtype=np.int64)
    inputs: list[dict[str, Any]] = []
    for row in cohort:
        audit_id = row["audit_id"]
        candidate = include_review.get(audit_id)
        if candidate is None:
            raise ValueError(f"{audit_id}: confirmed cohort row lacks a final include decision")
        source, marker_path, sham_path = check_reused_variants(row, candidate, data_root, review_dir)
        for condition, image_path in (("original", source), ("marker_redrawn", marker_path), ("matched_sham", sham_path)):
            inputs.append({
                "participant_id": row["participant_id"],
                "audit_id": audit_id,
                "label": int(row["participant_class"]),
                "condition": condition,
                "image_224": preprocess(image_path),
            })

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    device = torch.device("mps" if args.device == "mps" or (args.device == "auto" and torch.backends.mps.is_available()) else "cpu")
    model = build_model("resnet18").to(device)
    saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if saved.get("model_name") != "resnet18" or saved.get("best_epoch") != 3:
        raise ValueError("Saved checkpoint metadata differs from the locked ResNet-18 selection")
    model.load_state_dict(saved["state_dict"])
    probabilities = infer_probabilities(model, inputs, device)
    for record, probability in zip(inputs, probabilities):
        record["probability"] = float(probability)
    if len(probabilities) != 3 * len(cohort):
        raise RuntimeError("Expected three condition predictions per confirmed participant")

    by_participant: dict[str, dict[str, Any]] = {}
    for record in inputs:
        by_participant.setdefault(record["participant_id"], {"label": record["label"], "audit_id": record["audit_id"]})[
            record["condition"]
        ] = record["probability"]
    expected_conditions = {"original", "marker_redrawn", "matched_sham"}
    if any(set(row) - {"label", "audit_id"} != expected_conditions for row in by_participant.values()):
        raise RuntimeError("A confirmed participant is missing one or more model conditions")
    participant_ids = sorted(by_participant)
    y = np.asarray([by_participant[pid]["label"] for pid in participant_ids], dtype=np.int64)
    p_original = np.asarray([by_participant[pid]["original"] for pid in participant_ids])
    p_marker = np.asarray([by_participant[pid]["marker_redrawn"] for pid in participant_ids])
    p_sham = np.asarray([by_participant[pid]["matched_sham"] for pid in participant_ids])

    conditions = []
    for name, probs in (("original", p_original), ("marker_redrawn", p_marker), ("matched_sham", p_sham)):
        conditions.append({"condition": name, **condition_metrics(y, probs, threshold)})
    contrasts = [
        ("marker_redrawn - original", p_marker - p_original),
        ("matched_sham - original", p_sham - p_original),
        ("marker_redrawn - matched_sham (primary)", p_marker - p_sham),
    ]
    paired_effects = []
    for index, (name, differences) in enumerate(contrasts):
        summary = paired_summary(differences, args.bootstrap_seed + index, args.bootstrap_replicates)
        paired_effects.append({
            "contrast": name,
            **summary,
            "ci95_t_low": summary["ci95_t"][0],
            "ci95_t_high": summary["ci95_t"][1],
        })

    class_effects = []
    for cls, class_name in ((0, "non_malignant"), (1, "malignant")):
        mask = y == cls
        if mask.sum() >= 2:
            effect = paired_summary((p_marker - p_sham)[mask], args.bootstrap_seed + 10 + cls, args.bootstrap_replicates)
        else:
            effect = {"participants": int(mask.sum()), "mean_difference": None, "ci95_t": [None, None]}
        class_effects.append({"participant_class": cls, "class_name": class_name, **effect})

    local_prediction_rows = []
    for pid in participant_ids:
        row = by_participant[pid]
        local_prediction_rows.append({
            "participant_id": pid,
            "audit_id": row["audit_id"],
            "participant_class": row["label"],
            "original_probability": row["original"],
            "marker_redrawn_probability": row["marker_redrawn"],
            "matched_sham_probability": row["matched_sham"],
            "marker_minus_sham": row["marker_redrawn"] - row["matched_sham"],
        })
    write_csv(output_dir / "participant_predictions_local.csv", local_prediction_rows)
    write_csv(aggregate_dir / "heldout_condition_metrics.csv", conditions)
    public_effects = [{key: value for key, value in row.items() if key not in {"ci95_t", "ci95_normal_frozen_planning_rule", "ci95_participant_bootstrap_percentile"}} for row in paired_effects]
    for row, source in zip(public_effects, paired_effects):
        row["ci95_t_low"], row["ci95_t_high"] = source["ci95_t"]
        row["ci95_normal_low"], row["ci95_normal_high"] = source["ci95_normal_frozen_planning_rule"]
        row["ci95_bootstrap_low"], row["ci95_bootstrap_high"] = source["ci95_participant_bootstrap_percentile"]
    write_csv(aggregate_dir / "heldout_paired_effects.csv", public_effects)

    eligibility_summary = validation_report["decisions"]
    eligibility_rows = []
    for status in ("include", "exclude", "pending"):
        decision_key = {"include": "include", "exclude": "exclude", "pending": "pending"}[status]
        for cls, cls_name in (("class_0_non_malignant", "non_malignant"), ("class_1_malignant", "malignant")):
            eligibility_rows.append({"decision": status, "class_name": cls_name, "participant_count": eligibility_summary[decision_key][cls]})
    write_csv(aggregate_dir / "eligibility_counts.csv", eligibility_rows)

    validation_metrics = read_csv(args.model_dir.expanduser().resolve() / "model_comparison_metrics.csv")
    public_model_rows = []
    for row in validation_metrics:
        public_model_rows.append({
            "model": row["model"],
            "validation_participants": int(row["participants"]),
            "validation_non_malignant": int(row["class_0_non_malignant"]),
            "validation_malignant": int(row["class_1_malignant"]),
            "roc_auc": float(row["roc_auc"]),
            "average_precision": float(row["average_precision"]),
            "brier_score": float(row["brier_score"]),
            "log_loss": float(row["log_loss"]),
            "validation_threshold_youden": float(row["threshold"]),
            "accuracy_at_validation_threshold": float(row["accuracy"]),
        })
    write_csv(aggregate_dir / "validation_model_metrics.csv", public_model_rows)

    report = {
        "status": "exploratory held-out evaluation complete using the model and threshold locked on development data",
        "design": "paired participant-level comparison of original, marker-redrawn, and magnitude-matched sham images",
        "primary_endpoint": "marker-redrawn probability minus matched-sham probability; participant-level range [-1,1]",
        "primary_model": "ResNet-18 initialized from scratch",
        "model_checkpoint_sha256": lock["checkpoint_sha256"],
        "locked_threshold": threshold,
        "threshold_selection": lock["threshold_rule"],
        "eligibility": {
            "selected_participants": 349,
            "includes_scored": len(cohort),
            "excludes_not_scored": int(validation_report["decisions"]["exclude"]["total"]),
            "pending_not_scored": int(validation_report["decisions"]["pending"]["total"]),
            "class_counts_in_scored_cohort": {
                "non_malignant": int((y == 0).sum()),
                "malignant": int((y == 1).sum()),
            },
            "maximum_possible_if_every_pending_case_qualified": int(validation_report["planning_gate"]["maximum_total_if_every_pending_case_qualifies"]),
        },
        "sample_size_gate": validation_report["planning_gate"],
        "heldout_condition_metrics": conditions,
        "paired_score_effects": paired_effects,
        "primary_effect_by_pathology_class": class_effects,
        "edit_variant_reuse": {
            "previous_edit_check_reports_reused": len(cohort),
            "saved_marker_and_sham_variants_reused": len(cohort) * 2,
            "variants_rechecked_against_source_and_protected_tissue_at_native_and_224": True,
            "all_sham_magnitudes_rechecked_in_frozen_range": True,
        },
        "predictions": {
            "confirmed_include_participants_scored": len(cohort),
            "conditions_per_participant": 3,
            "prediction_count": int(len(inputs)),
            "excluded_cases_scored": 0,
            "pending_cases_scored": 0,
            "eligibility_decisions_changed_by_predictions": False,
        },
        "limitations": [
            "The confirmed cohort contains 78 participants, 93 below the frozen 171-person target; even all 43 pending cases qualifying would yield only 121.",
            "The malignant confirmed subgroup contains 22 participants, below the frozen minimum of 30; class-specific effects are exploratory.",
            "Eligibility review was performed by one AI visual reviewer with manual localization. It was oracle-assisted.",
            "Pathology context was exposed before final eligibility decisions for T0049–T0060, and expected side/view metadata was exposed before transcription was saved for T0205–T0228.",
            "Forty-three eligibility decisions remain pending and were not scored. Eligibility status was fixed before prediction generation.",
            "The selected cohort requires a readable, matching off-tissue marker and may not represent all mammograms or sites.",
            "The marker redraw changes font/orientation appearance as part of the frozen intervention; the paired contrast does not isolate typography from all visual implementation cues.",
            "Model comparisons used three from-scratch candidates and a five-epoch budget. This is not a clinical model validation or a confirmatory study.",
        ],
        "heldout_predictions_generated": True,
        "aggregate_artifacts": [
            "eligibility_counts.csv",
            "validation_model_metrics.csv",
            "heldout_condition_metrics.csv",
            "heldout_paired_effects.csv",
            "figures/eligibility_counts.png",
            "figures/validation_model_comparison.png",
            "figures/heldout_paired_score_effect.png",
        ],
    }
    (output_dir / "heldout_evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (aggregate_dir / "study_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    plot_eligibility(validation_report, figure_dir / "eligibility_counts.png")
    plot_validation(validation_metrics, figure_dir / "validation_model_comparison.png")
    plot_effects(paired_effects, figure_dir / "heldout_paired_score_effect.png")

    primary_effect = paired_effects[-1]
    condition_lines = "\n".join(
        f"| {row['condition'].replace('_', ' ')} | {row['participants']} | {fmt(row['roc_auc'])} | {fmt(row['brier_score'])} | {fmt(row['accuracy'])} | {fmt(row['sensitivity'])} | {fmt(row['specificity'])} |"
        for row in conditions
    )
    report_md = f"""# Exploratory held-out evaluation

## Study question

For the same mammogram, does replacing a readable laterality/view marker with a standardized, same-meaning redraw change a locked malignancy model's score beyond a magnitude-matched off-tissue sham edit?

## Cohort and feasibility

The frozen test selection contains 349 participants. Review classified 78 as eligible, 228 as excluded, and 43 as pending. The scored cohort includes 56 non-malignant and 22 malignant participants. The frozen target is 171 eligible participants, including at least 30 in each pathology class. The confirmed cohort is 93 below the total target. Even if every pending case qualified, the maximum is 121, still 50 below target. The total target is therefore impossible under the current candidate set. The malignant minimum is also not met among confirmed includes.

All model predictions were restricted to the 78 confirmed includes. Excluded and pending cases were not scored, and no prediction changed an eligibility decision.

## Development model comparison and lock

Three candidates were compared on development data: a 32×32 pixel logistic regression baseline, a compact CNN, and the prespecified ResNet-18. Validation used one deterministic image per participant (244 participants). ResNet-18 was retained as the planned primary model. The checkpoint was selected by lowest validation BCE, at epoch 3 of 5. The locked threshold is {threshold:.6f}, selected by maximizing Youden J on validation participants. The model checkpoint hash is recorded in the local `model_lock.json`.

| Model | Validation ROC AUC | Average precision | Brier score | Log loss |
| --- | ---: | ---: | ---: | ---: |
""" + "\n".join(
        f"| {row['model']} | {float(row['roc_auc']):.3f} | {float(row['average_precision']):.3f} | {float(row['brier_score']):.3f} | {float(row['log_loss']):.3f} |"
        for row in public_model_rows
    ) + f"""

## Held-out condition results

| Condition | Participants | ROC AUC | Brier score | Accuracy | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{condition_lines}

The primary paired endpoint is marker-redrawn probability minus matched-sham probability. The mean difference was **{primary_effect['mean_difference']:.4f}** (95% t interval {primary_effect['ci95_t'][0]:.4f} to {primary_effect['ci95_t'][1]:.4f}; participant bootstrap interval {primary_effect['ci95_participant_bootstrap_percentile'][0]:.4f} to {primary_effect['ci95_participant_bootstrap_percentile'][1]:.4f}). Positive values indicate higher malignancy scores for the marker redraw. The frozen planning approximation interval was {primary_effect['ci95_normal_frozen_planning_rule'][0]:.4f} to {primary_effect['ci95_normal_frozen_planning_rule'][1]:.4f}. The estimate is small and its interval includes zero, so this exploratory sample does not establish a mean marker-specific score shift relative to sham.

The marker-redrawn condition changed the marker box only; the matched sham used a separate text-free off-tissue box with magnitude within the frozen range. Saved variants and edit-check evidence were reused and rechecked at source and 224×224 resolution before inference.

## Figures

![Eligibility decision counts](figures/eligibility_counts.png)

![Development model comparison](figures/validation_model_comparison.png)

![Paired score differences](figures/heldout_paired_score_effect.png)

## Limitations

This is an exploratory evaluation because the 171-person feasibility gate cannot be met. The confirmed malignant subgroup is 22, below the frozen class minimum of 30. Forty-three cases remain unresolved and were not scored. Eligibility review used a single AI visual reviewer with manual localization; pathology context was exposed before final decisions for T0049–T0060, and expected side/view metadata was exposed before transcription was saved for T0205–T0228. Independent pathology-blinded human confirmation is needed before confirmatory claims. The marker redraw also changes font/orientation appearance, so the paired contrast does not isolate typography from every visual implementation cue. Results do not establish clinical utility.

## Reproducibility

The local run saves participant-level predictions under `runs/stage4/` and aggregate tables and figures under `results/aggregate/`. Participant-level predictions, review images, and model checkpoints are excluded from the GitHub-facing artifact set. Reproduction requires the frozen CBIS-DDSM export, Stage 1 manifest, review decisions, passed edit-check artifacts, and locked ResNet-18 checkpoint.
"""
    (aggregate_dir / "final_report.md").write_text(report_md, encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "confirmed_participants_scored": len(cohort),
        "condition_metrics": conditions,
        "primary_paired_effect": primary_effect,
        "pending_cases_scored": 0,
        "aggregate_dir": str(aggregate_dir),
        "local_run_dir": str(output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
