#!/usr/bin/env python3
"""Compare fixed model candidates on train/validation participants only.

ResNet-18 remains the planned primary model. Validation selects checkpoints and
the ResNet-18 operating threshold. No test rows, labels, images, or predictions
are used by this script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18

MODEL_SIZE = (224, 224)
PIXEL_BASELINE_SIZE = (32, 32)
PRIMARY_MODEL = "resnet18"


def read_development_rows(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"split", "analysis_eligible", "participant_id", "jpeg_path", "binary_label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Frozen manifest lacks columns: {sorted(required - set(reader.fieldnames or []))}")
        for source in reader:
            split = source.get("split", "")
            if split not in {"train", "val"}:
                continue
            if (source.get("analysis_eligible") or "").strip().lower() != "true":
                continue
            label = (source.get("binary_label") or "").strip()
            if label not in {"0", "1"}:
                continue
            row = {
                "participant_id": source["participant_id"],
                "jpeg_path": source["jpeg_path"],
                "binary_label": int(label),
            }
            (train_rows if split == "train" else val_rows).append(row)
    if not train_rows or not val_rows:
        raise ValueError("Frozen train and validation partitions must both contain labeled images")
    train_people = {row["participant_id"] for row in train_rows}
    val_people = {row["participant_id"] for row in val_rows}
    if train_people & val_people:
        raise ValueError("Frozen train/validation participants overlap")
    return train_rows, val_rows


def select_one_per_participant(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    by_person: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_person[row["participant_id"]].append(row)
    return [
        min(
            options,
            key=lambda row: (
                hashlib.sha256(f"{seed}|{row['participant_id']}|{row['jpeg_path']}".encode()).hexdigest(),
                row["jpeg_path"],
            ),
        )
        for _, options in sorted(by_person.items())
    ]


def participant_labels(rows: list[dict[str, Any]]) -> dict[str, int]:
    labels: dict[str, int] = defaultdict(int)
    for row in rows:
        labels[row["participant_id"]] = max(labels[row["participant_id"]], int(row["binary_label"]))
    return dict(labels)


def read_gray(path: Path, size: tuple[int, int] = MODEL_SIZE) -> np.ndarray:
    with Image.open(path) as opened:
        image = opened.convert("L").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def development_arrays(rows: list[dict[str, Any]], data_root: Path, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    features = [read_gray(data_root / row["jpeg_path"], size).reshape(-1) for row in rows]
    labels = np.asarray([int(row["binary_label"]) for row in rows], dtype=np.int64)
    return np.stack(features), labels


class MammogramDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], data_root: Path, participant_weighted: bool = True):
        self.rows = rows
        self.data_root = data_root
        counts = Counter(row["participant_id"] for row in rows)
        self.weights = {
            pid: 1.0 / count if participant_weighted else 1.0
            for pid, count in counts.items()
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        array = read_gray(self.data_root / row["jpeg_path"])
        array = (array - 0.5) / 0.5
        image = torch.from_numpy(array).unsqueeze(0)
        if row.get("three_channel", False):
            image = image.repeat(3, 1, 1)
        return (
            image,
            torch.tensor(float(row["binary_label"]), dtype=torch.float32),
            torch.tensor(self.weights[row["participant_id"]], dtype=torch.float32),
        )


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(96, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(value).flatten(1))


def build_model(name: str) -> nn.Module:
    if name == "resnet18":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    if name == "small_cnn":
        return SmallCNN()
    raise ValueError(f"Unknown torch model: {name}")


def val_logits(model: nn.Module, rows: list[dict[str, Any]], data_root: Path, device: torch.device, three_channel: bool) -> np.ndarray:
    model.eval()
    result: list[float] = []
    dataset_rows = [dict(row, three_channel=three_channel) for row in rows]
    loader = DataLoader(MammogramDataset(dataset_rows, data_root, participant_weighted=False), batch_size=32, shuffle=False, num_workers=0)
    with torch.no_grad():
        for images, _, _ in loader:
            images = images.to(device)
            result.extend(model(images).reshape(-1).detach().cpu().numpy().astype(float).tolist())
    return np.asarray(result, dtype=np.float64)


def train_torch_model(
    name: str,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    val_labels: np.ndarray,
    data_root: Path,
    out_dir: Path,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    three_channel = name == "resnet18"
    train_data_rows = [dict(row, three_channel=three_channel) for row in train_rows]
    train_data = MammogramDataset(train_data_rows, data_root)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)
    model = build_model(name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    started = time.monotonic()

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses: list[float] = []
        for images, labels, weights in train_loader:
            images, labels, weights = images.to(device), labels.to(device), weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images).reshape(-1)
            loss_items = loss_fn(logits, labels)
            loss = (loss_items * weights).sum() / weights.sum().clamp_min(1e-8)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        logits = val_logits(model, val_rows, data_root, device, three_channel)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
        val_loss = float(log_loss(val_labels, probs, labels=[0, 1]))
        history.append({"epoch": epoch, "mean_train_batch_bce": float(np.mean(batch_losses)), "validation_bce": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError(f"No checkpoint selected for {name}")
    model.load_state_dict(best_state)
    logits = val_logits(model, val_rows, data_root, device, three_channel)
    elapsed = round(time.monotonic() - started, 3)
    checkpoint = out_dir / f"{name}_best_validation.pt"
    torch.save({"model_name": name, "state_dict": best_state, "seed": seed, "best_epoch": best_epoch}, checkpoint)
    return logits, {
        "model": name,
        "training_images": len(train_rows),
        "training_participants": len({row["participant_id"] for row in train_rows}),
        "validation_participants": len(val_rows),
        "epochs_run": epochs,
        "best_epoch_by_validation_bce": best_epoch,
        "best_validation_bce": best_loss,
        "optimizer": "AdamW(lr=1e-4)",
        "batch_size": batch_size,
        "participant_balanced_training_loss": True,
        "pretrained_weights": False,
        "training_seconds": elapsed,
        "checkpoint": str(checkpoint),
        "history": history,
    }


def metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel().tolist()
    return {
        "participants": int(len(labels)),
        "class_0_non_malignant": int((labels == 0).sum()),
        "class_1_malignant": int((labels == 1).sum()),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predicted)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def youden_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(labels, probabilities)
    finite = np.isfinite(thresholds)
    candidates = [(float(tpr[i] - fpr[i]), float(thresholds[i])) for i in range(len(thresholds)) if finite[i]]
    best_j = max(item[0] for item in candidates)
    tied = [threshold for score, threshold in candidates if np.isclose(score, best_j)]
    return min(tied, key=lambda threshold: (abs(threshold - 0.5), threshold))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("runs/stage1/frozen_image_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage3/model_comparisons_20261105"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epoch count and batch size must be positive")
    data_root = args.data_root.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if data_root == output_dir or data_root in output_dir.parents:
        raise ValueError("Model outputs must stay outside the raw dataset")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_rows, all_val_rows = read_development_rows(manifest_path)
    val_selected = select_one_per_participant(all_val_rows, args.seed)
    val_class = participant_labels(all_val_rows)
    val_labels = np.asarray([val_class[row["participant_id"]] for row in val_selected], dtype=np.int64)
    if len(np.unique(val_labels)) != 2:
        raise ValueError("Validation participants must include both binary classes")

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    device = torch.device("mps" if args.device == "mps" or (args.device == "auto" and torch.backends.mps.is_available()) else "cpu")
    comparisons: list[dict[str, Any]] = []
    logits_by_model: dict[str, np.ndarray] = {}

    # Linear baseline at 32x32 grayscale. Each participant's images contribute
    # equal total sample weight despite differing image counts.
    pixel_started = time.monotonic()
    pixel_train_x, pixel_train_y = development_arrays(train_rows, data_root, PIXEL_BASELINE_SIZE)
    pixel_val_x, _ = development_arrays(val_selected, data_root, PIXEL_BASELINE_SIZE)
    train_counts = Counter(row["participant_id"] for row in train_rows)
    pixel_weights = np.asarray([1.0 / train_counts[row["participant_id"]] for row in train_rows])
    linear = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs", random_state=args.seed)
    linear.fit(pixel_train_x, pixel_train_y, sample_weight=pixel_weights)
    pixel_prob = linear.predict_proba(pixel_val_x)[:, 1]
    logits_by_model["pixel_logistic"] = np.log(np.clip(pixel_prob, 1e-7, 1 - 1e-7) / np.clip(1 - pixel_prob, 1e-7, 1))
    comparisons.append({
        "model": "pixel_logistic",
        "training_images": len(train_rows),
        "training_participants": len({row["participant_id"] for row in train_rows}),
        "validation_participants": len(val_selected),
        "representation": "flattened 32x32 grayscale pixels",
        "training_seconds": round(time.monotonic() - pixel_started, 3),
        "pretrained_weights": False,
        "participant_balanced_training_loss": True,
    })

    for name in ("small_cnn", "resnet18"):
        logits, record = train_torch_model(
            name, train_rows, val_selected, val_labels, data_root, output_dir, device,
            args.seed, args.epochs, args.batch_size,
        )
        logits_by_model[name] = logits
        comparisons.append(record)

    val_results: list[dict[str, Any]] = []
    primary_probabilities: np.ndarray | None = None
    for name, logits in logits_by_model.items():
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
        threshold = youden_threshold(val_labels, probabilities)
        summary = metrics(val_labels, probabilities, threshold)
        if name == PRIMARY_MODEL:
            primary_probabilities = probabilities
        val_results.append({"model": name, **summary})
    if primary_probabilities is None:
        raise RuntimeError("Planned primary model was not trained")

    import hashlib as _hashlib
    primary_checkpoint = output_dir / "resnet18_best_validation.pt"
    checkpoint_hash = _hashlib.sha256(primary_checkpoint.read_bytes()).hexdigest()
    threshold = next(item["threshold"] for item in val_results if item["model"] == PRIMARY_MODEL)
    lock = {
        "status": "primary model and threshold locked before held-out prediction generation",
        "primary_model": PRIMARY_MODEL,
        "architecture": "torchvision resnet18(weights=None), linear binary head",
        "initialization": "random; no pretrained weights",
        "checkpoint": str(primary_checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "threshold": threshold,
        "threshold_rule": "maximize Youden J on one deterministic validation image per participant; ties choose the threshold nearest 0.5, then lower threshold",
        "validation_selection_seed": args.seed,
        "checkpoint_rule": "lowest participant-level validation BCE over the fixed epoch budget",
        "test_rows_used": 0,
        "test_labels_accessed": False,
        "heldout_images_opened": False,
        "heldout_predictions_generated_or_read": False,
        "model_comparisons_are_development_only": True,
        "primary_model_was_prespecified_in_readme": True,
    }
    (output_dir / "model_lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    report = {
        "status": "train/validation-only model comparison complete; primary model and threshold locked",
        "manifest": str(manifest_path),
        "data_root": str(data_root),
        "seed": args.seed,
        "device": str(device),
        "input_preprocessing": "grayscale JPEG, bilinear resize to 224x224, scaled to [-1,1]; replicated to three channels for ResNet-18",
        "training_images": len(train_rows),
        "training_participants": len({row["participant_id"] for row in train_rows}),
        "validation_images_available": len(all_val_rows),
        "validation_participants_evaluated": len(val_selected),
        "validation_class_counts": {"0_non_malignant": int((val_labels == 0).sum()), "1_malignant": int((val_labels == 1).sum())},
        "validation_image_selection": "one per participant, minimum SHA256(seed|participant_id|jpeg_path); participant label is maximum binary label over validation images",
        "training_image_weighting": "each participant contributes equal total loss weight across their images",
        "model_candidates": comparisons,
        "validation_metrics": val_results,
        "primary_model": PRIMARY_MODEL,
        "model_lock": str((output_dir / "model_lock.json").resolve()),
        "heldout_rows_used": 0,
        "heldout_labels_accessed": False,
        "heldout_images_opened": False,
        "heldout_predictions_generated_or_read": False,
        "interpretation": "Model comparison and threshold selection use development participants only. The locked held-out results will be exploratory because the frozen 171-participant eligibility gate is infeasible.",
    }
    (output_dir / "model_comparison_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "model_comparison_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(val_results[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(val_results)
    private_predictions = output_dir / "validation_predictions_local.csv"
    with private_predictions.open("w", newline="", encoding="utf-8") as handle:
        fields = ["participant_id", "binary_label", *[f"{name}_probability" for name in logits_by_model]]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(val_selected):
            out = {"participant_id": row["participant_id"], "binary_label": int(val_labels[index])}
            for name, logits in logits_by_model.items():
                out[f"{name}_probability"] = float(1.0 / (1.0 + np.exp(-np.clip(logits[index], -40, 40))))
            writer.writerow(out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
