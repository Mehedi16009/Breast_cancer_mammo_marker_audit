#!/usr/bin/env python3
"""Timed ResNet-18 pilot using only frozen train/validation participants."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18


class MammogramDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], data_root: Path):
        self.rows = rows
        self.data_root = data_root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        path = self.data_root / row["jpeg_path"]
        with Image.open(path) as opened:
            image = opened.convert("L").resize((224, 224), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - 0.5) / 0.5
        tensor = torch.from_numpy(array).unsqueeze(0).repeat(3, 1, 1)
        return tensor, torch.tensor(float(row["binary_label"]), dtype=torch.float32)


def read_development_rows(manifest_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    with manifest_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        column = {name: header.index(name) for name in ("split", "analysis_eligible", "participant_id", "jpeg_path", "binary_label")}
        train_rows: list[dict[str, Any]] = []
        val_rows: list[dict[str, Any]] = []
        for values in reader:
            split = values[column["split"]]
            if split not in {"train", "val"}:
                continue
            if values[column["analysis_eligible"]].strip().lower() != "true":
                continue
            label = values[column["binary_label"]]
            if label not in {"0", "1"}:
                continue
            row = {
                "participant_id": values[column["participant_id"]],
                "jpeg_path": values[column["jpeg_path"]],
                "binary_label": int(label),
            }
            (train_rows if split == "train" else val_rows).append(row)
    train_people = {row["participant_id"] for row in train_rows}
    val_people = {row["participant_id"] for row in val_rows}
    overlap = train_people & val_people
    if overlap:
        raise RuntimeError(f"Frozen train/validation split has participant overlap: {sorted(overlap)[:5]}")
    if not train_rows or not val_rows:
        raise RuntimeError("Frozen train and validation partitions must both contain eligible labeled images")
    return train_rows, val_rows


def deterministic_limit(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    if limit <= 0 or len(rows) <= limit:
        return rows
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    return [rows[index] for index in sorted(indices[:limit])]


def train_one_epoch(model: nn.Module, loader: DataLoader, device: torch.device, optimizer: torch.optim.Optimizer, loss_fn: nn.Module) -> dict[str, Any]:
    model.train()
    losses: list[float] = []
    started = time.monotonic()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images).squeeze(1)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    if device.type == "mps":
        torch.mps.synchronize()
    return {"batches": len(losses), "mean_batch_bce": float(np.mean(losses)), "seconds": round(time.monotonic() - started, 3)}


def evaluate_one_pass(model: nn.Module, loader: DataLoader, device: torch.device, loss_fn: nn.Module) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    started = time.monotonic()
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images).squeeze(1)
            losses.append(float(loss_fn(logits, labels).detach().cpu()))
    if device.type == "mps":
        torch.mps.synchronize()
    return {"batches": len(losses), "mean_batch_bce": float(np.mean(losses)), "seconds": round(time.monotonic() - started, 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("runs/stage1/frozen_image_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage3/development_pilot"))
    parser.add_argument("--max-train-examples", type=int, default=128)
    parser.add_argument("--max-val-examples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_train_examples < 1 or args.max_val_examples < 1:
        raise ValueError("Batch size and example limits must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    all_train, all_val = read_development_rows(args.manifest)
    train_rows = deterministic_limit(all_train, args.max_train_examples, args.seed)
    val_rows = deterministic_limit(all_val, args.max_val_examples, args.seed + 1)

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available in this process")
    device = torch.device("mps" if args.device == "mps" or (args.device == "auto" and torch.backends.mps.is_available()) else "cpu")
    train_loader = DataLoader(MammogramDataset(train_rows, args.data_root), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(MammogramDataset(val_rows, args.data_root), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    started = time.monotonic()
    train_summary = train_one_epoch(model, train_loader, device, optimizer, loss_fn)
    val_summary = evaluate_one_pass(model, val_loader, device, loss_fn)
    total_seconds = round(time.monotonic() - started, 3)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "resnet18_development_pilot.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "seed": args.seed,
        "device": str(device),
        "architecture": "torchvision.resnet18(weights=None), linear binary head",
        "train_participant_ids": sorted({row["participant_id"] for row in train_rows}),
        "validation_participant_ids": sorted({row["participant_id"] for row in val_rows}),
    }, checkpoint_path)
    report = {
        "status": "development-only timed pilot completed",
        "frozen_manifest": str(args.manifest.resolve()),
        "data_root": str(args.data_root.resolve()),
        "architecture": "torchvision.resnet18(weights=None), linear binary head",
        "device": str(device),
        "seed": args.seed,
        "input_size": [224, 224],
        "preprocessing": "grayscale JPEG, bilinear resize, replicated to 3 channels, scaled to [-1,1]",
        "optimizer": "AdamW(lr=1e-4)",
        "batch_size": args.batch_size,
        "train_images_available": len(all_train),
        "validation_images_available": len(all_val),
        "train_images_used": len(train_rows),
        "validation_images_used": len(val_rows),
        "train_participants_used": len({row["participant_id"] for row in train_rows}),
        "validation_participants_used": len({row["participant_id"] for row in val_rows}),
        "train_one_epoch": train_summary,
        "validation_one_pass": val_summary,
        "total_pilot_seconds": total_seconds,
        "train_images_per_second": round(len(train_rows) / max(train_summary["seconds"], 1e-9), 3),
        "checkpoint": str(checkpoint_path.resolve()),
        "test_rows_used": 0,
        "test_labels_accessed": False,
        "heldout_images_opened": False,
        "heldout_predictions_generated_or_read": False,
        "interpretation": "Throughput/forward-backward feasibility only; this short run is not a model selection or performance result.",
    }
    report_path = args.output_dir / "development_pilot_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
