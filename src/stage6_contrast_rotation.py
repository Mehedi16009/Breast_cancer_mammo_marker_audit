"""Paired exploratory CLAHE/rotation evaluation of a frozen ResNet-18."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, log_loss
from torch.utils.data import DataLoader, TensorDataset
from contrast_rotation import variants

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = PROJECT_ROOT / "src"
if str(CORE_SRC) not in sys.path:
    sys.path.insert(0, str(CORE_SRC))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(probabilities, labels, threshold):
    auc = float(roc_auc_score(labels, probabilities)) if len(set(labels)) == 2 else None
    return {"auroc": auc, "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
            "accuracy": float(np.mean((probabilities >= threshold) == labels))}


def paired_interval(values, rng, repeats):
    means = [float(rng.choice(values, size=len(values), replace=True).mean()) for _ in range(repeats)]
    return [float(v) for v in np.quantile(means, [.025, .975])]


def infer_validation_compatible(model, records, device):
    """Match saved validation inference: batch size 32 and NumPy float64 sigmoid."""
    import torch

    if not records:
        return np.asarray([], dtype=np.float64)
    raw = np.stack([item["image_224"] for item in records]).astype(np.float32) / 255.0
    normalized = (raw - 0.5) / 0.5
    tensor = torch.from_numpy(normalized).unsqueeze(1).repeat(1, 3, 1, 1)
    loader = DataLoader(TensorDataset(tensor), batch_size=32, shuffle=False, num_workers=0)
    logits = []
    model.eval()
    with torch.no_grad():
        for (images,) in loader:
            logits.extend(model(images.to(device)).reshape(-1).detach().cpu().numpy().astype(float).tolist())
    values = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True,
                        help="Frozen one-row-per-participant CSV: participant_id,jpeg_path,label")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trusted local ResNet-18 checkpoint")
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--threshold", type=float, required=True, help="Threshold fixed on validation for this checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory outside raw data")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--angles", nargs="+", type=float, default=[-5, 5])
    parser.add_argument("--clip-limit", type=float, default=2)
    parser.add_argument("--grid", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or args.bootstrap < 1000:
        raise ValueError("Require a validation threshold in (0,1) and at least 1000 bootstrap draws")
    if len(args.angles) != len(set(args.angles)):
        raise ValueError("Angles must be unique")
    root = args.data_root.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    if out == root or root in out.parents:
        raise ValueError("Output must be outside the dataset")
    if sha256(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Checkpoint hash mismatch")
    rows = list(csv.DictReader(args.cohort.open(newline="", encoding="utf-8-sig")))
    if not rows or not {"participant_id", "jpeg_path", "label"}.issubset(rows[0]):
        raise ValueError("Cohort requires participant_id,jpeg_path,label")
    if len({r["participant_id"] for r in rows}) != len(rows):
        raise ValueError("Use exactly one frozen image per participant")
    if any(r["label"] not in {"0", "1"} for r in rows):
        raise ValueError("Labels must be binary")
    if any(r.get("split", args.split) != args.split for r in rows):
        raise ValueError("Cohort split differs from requested split")
    paths = [(root / r["jpeg_path"]).resolve() for r in rows]
    if any(root not in p.parents or not p.is_file() for p in paths):
        raise ValueError("All cohort JPEGs must exist inside data-root")
    import torch
    from stage3_compare_models import build_model
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    model = build_model("resnet18")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state_dict = saved.get("state_dict", saved)
    model.load_state_dict(state_dict, strict=True)
    checkpoint_threshold = saved.get("threshold")
    if checkpoint_threshold is not None and not np.isclose(float(checkpoint_threshold), args.threshold, rtol=0, atol=1e-12):
        raise ValueError("CLI threshold differs from the threshold saved inside this checkpoint")
    model.to(args.device).eval()
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(vars(args))
    plan = {k: str(v) if isinstance(v, Path) else v for k, v in plan.items()}
    plan.update(status="exploratory", cohort_sha256=sha256(args.cohort),
                preprocessing="grayscale; native CLAHE or common-canvas bilinear rotation; bilinear 224 resize; existing normalization",
                rotation_reference="padded_0", clahe_reference="original")
    # Save the chosen settings before inference; never tune from these outcomes.
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    condition_images, geometry = {}, []
    for row, path in zip(rows, paths):
        with Image.open(path) as image:
            transformed, size = variants(image, args.angles, args.clip_limit, args.grid)
        for condition, array in transformed.items():
            condition_images.setdefault(condition, []).append(array)
        geometry.append({"participant_id": row["participant_id"], **size})
    conditions = list(condition_images)
    # Keep each condition in participant order and batch it like the validation
    # pipeline. Interleaving conditions can change CPU kernel rounding slightly
    # for the rare probability that sits almost exactly on its fixed threshold.
    scores = {}
    for condition in conditions:
        records = [{"image_224": array} for array in condition_images[condition]]
        scores[condition] = infer_validation_compatible(model, records, torch.device(args.device))
    labels = np.array([int(r["label"]) for r in rows])
    rng = np.random.default_rng(args.seed)
    metrics = []
    for condition, p in scores.items():
        reference = "padded_0" if condition.startswith("rotation_") else "original"
        diff = p - scores[reference]
        record = {"condition": condition, "reference": reference, "participants": len(rows),
                  **summarize(p, labels, args.threshold),
                  "mean_signed_change": float(diff.mean()),
                  "mean_absolute_change": float(abs(diff).mean()),
                  "signed_change_ci95": paired_interval(diff, rng, args.bootstrap),
                  "absolute_change_ci95": paired_interval(abs(diff), rng, args.bootstrap),
                  "class_flip_fraction": float(np.mean((p >= args.threshold) != (scores[reference] >= args.threshold)))}
        if len(set(labels)) == 2:
            auc_differences = []
            for _ in range(args.bootstrap):
                indices = rng.integers(0, len(labels), len(labels))
                if len(set(labels[indices])) == 2:
                    auc_differences.append(float(roc_auc_score(labels[indices], p[indices]) -
                                                 roc_auc_score(labels[indices], scores[reference][indices])))
            record["auroc_difference"] = record["auroc"] - summarize(scores[reference], labels, args.threshold)["auroc"]
            record["auroc_difference_ci95"] = list(map(float, np.quantile(auc_differences, [.025, .975])))
            record["valid_auc_bootstrap_draws"] = len(auc_differences)
        metrics.append(record)
    (out / "aggregate.json").write_text(json.dumps(metrics, indent=2))
    (out / "geometry.json").write_text(json.dumps(geometry, indent=2))
    with (out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["participant_id", "label", *conditions], lineterminator="\n")
        writer.writeheader()
        writer.writerows({
            "participant_id": row["participant_id"],
            "label": row["label"],
            **{condition: float(scores[condition][index]) for condition in conditions},
        } for index, row in enumerate(rows))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    tested = [m for m in metrics if m["condition"] != "original"]
    names = [m["condition"] for m in tested]
    movement = [100 * m["mean_absolute_change"] for m in tested]
    intervals = np.array([m["absolute_change_ci95"] for m in tested]) * 100
    colors = ["#E6A03A", "#8798AA", "#088E99", "#7859A6"][:len(tested)]
    # Colormap supports arbitrary prespecified angle grids.
    if len(tested) > 4:
        colors = plt.cm.viridis(np.linspace(.15, .9, len(tested)))
    axes[0].bar(names, movement, color=colors)
    axes[0].vlines(np.arange(len(names)), intervals[:, 0], intervals[:, 1], color="#142A40")
    axes[0].set_ylabel("Mean absolute score change (percentage points)")
    axes[0].set_title("Paired movement and 95% bootstrap interval")
    axes[1].bar([m["condition"] for m in metrics], [m["auroc"] if m["auroc"] is not None else np.nan for m in metrics], color="#088E99")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("AUROC")
    axes[1].set_title("Condition-specific discrimination")
    for axis in axes:
        axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    figure.savefig(out / "comparison.png", dpi=300)
    plt.close(figure)
    (out / "COMPLETE").write_text("Evaluation complete. Inspect quality checks and results before publication.\n")
    print(json.dumps({"status": "complete", "participants": len(rows), "output": str(out)}))


if __name__ == "__main__":
    main()
