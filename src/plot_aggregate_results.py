#!/usr/bin/env python3
"""Rebuild the publication figures from aggregate CSV files only."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-dir", type=Path, default=Path("results/aggregate"))
    args = parser.parse_args()
    root = args.aggregate_dir
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    eligibility = pd.read_csv(root / "eligibility_counts.csv")
    decisions = ["include", "exclude", "pending"]
    classes = ["non_malignant", "malignant"]
    colors = {"non_malignant": "#4C78A8", "malignant": "#E45756"}
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(decisions))
    width = 0.34
    for index, label in enumerate(classes):
        values = [int(eligibility.loc[(eligibility.decision == decision) & (eligibility.class_name == label), "participant_count"].sum()) for decision in decisions]
        bars = ax.bar(x + (index - 0.5) * width, values, width, label=label.replace("_", " ").title(), color=colors[label])
        ax.bar_label(bars, padding=2, fontsize=9)
    ax.set_xticks(x, [name.title() for name in decisions])
    ax.set_ylabel("Participants")
    ax.set_title("Held-out eligibility review (n = 349)")
    ax.legend(frameon=False)
    ax.set_ylim(0, 250)
    fig.tight_layout()
    fig.savefig(figures / "eligibility_counts.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    models = pd.read_csv(root / "validation_model_metrics.csv")
    labels = models["model"].str.replace("_", " ").str.title()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0))
    y = np.arange(len(models))
    axes[0].barh(y, models["roc_auc"], color="#4C78A8")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.4, 0.8)
    axes[0].set_xlabel("ROC AUC")
    axes[0].set_title("Validation discrimination")
    axes[1].barh(y, models["log_loss"], color="#F2A541")
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Log loss (lower is better)")
    axes[1].set_title("Validation loss")
    fig.suptitle("Development comparison (244 validation participants)", y=1.02)
    fig.tight_layout()
    fig.savefig(figures / "validation_model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    effects = pd.read_csv(root / "heldout_paired_effects.csv")
    effect_labels = ["Marker redraw − original", "Matched sham − original", "Marker redraw − matched sham (primary)"]
    means = effects["mean_difference"].to_numpy(dtype=float)
    lows = effects["ci95_t_low"].to_numpy(dtype=float)
    highs = effects["ci95_t_high"].to_numpy(dtype=float)
    y = np.arange(len(means))
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.errorbar(means, y, xerr=np.vstack([means - lows, highs - means]), fmt="o", color="#4477AA", ecolor="#4477AA", capsize=4)
    ax.axvline(0, color="#555555", linewidth=1, linestyle="--")
    ax.set_yticks(y, effect_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Difference in predicted malignancy probability")
    ax.set_title("Paired score changes in confirmed includes (n = 78)")
    fig.tight_layout()
    fig.savefig(figures / "heldout_paired_score_effect.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    audit = pd.read_csv(root / "endpoint_audit.csv").set_index("endpoint")
    signed = audit.loc["signed_marker_minus_sham"]
    absolute = [
        ("|marker − sham|", audit.loc["absolute_marker_minus_sham"]),
        ("|marker − original|", audit.loc["absolute_marker_minus_original"]),
        ("|sham − original|", audit.loc["absolute_sham_minus_original"]),
        ("Difference in absolute movement", audit.loc["difference_absolute_movement_marker_vs_sham"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), gridspec_kw={"width_ratios": [0.8, 1.5]})
    axes[0].errorbar(float(signed["mean"]), 0,
                     xerr=[[float(signed["mean"]) - float(signed["ci95_bootstrap_low"])], [float(signed["ci95_bootstrap_high"]) - float(signed["mean"])]],
                     fmt="o", capsize=4, color="#4C78A8")
    axes[0].axvline(0, color="#888888", linewidth=1, linestyle="--")
    axes[0].set_yticks([0], ["marker − sham"])
    axes[0].set_xlim(-0.05, 0.06)
    axes[0].set_xlabel("Mean signed probability change")
    axes[0].set_title("Directional contrast")
    y = np.arange(len(absolute))
    means = [float(row["mean"]) for _, row in absolute]
    low = [mean - float(row["ci95_bootstrap_low"]) for mean, (_, row) in zip(means, absolute)]
    high = [float(row["ci95_bootstrap_high"]) - mean for mean, (_, row) in zip(means, absolute)]
    axes[1].errorbar(means, y, xerr=[low, high], fmt="o", capsize=4, color="#E45756")
    axes[1].axvline(0, color="#888888", linewidth=1, linestyle="--")
    axes[1].set_yticks(y, [label for label, _ in absolute])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Mean change / contrast; probability scale")
    axes[1].set_title("Absolute movement (post-hoc)")
    fig.suptitle("Held-out endpoint audit (78 confirmed includes)", y=1.02)
    fig.text(0.5, -0.02, "Points and participant-bootstrap 95% intervals; absolute endpoints were added after held-out results were examined.", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "heldout_endpoint_audit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Rebuilt 4 aggregate figures in {figures}")


if __name__ == "__main__":
    main()
