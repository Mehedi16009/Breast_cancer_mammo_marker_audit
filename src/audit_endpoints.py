#!/usr/bin/env python3
"""Summarize signed and absolute score changes from a local prediction file.

The input is participant-level and must remain local. The CSV written here has
only aggregate rows and contains no participant or image identifiers.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def summarize(values: np.ndarray, *, seed: int, replicates: int) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("Each endpoint must contain at least two finite participant values")
    n = values.size
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half_width = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(replicates, n))
    bootstrap_means = values[indices].mean(axis=1)
    return {
        "participants": n,
        "mean": mean,
        "standard_deviation": sd,
        "ci95_t_low": mean - half_width,
        "ci95_t_high": mean + half_width,
        "ci95_bootstrap_low": float(np.quantile(bootstrap_means, 0.025)),
        "ci95_bootstrap_high": float(np.quantile(bootstrap_means, 0.975)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Local participant_predictions_local.csv; do not publish this input")
    parser.add_argument("--output-csv", type=Path, default=Path("results/aggregate/endpoint_audit.csv"))
    parser.add_argument("--bootstrap-replicates", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_261_105)
    args = parser.parse_args()
    if args.bootstrap_replicates < 1_000:
        raise ValueError("Use at least 1,000 bootstrap replicates")
    data = pd.read_csv(args.predictions)
    required = {"original_probability", "marker_redrawn_probability", "matched_sham_probability"}
    if not required.issubset(data.columns):
        raise ValueError(f"Predictions are missing columns: {sorted(required - set(data.columns))}")
    p_original = data["original_probability"].to_numpy(dtype=float)
    p_marker = data["marker_redrawn_probability"].to_numpy(dtype=float)
    p_sham = data["matched_sham_probability"].to_numpy(dtype=float)
    if not (len(p_original) == len(p_marker) == len(p_sham)):
        raise ValueError("Condition columns have unequal lengths")

    # The signed row is the contrast labeled primary by the evaluation implementation.
    # Protocol v1 did not explicitly choose signed versus absolute change.
    endpoints = [
        ("signed_marker_minus_sham", "Mean p(marker redraw) - p(sham); implementation-defined primary contrast", p_marker - p_sham,
         "Implementation-defined primary; signed/absolute choice was not explicit in protocol v1", args.bootstrap_seed + 2),
        ("absolute_marker_minus_sham", "Mean absolute participant change |p(marker redraw) - p(sham)|", np.abs(p_marker - p_sham),
         "Post-hoc descriptive endpoint added after held-out results were examined", args.bootstrap_seed + 2),
        ("absolute_marker_minus_original", "Mean absolute participant change |p(marker redraw) - p(original)|", np.abs(p_marker - p_original),
         "Post-hoc descriptive endpoint added after held-out results were examined", args.bootstrap_seed),
        ("absolute_sham_minus_original", "Mean absolute participant change |p(sham) - p(original)|", np.abs(p_sham - p_original),
         "Post-hoc descriptive endpoint added after held-out results were examined", args.bootstrap_seed + 1),
        ("difference_absolute_movement_marker_vs_sham", "Mean |p(marker redraw)-p(original)| - |p(sham)-p(original)|", np.abs(p_marker - p_original) - np.abs(p_sham - p_original),
         "Post-hoc paired contrast; no multiplicity adjustment", args.bootstrap_seed + 3),
    ]
    rows = []
    for name, definition, values, status, seed in endpoints:
        rows.append({"endpoint": name, "definition": definition, **summarize(values, seed=seed, replicates=args.bootstrap_replicates),
                     "bootstrap_replicates": args.bootstrap_replicates, "analysis_status": status})
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} aggregate endpoint rows for {len(data)} participants to {args.output_csv}")


if __name__ == "__main__":
    main()
