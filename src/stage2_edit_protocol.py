#!/usr/bin/env python3
"""Preview-stage same-meaning marker and magnitude-matched sham edits."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

MODEL_SIZE = (224, 224)


def box_mask(box: tuple[int, int, int, int], size: tuple[int, int]) -> np.ndarray:
    width, height = size
    mask = np.zeros((height, width), dtype=bool)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = True
    return mask


def overlap(mask: np.ndarray, protected: np.ndarray) -> float:
    return float(np.logical_and(mask, protected).sum() / max(1, mask.sum()))


def model_box_mask(box: tuple[int, int, int, int], size: tuple[int, int]) -> np.ndarray:
    return np.asarray(
        Image.fromarray(box_mask(box, size).astype(np.uint8) * 255).resize(
            MODEL_SIZE, Image.Resampling.NEAREST
        )
    ) > 0


def _integral(array: np.ndarray) -> np.ndarray:
    return np.pad(array.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)


def _sum(integral: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> int:
    return int(integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0])


def _axis_positions(limit: int, box_size: int, step: int) -> list[int]:
    values = list(range(0, limit - box_size + 1, step))
    last = limit - box_size
    if not values or values[-1] != last:
        values.append(last)
    return values


def select_sham_box(
    image: Image.Image,
    marker_box: tuple[int, int, int, int],
    native_tissue: np.ndarray,
    model_tissue: np.ndarray,
    *,
    max_bright_fraction: float = 0.001,
) -> tuple[int, int, int, int]:
    """Choose a dark, text-free, off-tissue control patch of marker-box size."""
    width, height = image.size
    mx0, my0, mx1, my1 = marker_box
    box_w, box_h = mx1 - mx0, my1 - my0
    step = max(40, min(box_w, box_h) // 6)
    gap = max(50, min(box_w, box_h) // 3)
    pixels = np.asarray(image, dtype=np.uint8)
    tissue_i = _integral(native_tissue)
    intensity_i = _integral(pixels)
    square_i = _integral(pixels.astype(np.int64) ** 2)
    bright_i = _integral((pixels >= 220).astype(np.uint8))
    options: list[tuple[float, float, int, int]] = []

    for y0 in _axis_positions(height, box_h, step):
        y1 = y0 + box_h
        for x0 in _axis_positions(width, box_w, step):
            x1 = x0 + box_w
            dx = max(0, mx0 - x1, x0 - mx1)
            dy = max(0, my0 - y1, y0 - my1)
            distance = math.hypot(dx, dy)
            if distance < gap:
                continue
            area = box_w * box_h
            if _sum(tissue_i, x0, y0, x1, y1) != 0:
                continue
            cx0 = max(0, math.floor(x0 * MODEL_SIZE[0] / width) - 1)
            cy0 = max(0, math.floor(y0 * MODEL_SIZE[1] / height) - 1)
            cx1 = min(MODEL_SIZE[0], math.ceil(x1 * MODEL_SIZE[0] / width) + 1)
            cy1 = min(MODEL_SIZE[1], math.ceil(y1 * MODEL_SIZE[1] / height) + 1)
            if model_tissue[cy0:cy1, cx0:cx1].any():
                continue
            bright_fraction = _sum(bright_i, x0, y0, x1, y1) / area
            if bright_fraction > max_bright_fraction:
                continue
            mean = _sum(intensity_i, x0, y0, x1, y1) / area
            mean_square = _sum(square_i, x0, y0, x1, y1) / area
            std = math.sqrt(max(0.0, mean_square - mean * mean))
            dist_norm = distance / math.hypot(width, height)
            score = mean + 0.5 * std + 50.0 * bright_fraction - 8.0 * dist_norm
            options.append((score, -distance, x0, y0))

    if not options:
        if max_bright_fraction < 0.01:
            return select_sham_box(
                image,
                marker_box,
                native_tissue,
                model_tissue,
                max_bright_fraction=0.01,
            )
        raise ValueError("No text-free background sham box avoids the protected tissue mask")
    _, _, x0, y0 = min(options)
    return (x0, y0, x0 + box_w, y0 + box_h)


def smooth_sham_field(box: tuple[int, int, int, int]) -> np.ndarray:
    """Create a broad, feathered, non-text luminosity field for the sham patch."""
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx + 0.5) / width * 2.0 - 1.0
    ny = (yy + 0.5) / height * 2.0 - 1.0
    radius = np.sqrt(nx * nx + ny * ny)
    field = np.clip(1.0 - radius * radius, 0.0, 1.0) ** 1.5
    feather = max(12.0, min(width, height) * 0.12)
    edge_distance = np.minimum.reduce(
        [xx + 0.5, yy + 0.5, width - xx - 0.5, height - yy - 0.5]
    )
    edge_scale = np.clip(edge_distance / feather, 0.0, 1.0)
    field *= edge_scale
    mean = float(field.mean())
    if mean <= 0:
        raise ValueError("Sham field has zero area")
    return field / mean


def _variant_with_sham(
    original: Image.Image,
    box: tuple[int, int, int, int],
    field: np.ndarray,
    amplitude: float,
) -> Image.Image:
    base = np.asarray(original, dtype=np.uint8)
    result = base.copy()
    x0, y0, x1, y1 = box
    patch = base[y0:y1, x0:x1].astype(np.float32)
    edited_patch = np.clip(np.rint(patch + amplitude * field), 0, 255).astype(np.uint8)
    result[y0:y1, x0:x1] = edited_patch
    return Image.fromarray(result, mode="L")


def l1_magnitudes(original: Image.Image, variant: Image.Image) -> dict[str, int | float]:
    original_array = np.asarray(original, dtype=np.int16)
    variant_array = np.asarray(variant, dtype=np.int16)
    native_diff = np.abs(original_array - variant_array)
    original_224 = np.asarray(original.resize(MODEL_SIZE, Image.Resampling.BILINEAR), dtype=np.int16)
    variant_224 = np.asarray(variant.resize(MODEL_SIZE, Image.Resampling.BILINEAR), dtype=np.int16)
    model_diff = np.abs(original_224 - variant_224)
    return {
        "changed_native": int(np.count_nonzero(native_diff)),
        "l1_native": int(native_diff.sum()),
        "mae_native": float(native_diff.mean()),
        "changed_224": int(np.count_nonzero(model_diff)),
        "l1_224": int(model_diff.sum()),
        "mae_224": float(model_diff.mean()),
    }


def make_magnitude_matched_sham(
    original: Image.Image,
    sham_box: tuple[int, int, int, int],
    target_native_l1: int,
    target_224_l1: int,
    *,
    tolerance: float = 0.20,
) -> tuple[Image.Image, float, dict[str, int | float]]:
    """Tune a smooth background-only sham to the marker edit's native/224 L1."""
    field = smooth_sham_field(sham_box)
    width, height = original.size
    area = (sham_box[2] - sham_box[0]) * (sham_box[3] - sham_box[1])
    if target_native_l1 <= 0 or target_224_l1 <= 0:
        raise ValueError("Marker edit must have positive native and 224 L1 magnitude")
    low, high = 0.0, 255.0
    for _ in range(22):
        middle = (low + high) / 2
        variant = _variant_with_sham(original, sham_box, field, middle)
        magnitude = l1_magnitudes(original, variant)
        if magnitude["l1_native"] < target_native_l1:
            low = middle
        else:
            high = middle
    center = (low + high) / 2
    candidates = np.linspace(max(0.0, center * 0.70), min(255.0, center * 1.30), 31)
    best: tuple[float, float, Image.Image, dict[str, int | float]] | None = None
    for amplitude in candidates:
        variant = _variant_with_sham(original, sham_box, field, float(amplitude))
        magnitude = l1_magnitudes(original, variant)
        native_ratio = magnitude["l1_native"] / target_native_l1
        model_ratio = magnitude["l1_224"] / target_224_l1
        loss = max(abs(native_ratio - 1.0), abs(model_ratio - 1.0))
        if best is None or loss < best[0]:
            best = (loss, float(amplitude), variant, magnitude)
    assert best is not None
    loss, amplitude, variant, magnitude = best
    native_ratio = magnitude["l1_native"] / target_native_l1
    model_ratio = magnitude["l1_224"] / target_224_l1
    magnitude.update(
        {
            "target_l1_native": target_native_l1,
            "target_l1_224": target_224_l1,
            "ratio_native": native_ratio,
            "ratio_224": model_ratio,
            "max_relative_mismatch": loss,
            "amplitude": amplitude,
            "box_area": area,
        }
    )
    if loss > tolerance:
        raise ValueError(
            "Could not match sham magnitude within tolerance: "
            f"native ratio={native_ratio:.3f}, 224 ratio={model_ratio:.3f}, "
            f"allowed relative mismatch={tolerance:.3f}"
        )
    return variant, amplitude, magnitude
