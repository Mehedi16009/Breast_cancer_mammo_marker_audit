"""Deterministic grayscale perturbations for the mammography extension."""
import math
import cv2
import numpy as np
from PIL import Image

MODEL_SIZE = (224, 224)


def variants(image: Image.Image, angles: list[float], clip_limit: float, grid: int):
    """Return model inputs and geometry, without modifying the source image."""
    if clip_limit <= 0 or grid < 1 or not angles:
        raise ValueError("Use a positive clip limit, grid size and at least one angle")
    if any(not math.isfinite(a) or abs(a) > 45 for a in angles):
        raise ValueError("Angles must be finite and within [-45, 45] degrees")
    gray = image.convert("L")
    width, height = gray.size
    radians = [math.radians(a) for a in angles]
    canvas_width = math.ceil(max(width, *(abs(width * math.cos(a)) + abs(height * math.sin(a)) for a in radians))) + 4
    canvas_height = math.ceil(max(height, *(abs(width * math.sin(a)) + abs(height * math.cos(a)) for a in radians))) + 4
    canvas = Image.new("L", (canvas_width, canvas_height), 0)
    canvas.paste(gray, ((canvas_width - width) // 2, (canvas_height - height) // 2))
    result = {"original": np.asarray(gray.resize(MODEL_SIZE, Image.Resampling.BILINEAR))}
    # Match the existing JPEG input pipeline, with CLAHE before its final resize.
    enhanced = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid)).apply(np.asarray(gray))
    result["clahe"] = np.asarray(Image.fromarray(enhanced).resize(MODEL_SIZE, Image.Resampling.BILINEAR))
    result["padded_0"] = np.asarray(canvas.resize(MODEL_SIZE, Image.Resampling.BILINEAR))
    for angle in angles:
        if angle == 0:
            continue
        rotated = canvas.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
        result[f"rotation_{angle:+g}"] = np.asarray(rotated.resize(MODEL_SIZE, Image.Resampling.BILINEAR))
    return result, {"source_size": list(gray.size), "canvas_size": list(canvas.size)}
