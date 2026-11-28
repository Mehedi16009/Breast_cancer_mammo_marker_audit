"""Regression checks for source retention, controls and native CLAHE."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from contrast_rotation import variants


class TransformTests(unittest.TestCase):
    def test_controls_and_source_retention(self):
        source = np.full((260, 110), 90, dtype=np.uint8)
        source[0:15, 0:15] = 255
        image = Image.fromarray(source)
        before = image.tobytes()
        result, geometry = variants(image, [-5, 5], 2, 8)
        self.assertEqual(image.tobytes(), before)
        self.assertEqual(set(result), {"original", "clahe", "padded_0", "rotation_-5", "rotation_+5"})
        np.testing.assert_array_equal(result["original"], np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR)))
        expected = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(source)
        np.testing.assert_array_equal(result["clahe"], np.asarray(Image.fromarray(expected).resize((224, 224), Image.Resampling.BILINEAR)))
        width, height = geometry["canvas_size"]
        self.assertGreater(width, image.width)
        self.assertGreater(height, image.height)
        for condition in result.values():
            self.assertEqual(condition.shape, (224, 224))
            self.assertEqual(condition.dtype, np.uint8)
        # Full-image area should be stable under a small rotation on the common canvas.
        control_mass = float(result["padded_0"].sum())
        for name in ("rotation_-5", "rotation_+5"):
            self.assertLess(abs(float(result[name].sum()) / control_mass - 1), .025)

    def test_zero_control_and_invalid_angles(self):
        image = Image.new("L", (100, 100), 100)
        result, _ = variants(image, [0], 2, 8)
        self.assertEqual(set(result), {"original", "clahe", "padded_0"})
        for angle in (float("nan"), 90):
            with self.assertRaises(ValueError):
                variants(image, [angle], 2, 8)


if __name__ == "__main__":
    unittest.main()
