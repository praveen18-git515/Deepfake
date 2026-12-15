"""
Unit and integration tests for FalsifyX EXIF Orientation Correction (Phase 29).

Verifies:
1. Image without EXIF metadata retains identical dimensions and pixels.
2. EXIF orientation 1 (normal) is preserved without alteration.
3. EXIF orientation 3 (180-degree rotation) is corrected to upright.
4. EXIF orientation 6 (90-degree rotation / mobile portrait) is corrected to upright.
5. EXIF orientation 8 (270-degree rotation) is corrected to upright.
6. Invalid or missing orientation metadata is handled safely without crashing.
7. RGB output mode is guaranteed after orientation correction for all modes (RGBA, L, CMYK).
8. Existing image preprocessing pipeline compatibility ([3, 224, 224] tensor, normalization).
9. Flask image upload route (/upload) compatibility with EXIF-tagged files.
10. Video inference pipeline remains completely isolated and unchanged.
"""

import io
import os
import tempfile
import unittest
import numpy as np
from PIL import Image, ImageOps

import torch

from app.main import create_app
from configs.class_mapping import CLASS_NAMES, NUM_CLASSES
from detection.image_inference import (
    ImageInferencePipeline,
    ImageInferenceError,
    InvalidImageInputError,
    ImageReadError,
)
from detection.pipeline_manager import get_image_pipeline, get_video_pipeline


def _create_asymmetric_quadrant_image(width: int = 120, height: int = 80) -> Image.Image:
    """
    Create a synthetic test image with four distinguishable colored quadrants:
    - Top-Left:     Red   (255, 0, 0)
    - Top-Right:    Green (0, 255, 0)
    - Bottom-Left:  Blue  (0, 0, 255)
    - Bottom-Right: Yellow (255, 255, 0)
    """
    img = Image.new("RGB", (width, height))
    half_w = width // 2
    half_h = height // 2

    # Fill quadrants
    for y in range(height):
        for x in range(width):
            if x < half_w and y < half_h:
                img.putpixel((x, y), (255, 0, 0))      # Top-Left: Red
            elif x >= half_w and y < half_h:
                img.putpixel((x, y), (0, 255, 0))      # Top-Right: Green
            elif x < half_w and y >= half_h:
                img.putpixel((x, y), (0, 0, 255))      # Bottom-Left: Blue
            else:
                img.putpixel((x, y), (255, 255, 0))    # Bottom-Right: Yellow
    return img


def _save_image_with_exif_orientation(
    base_img: Image.Image,
    orientation: int,
    fmt: str = "JPEG",
) -> bytes:
    """
    Simulate a camera taking an image where the physical raster is stored rotated
    and an EXIF orientation tag is attached instructing the viewer how to rotate it.
    """
    # EXIF orientation tag values:
    # 1: 0° (upright raster)
    # 3: 180° (raster is rotated 180°)
    # 6: 90° CW (raster is rotated 270° CW, so 90° CW rotation restores it)
    # 8: 270° CW (raster is rotated 90° CW, so 270° CW rotation restores it)
    if orientation == 1:
        raster = base_img.copy()
    elif orientation == 3:
        raster = base_img.rotate(180, expand=True)
    elif orientation == 6:
        raster = base_img.rotate(90, expand=True)
    elif orientation == 8:
        raster = base_img.rotate(270, expand=True)
    else:
        raster = base_img.copy()

    exif = raster.getexif()
    exif[0x0112] = orientation

    buf = io.BytesIO()
    raster.save(buf, format=fmt, exif=exif)
    return buf.getvalue()


class TestExifOrientationCorrection(unittest.TestCase):
    """Automated unit and integration tests for EXIF orientation correction."""

    @classmethod
    def setUpClass(cls):
        # Initialize lightweight pipeline in evaluation mode on CPU
        cls.pipeline = ImageInferencePipeline(device="cpu")
        cls.base_img = _create_asymmetric_quadrant_image(width=120, height=80)

    def test_01_image_without_exif_metadata(self):
        """1. Image without EXIF metadata retains original dimensions and pixels."""
        buf = io.BytesIO()
        self.base_img.save(buf, format="PNG")  # Standard PNG without EXIF
        raw_bytes = buf.getvalue()

        corrected = self.pipeline._load_and_validate_image(raw_bytes)
        self.assertEqual(corrected.size, (120, 80))
        self.assertEqual(corrected.mode, "RGB")

        # Verify pixel colors match upright ground truth
        self.assertEqual(corrected.getpixel((10, 10)), (255, 0, 0))      # Red
        self.assertEqual(corrected.getpixel((110, 10)), (0, 255, 0))    # Green
        self.assertEqual(corrected.getpixel((10, 70)), (0, 0, 255))      # Blue
        self.assertEqual(corrected.getpixel((110, 70)), (255, 255, 0))  # Yellow

    def test_02_exif_orientation_1_normal(self):
        """2. EXIF orientation 1 (normal) preserves dimensions and pixel alignment."""
        raw_bytes = _save_image_with_exif_orientation(self.base_img, orientation=1)

        corrected = self.pipeline._load_and_validate_image(raw_bytes)
        self.assertEqual(corrected.size, (120, 80))
        self.assertEqual(corrected.mode, "RGB")

        # Verify corners
        self.assertAlmostEqual(corrected.getpixel((10, 10))[0], 255, delta=10)   # Red
        self.assertAlmostEqual(corrected.getpixel((110, 10))[1], 255, delta=10)  # Green
        self.assertAlmostEqual(corrected.getpixel((10, 70))[2], 255, delta=10)   # Blue
        self.assertAlmostEqual(corrected.getpixel((110, 70))[0], 255, delta=10)  # Yellow (R)
        self.assertAlmostEqual(corrected.getpixel((110, 70))[1], 255, delta=10)  # Yellow (G)

    def test_03_exif_orientation_3_180_degrees(self):
        """3. EXIF orientation 3 (180-degree inverted) is corrected to upright."""
        raw_bytes = _save_image_with_exif_orientation(self.base_img, orientation=3)

        corrected = self.pipeline._load_and_validate_image(raw_bytes)
        self.assertEqual(corrected.size, (120, 80))
        self.assertEqual(corrected.mode, "RGB")

        # Top-left must be restored to Red (instead of Yellow)
        r, g, b = corrected.getpixel((10, 10))
        self.assertTrue(r > 200 and g < 50 and b < 50, f"Expected Red at top-left, got {(r, g, b)}")

        # Top-right must be restored to Green (instead of Blue)
        r, g, b = corrected.getpixel((110, 10))
        self.assertTrue(r < 50 and g > 200 and b < 50, f"Expected Green at top-right, got {(r, g, b)}")

    def test_04_exif_orientation_6_90_degrees_cw(self):
        """4. EXIF orientation 6 (90-degree CW / mobile portrait) is corrected to upright."""
        raw_bytes = _save_image_with_exif_orientation(self.base_img, orientation=6)

        corrected = self.pipeline._load_and_validate_image(raw_bytes)
        # Transposition from 80x120 back to 120x80 upright
        self.assertEqual(corrected.size, (120, 80))
        self.assertEqual(corrected.mode, "RGB")

        # Top-left must be restored to Red
        r, g, b = corrected.getpixel((10, 10))
        self.assertTrue(r > 200 and g < 50 and b < 50, f"Expected Red at top-left, got {(r, g, b)}")

        # Top-right must be restored to Green
        r, g, b = corrected.getpixel((110, 10))
        self.assertTrue(r < 50 and g > 200 and b < 50, f"Expected Green at top-right, got {(r, g, b)}")

    def test_05_exif_orientation_8_270_degrees_cw(self):
        """5. EXIF orientation 8 (270-degree CW) is corrected to upright."""
        raw_bytes = _save_image_with_exif_orientation(self.base_img, orientation=8)

        corrected = self.pipeline._load_and_validate_image(raw_bytes)
        # Transposition back to 120x80 upright
        self.assertEqual(corrected.size, (120, 80))
        self.assertEqual(corrected.mode, "RGB")

        # Top-left must be restored to Red
        r, g, b = corrected.getpixel((10, 10))
        self.assertTrue(r > 200 and g < 50 and b < 50, f"Expected Red at top-left, got {(r, g, b)}")

        # Top-right must be restored to Green
        r, g, b = corrected.getpixel((110, 10))
        self.assertTrue(r < 50 and g > 200 and b < 50, f"Expected Green at top-right, got {(r, g, b)}")

    def test_06_invalid_or_missing_orientation_metadata(self):
        """6. Invalid, corrupted, or non-standard orientation metadata handled safely."""
        # Sub-case A: EXIF with invalid orientation integer (e.g. 99)
        exif_inv = self.base_img.getexif()
        exif_inv[0x0112] = 99
        buf_inv = io.BytesIO()
        self.base_img.save(buf_inv, format="JPEG", exif=exif_inv)
        corrected_inv = self.pipeline._load_and_validate_image(buf_inv.getvalue())
        self.assertEqual(corrected_inv.size, (120, 80))
        self.assertEqual(corrected_inv.mode, "RGB")

        # Sub-case B: EXIF with other metadata but no orientation tag
        exif_other = self.base_img.getexif()
        exif_other[0x010E] = "Test Image Description"  # ImageDescription
        buf_other = io.BytesIO()
        self.base_img.save(buf_other, format="JPEG", exif=exif_other)
        corrected_other = self.pipeline._load_and_validate_image(buf_other.getvalue())
        self.assertEqual(corrected_other.size, (120, 80))
        self.assertEqual(corrected_other.mode, "RGB")

        # Sub-case C: Duplicate transpose safety (calling _safe_exif_transpose twice)
        once = self.pipeline._safe_exif_transpose(self.base_img)
        twice = self.pipeline._safe_exif_transpose(once)
        self.assertEqual(once.size, twice.size)

    def test_07_rgb_output_after_correction_for_various_modes(self):
        """7. Output mode is guaranteed to be RGB for RGBA, L (grayscale), and CMYK inputs."""
        # RGBA with orientation 6
        rgba_img = Image.new("RGBA", (100, 60), (255, 0, 0, 128))
        raw_rgba = _save_image_with_exif_orientation(rgba_img.convert("RGB"), orientation=6)
        out_rgba = self.pipeline._load_and_validate_image(raw_rgba)
        self.assertEqual(out_rgba.mode, "RGB")

        # Grayscale 'L' mode
        gray_img = Image.new("L", (100, 60), 128)
        buf_gray = io.BytesIO()
        gray_img.save(buf_gray, format="JPEG")
        out_gray = self.pipeline._load_and_validate_image(buf_gray.getvalue())
        self.assertEqual(out_gray.mode, "RGB")

        # CMYK mode
        cmyk_img = Image.new("CMYK", (100, 60), (0, 255, 255, 0))
        buf_cmyk = io.BytesIO()
        cmyk_img.save(buf_cmyk, format="JPEG")
        out_cmyk = self.pipeline._load_and_validate_image(buf_cmyk.getvalue())
        self.assertEqual(out_cmyk.mode, "RGB")

    def test_08_existing_image_preprocessing_compatibility(self):
        """8. Preprocessing pipeline transforms EXIF-corrected image to valid [3, 224, 224] tensor."""
        raw_bytes = _save_image_with_exif_orientation(self.base_img, orientation=6)
        pil_corrected = self.pipeline._load_and_validate_image(raw_bytes)

        # Apply official transforms: Resize(256) -> CenterCrop(224) -> ToTensor() -> Normalize()
        tensor = self.pipeline.transforms(pil_corrected)

        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tensor.shape, torch.Size([3, 224, 224]))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(torch.isfinite(tensor).all())

    def test_09_image_inference_route_compatibility(self):
        """9. Flask POST /upload route accepts EXIF-tagged image and returns valid 200 JSON."""
        app = create_app()
        app.config["TESTING"] = True
        client = app.test_client()

        # Generate EXIF-tagged JPEG
        raw_bytes = _save_image_with_exif_orientation(self.base_img, orientation=6)

        # Authenticate session
        with client.session_transaction() as sess:
            sess["user_id"] = "admin"
            sess["username"] = "admin"

        data = {
            "file": (io.BytesIO(raw_bytes), "smartphone_portrait.jpg", "image/jpeg"),
            "modality": "image"
        }
        response = client.post("/upload", data=data, content_type="multipart/form-data")

        self.assertEqual(response.status_code, 200)
        res_json = response.get_json()
        self.assertIn("predicted_class_label", res_json)
        self.assertIn("probabilities", res_json)
        self.assertIn(res_json["predicted_class_label"], CLASS_NAMES)
        self.assertEqual(len(res_json["probabilities"]), NUM_CLASSES)
        self.assertAlmostEqual(sum(res_json["probabilities"]), 1.0, places=3)

    def test_10_video_inference_remains_unchanged(self):
        """10. Video pipeline is completely isolated and unaffected by image EXIF correction."""
        video_pipeline = get_video_pipeline(device="cpu", enforce_trained=True)
        self.assertIsNotNone(video_pipeline)
        self.assertEqual(video_pipeline.target_num_frames, 16)
        self.assertEqual(video_pipeline.model.num_classes, 3)


if __name__ == "__main__":
    unittest.main()
