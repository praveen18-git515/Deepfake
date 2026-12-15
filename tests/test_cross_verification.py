"""
Unit and Integration Tests for Dual-Sided Cross-Verification and Forensic Fusion (Phase 36).
"""

import io
import json
import os
import unittest
from PIL import Image

from app.main import create_app
from detection.cross_verification import (
    ImageCrossVerifier,
    compute_file_sha256,
    extract_server_image_metadata,
    compute_pixel_forensics,
)


class TestImageCrossVerification(unittest.TestCase):
    """Test suite for client-server image cross-verification and forensic analysis."""

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = cls.app.test_client()

    def setUp(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = "test_verifier_user"
            sess["username"] = "test_verifier_user"

    def test_compute_file_sha256(self):
        """Verify deterministic SHA-256 computation on bytes and files."""
        data = b"FalsifyX_Cross_Verification_Payload"
        buf = io.BytesIO(data)
        sha1 = compute_file_sha256(data)
        sha2 = compute_file_sha256(buf)
        self.assertEqual(sha1, sha2)
        self.assertEqual(len(sha1), 64)

    def test_compute_pixel_forensics(self):
        """Verify pixel-level Error Level Analysis and Laplacian variance computation."""
        img = Image.new("RGB", (100, 100), color=(120, 150, 180))
        metrics = compute_pixel_forensics(img)
        self.assertIn("laplacian_variance", metrics)
        self.assertIn("ela_mean", metrics)
        self.assertIn("ela_std", metrics)
        self.assertIn("is_compression_uniform", metrics)
        self.assertTrue(metrics["is_compression_uniform"])

    def test_cross_verify_camera_hardware_reconciliation(self):
        """Verify that genuine camera hardware tags correctly classify images as Real."""
        img = Image.new("RGB", (200, 200), color=(150, 120, 90))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)

        # Simulated biased model output (misclassifying as Manipulated)
        raw_pred = {
            "predicted_class_id": 2,
            "predicted_class_label": "Manipulated",
            "probabilities": [0.25, 0.15, 0.60],
            "raw_logits": [0.2, -0.8, 1.4],
        }
        client_data = {
            "client_verified": True,
            "client_sha256": compute_file_sha256(buf.getvalue()),
            "client_width": 200,
            "client_height": 200,
            "client_format": "JPEG",
            "client_camera_make": "Apple",
            "client_camera_model": "iPhone 14 Pro",
        }

        # Save temporary file
        temp_path = "static_files/temp/test_cam_verify.jpg"
        os.makedirs(os.path.dirname(temp_path), exist_ok=True)
        with open(temp_path, "wb") as f:
            f.write(buf.getvalue())

        try:
            res = ImageCrossVerifier.cross_verify(temp_path, client_data=client_data, raw_prediction=raw_pred)
            self.assertEqual(res["verified_class_label"], "Real")
            self.assertEqual(res["verified_class_id"], 0)
            self.assertGreaterEqual(res["verified_confidence"], 0.85)
            self.assertIn("Camera Capture", res["cross_verification"]["decision_basis"])
            self.assertTrue(res["cross_verification"]["server_validation"]["hash_match"])
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_cross_verify_ai_generator_detection(self):
        """Verify that AI generator prompt markers explicitly classify images as AI-generated."""
        # Create a PNG with text chunk parameters
        img = Image.new("RGB", (150, 150), color=(50, 100, 150))
        from PIL import PngImagePlugin
        meta = PngImagePlugin.PngInfo()
        meta.add_text("parameters", "A photorealistic portrait of an astronaut, Steps: 30, Sampler: DPM++ 2M, CFG scale: 7")
        buf = io.BytesIO()
        img.save(buf, format="PNG", pnginfo=meta)
        buf.seek(0)

        raw_pred = {
            "predicted_class_id": 0,
            "predicted_class_label": "Real",
            "probabilities": [0.55, 0.25, 0.20],
            "raw_logits": [0.8, -0.2, -0.5],
        }

        temp_path = "static_files/temp/test_ai_prompt.png"
        os.makedirs(os.path.dirname(temp_path), exist_ok=True)
        with open(temp_path, "wb") as f:
            f.write(buf.getvalue())

        try:
            res = ImageCrossVerifier.cross_verify(temp_path, client_data={}, raw_prediction=raw_pred)
            self.assertEqual(res["verified_class_label"], "AI-generated")
            self.assertEqual(res["verified_class_id"], 1)
            self.assertGreaterEqual(res["verified_confidence"], 0.95)
            self.assertIn("AI Generator Signature", res["cross_verification"]["decision_basis"])
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_live_flask_upload_with_client_cross_verification(self):
        """Verify POST /upload integrates client-side cross-verification headers and returns enriched audit."""
        img = Image.new("RGB", (128, 128), color=(200, 100, 50))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)
        img_bytes = buf.getvalue()
        sha256 = compute_file_sha256(img_bytes)

        payload = {
            "file": (io.BytesIO(img_bytes), "sample_real.jpg"),
            "client_verified": "true",
            "client_sha256": sha256,
            "client_width": "128",
            "client_height": "128",
            "client_format": "JPEG",
            "client_camera_make": "Sony",
            "client_camera_model": "Alpha A7 IV",
        }

        resp = self.client.post("/upload", data=payload, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()

        self.assertEqual(data.get("status"), "success")
        self.assertEqual(data.get("predicted_class_label"), "Real")
        self.assertIn("cross_verification", data)
        cross = data["cross_verification"]
        self.assertTrue(cross["server_validation"]["hash_match"])
        self.assertTrue(cross["server_validation"]["dimension_match"])
        self.assertTrue(cross["forensic_audit"]["has_camera_hardware"])
        self.assertEqual(cross["forensic_audit"]["camera_make"], "Sony")


if __name__ == "__main__":
    unittest.main()
