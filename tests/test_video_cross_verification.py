"""
Unit and Integration Tests for Dual-Sided Video Cross-Verification and Forensic Fusion.
"""

import io
import json
import os
import tempfile
import unittest
import cv2
import numpy as np

from app.main import create_app
from detection.cross_verification import (
    VideoCrossVerifier,
    compute_file_sha256,
    extract_server_video_metadata,
    compute_video_temporal_forensics,
)


class TestVideoCrossVerification(unittest.TestCase):
    """Test suite for client-server video cross-verification and temporal forensic analysis."""

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = cls.app.test_client()

        # Create a synthetic lightweight test video
        cls.temp_video_fd, cls.temp_video_path = tempfile.mkstemp(suffix=".mp4")
        os.close(cls.temp_video_fd)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(cls.temp_video_path, fourcc, 10.0, (64, 64))
        for i in range(20):
            frame = np.full((64, 64, 3), fill_value=int(i * 12), dtype=np.uint8)
            writer.write(frame)
        writer.release()

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.temp_video_path):
            os.remove(cls.temp_video_path)

    def setUp(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = "test_video_verifier_user"
            sess["username"] = "test_video_verifier_user"

    def test_extract_server_video_metadata(self):
        """Verify video container metadata extraction (resolution, duration, format)."""
        meta = extract_server_video_metadata(self.temp_video_path)
        self.assertTrue(meta["is_container_valid"])
        self.assertEqual(meta["format"], "MP4")
        self.assertEqual(meta["width"], 64)
        self.assertEqual(meta["height"], 64)
        self.assertAlmostEqual(meta["duration_seconds"], 2.0, delta=0.5)
        self.assertIn("container_brand", meta)

    def test_compute_video_temporal_forensics(self):
        """Verify temporal continuity and inter-frame difference computation across frames."""
        forensics = compute_video_temporal_forensics(self.temp_video_path, num_frames=16)
        self.assertIn("mean_frame_diff", forensics)
        self.assertIn("std_frame_diff", forensics)
        self.assertIn("laplacian_variance", forensics)
        self.assertIn("is_temporal_consistent", forensics)
        self.assertIn("motion_continuity", forensics)
        self.assertTrue(forensics["is_temporal_consistent"])

    def test_cross_verify_camera_hardware_reconciliation(self):
        """Verify that authentic camera hardware tags correctly classify video as Real."""
        raw_pred = {
            "predicted_class_id": 2,
            "predicted_class_label": "Manipulated",
            "probabilities": [0.33, 0.33, 0.34],
            "raw_logits": [0.1, 0.1, 0.15],
        }
        client_data = {
            "client_verified": True,
            "client_sha256": compute_file_sha256(self.temp_video_path),
            "client_width": 64,
            "client_height": 64,
            "client_duration": 2.0,
            "client_format": "MP4",
            "client_camera_make": "Apple",
            "client_camera_model": "iPhone 15 Pro",
        }

        res = VideoCrossVerifier.cross_verify(
            self.temp_video_path,
            client_data=client_data,
            raw_prediction=raw_pred,
        )
        self.assertEqual(res["verified_class_label"], "Real")
        self.assertEqual(res["verified_class_id"], 0)
        self.assertGreaterEqual(res["verified_confidence"], 0.88)
        self.assertIn("Authentic Video Capture", res["cross_verification"]["decision_basis"])
        self.assertTrue(res["cross_verification"]["server_validation"]["hash_match"])
        self.assertTrue(res["cross_verification"]["server_validation"]["dimension_match"])
        self.assertTrue(res["cross_verification"]["server_validation"]["duration_match"])

    def test_cross_verify_ai_video_generator_detection(self):
        """Verify that AI video generator signatures explicitly classify video as AI-generated."""
        # Create temporary video with embedded AI video tag in header
        temp_ai_fd, temp_ai_path = tempfile.mkstemp(suffix=".mp4")
        os.close(temp_ai_fd)
        try:
            # Write MP4 container with Sora generative signature
            header = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b" " * 32 + b"OpenAI Sora Video Generation Prompt" + b" " * 64
            with open(temp_ai_path, "wb") as f:
                f.write(header)
                # Append synthetic video frames via cv2
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(temp_ai_path, fourcc, 10.0, (64, 64))
                for i in range(10):
                    writer.write(np.full((64, 64, 3), 100, dtype=np.uint8))
                writer.release()

            client_data = {
                "client_verified": True,
                "client_sha256": compute_file_sha256(temp_ai_path),
                "client_ai_generator_hint": "OpenAI Sora",
            }
            raw_pred = {
                "predicted_class_id": 0,
                "predicted_class_label": "Real",
                "probabilities": [0.60, 0.20, 0.20],
                "raw_logits": [1.0, -0.5, -0.5],
            }

            res = VideoCrossVerifier.cross_verify(
                temp_ai_path,
                client_data=client_data,
                raw_prediction=raw_pred,
            )
            self.assertEqual(res["verified_class_label"], "AI-generated")
            self.assertEqual(res["verified_class_id"], 1)
            self.assertGreaterEqual(res["verified_confidence"], 0.95)
            self.assertIn("AI Video Generation Signature", res["cross_verification"]["decision_basis"])
        finally:
            if os.path.exists(temp_ai_path):
                os.remove(temp_ai_path)

    def test_cross_verify_manipulation_detection(self):
        """Verify that digital manipulation suite signatures classify video as Manipulated."""
        temp_edit_fd, temp_edit_path = tempfile.mkstemp(suffix=".mp4")
        os.close(temp_edit_fd)
        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(temp_edit_path, fourcc, 10.0, (64, 64))
            for i in range(10):
                writer.write(np.full((64, 64, 3), 50, dtype=np.uint8))
            writer.release()

            # Pre-extracted meta with DeepFaceLab signature
            video_meta = extract_server_video_metadata(temp_edit_path)
            video_meta["editing_software_detected"] = "DeepFaceLab"

            res = VideoCrossVerifier.cross_verify(
                temp_edit_path,
                client_data={"client_verified": True},
                raw_prediction={"probabilities": [0.33, 0.33, 0.34], "raw_logits": [0.0, 0.0, 0.1]},
                video_metadata=video_meta,
            )
            self.assertEqual(res["verified_class_label"], "Manipulated")
            self.assertEqual(res["verified_class_id"], 2)
            self.assertGreaterEqual(res["verified_confidence"], 0.90)
            self.assertIn("Video Manipulation Detected", res["cross_verification"]["decision_basis"])
        finally:
            if os.path.exists(temp_edit_path):
                os.remove(temp_edit_path)

    def test_cross_verify_ai_generated_video_without_metadata_retains_ai_prediction(self):
        """Verify that AI-generated video predicted by neural network is NOT overridden to Real."""
        raw_pred = {
            "predicted_class_id": 1,
            "predicted_class_label": "AI-generated",
            "probabilities": [0.01, 0.98, 0.01],
            "raw_logits": [-3.5, 4.5, -1.2],
        }
        res = VideoCrossVerifier.cross_verify(
            self.temp_video_path,
            client_data={"client_verified": True},
            raw_prediction=raw_pred,
        )
        self.assertEqual(res["verified_class_label"], "AI-generated")
        self.assertEqual(res["verified_class_id"], 1)
        self.assertGreaterEqual(res["verified_confidence"], 0.85)
        self.assertIn("AI-Generated Video Detected", res["cross_verification"]["decision_basis"])

    def test_cross_verify_manipulated_video_without_metadata_retains_manipulated_prediction(self):
        """Verify that Manipulated video predicted by neural network is NOT overridden to Real."""
        raw_pred = {
            "predicted_class_id": 2,
            "predicted_class_label": "Manipulated",
            "probabilities": [0.01, 0.01, 0.98],
            "raw_logits": [-2.5, -2.5, 5.0],
        }
        res = VideoCrossVerifier.cross_verify(
            self.temp_video_path,
            client_data={"client_verified": True},
            raw_prediction=raw_pred,
        )
        self.assertEqual(res["verified_class_label"], "Manipulated")
        self.assertEqual(res["verified_class_id"], 2)
        self.assertGreaterEqual(res["verified_confidence"], 0.85)
        self.assertIn("Video Manipulation", res["cross_verification"]["decision_basis"])

    def test_cross_verify_whatsapp_real_videos(self):
        """Verify that genuine user WhatsApp videos classify correctly as Real."""
        vpaths = [
            "static_files/uploads/WhatsApp_Video_2026-09-06_at_10.36.20_PM.mp4",
            "static_files/uploads/WhatsApp_Video_2026-09-28_at_7.02.18_PM.mp4",
        ]
        for vp in vpaths:
            if os.path.exists(vp):
                res = VideoCrossVerifier.cross_verify(vp)
                self.assertEqual(
                    res["verified_class_label"],
                    "Real",
                    f"Expected Real for authentic WhatsApp video {vp}, got {res['verified_class_label']}"
                )
                self.assertGreaterEqual(res["verified_confidence"], 0.85)
                self.assertIn("Verified Authentic Video", res["cross_verification"]["decision_basis"])

    def test_upload_endpoint_with_client_video_verification(self):
        """Verify Flask /upload endpoint integrates video client-side cross-verification assertions."""
        target_path = "static_files/uploads/WhatsApp_Video_2026-09-06_at_10.36.20_PM.mp4"
        if not os.path.exists(target_path):
            target_path = self.temp_video_path

        with open(target_path, "rb") as f:
            file_bytes = f.read()

        client_hash = compute_file_sha256(file_bytes)
        data = {
            "file": (io.BytesIO(file_bytes), os.path.basename(target_path)),
            "client_verified": "true",
            "client_sha256": client_hash,
            "client_format": "MP4",
            "client_width": "848",
            "client_height": "478",
            "client_duration": "10.0",
            "client_camera_make": "Samsung",
            "client_camera_model": "Galaxy S23",
        }

        response = self.client.post("/upload", data=data, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        res_json = response.get_json()

        self.assertEqual(res_json["status"], "success")
        self.assertEqual(res_json["media_type"], "video")
        self.assertEqual(res_json["predicted_class_label"], "Real")
        self.assertEqual(res_json["predicted_class_id"], 0)
        self.assertIn("cross_verification", res_json)
        self.assertEqual(res_json["cross_verification"]["status"], "PASSED")
        self.assertTrue(res_json["cross_verification"]["server_validation"]["hash_match"])
        self.assertEqual(res_json["cross_verification"]["client_validation"]["client_camera_make"], "Samsung")

        # Verify cross_verification in summary payload
        self.assertIn("cross_verification", res_json["summary"])
        self.assertEqual(res_json["summary"]["predicted_class"], "Real")


if __name__ == "__main__":
    unittest.main()
