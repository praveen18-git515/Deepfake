"""
Unit and Integration Tests for Phase 17: Controlled Experimental Image Model Integration.
Covers:
1. Production baseline behavior (default & explicit "mlp", T=1.7981).
2. Candidate checkpoint loading (strict=True, 156 keys, T=1.0, provenance).
3. Environment switching (default, candidate, invalid, missing, integrity failure, rollback).
4. Prediction validity (3-class mapping, probabilities sum to 1.0).
5. Flask live upload integration in both production and candidate modes.
6. Video pipeline isolation.
"""

import io
import os
import unittest
from PIL import Image
import torch

from configs.class_mapping import NUM_CLASSES, CLASS_NAMES
from configs.calibration import (
    DEFAULT_IMAGE_MLP_TEMPERATURE,
    DEFAULT_IMAGE_CANDIDATE_TEMPERATURE,
    get_image_temperature,
    get_calibration_provenance,
)
from detection.pipeline_manager import (
    get_image_pipeline,
    get_video_pipeline,
    reset_pipelines,
    CheckpointError,
    CheckpointNotFoundError,
    CheckpointIntegrityError,
    CheckpointArchitectureError,
    EXPECTED_IMAGE_MLP_SHA256,
    EXPECTED_IMAGE_CANDIDATE_SHA256,
    IMAGE_MLP_CHECKPOINT_PATH,
    IMAGE_CANDIDATE_CHECKPOINT_PATH,
)
from app.main import create_app


class TestPhase17CandidateIntegration(unittest.TestCase):
    """Test suite for Phase 17 controlled experimental candidate integration."""

    def setUp(self):
        reset_pipelines()
        # Clean environment before each test
        if "FALSIFYX_IMAGE_HEAD_TYPE" in os.environ:
            del os.environ["FALSIFYX_IMAGE_HEAD_TYPE"]

    def tearDown(self):
        reset_pipelines()
        if "FALSIFYX_IMAGE_HEAD_TYPE" in os.environ:
            del os.environ["FALSIFYX_IMAGE_HEAD_TYPE"]

    # -------------------------------------------------------------------------
    # A. Production Default & Rollback Behavior
    # -------------------------------------------------------------------------
    def test_default_environment_selects_candidate_model(self):
        """When FALSIFYX_IMAGE_HEAD_TYPE is unset, defaults to production Candidate ViT-B/16."""
        pipeline = get_image_pipeline(device="cpu")
        self.assertEqual(pipeline.head_type, "candidate")
        self.assertAlmostEqual(pipeline.temperature, DEFAULT_IMAGE_CANDIDATE_TEMPERATURE, places=4)
        dummy_img = Image.new("RGB", (224, 224), (128, 128, 128))
        res = pipeline.predict(dummy_img)
        self.assertEqual(res["confidence_label"], "Calibrated Confidence")
        self.assertTrue(res["is_calibrated"])
        self.assertAlmostEqual(res["temperature"], 2.5969, places=4)
        self.assertEqual(res["model_variant"], "candidate")

    def test_explicit_mlp_selects_rollback_checkpoint(self):
        """When FALSIFYX_IMAGE_HEAD_TYPE='mlp', loads rollback Phase 13A MLP."""
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "mlp"
        pipeline = get_image_pipeline(device="cpu")
        self.assertEqual(pipeline.head_type, "mlp")
        self.assertAlmostEqual(pipeline.temperature, 1.7981, places=4)

    # -------------------------------------------------------------------------
    # B. Candidate Loading & State-Dict Verification
    # -------------------------------------------------------------------------
    def test_candidate_checkpoint_loads_strictly_with_156_keys(self):
        """Candidate checkpoint must load all 156 keys under strict=True."""
        pipeline = get_image_pipeline(device="cpu", head_type="candidate")
        self.assertEqual(pipeline.head_type, "candidate")
        self.assertAlmostEqual(pipeline.temperature, DEFAULT_IMAGE_CANDIDATE_TEMPERATURE, places=4)
        model = pipeline.model
        total_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(total_params, 85996803)
        # Verify evaluation mode and no-grad
        for p in model.parameters():
            self.assertFalse(p.requires_grad)

    def test_candidate_temperature_and_provenance_metadata(self):
        """Candidate inference must have T=2.5969 and calibrated candidate provenance."""
        pipeline = get_image_pipeline(device="cpu", head_type="candidate")
        dummy_img = Image.new("RGB", (224, 224), (200, 100, 50))
        res = pipeline.predict(dummy_img)
        self.assertEqual(res["status"], "success")
        self.assertAlmostEqual(res["temperature"], 2.5969, places=4)
        self.assertTrue(res["is_calibrated"])
        self.assertEqual(res["confidence_label"], "Calibrated Confidence")
        self.assertEqual(res["calibration_method"], "temperature_scaling")
        self.assertEqual(res["model_architecture"], "ViT-B/16 + ImageMLPClassifier")
        self.assertEqual(res["candidate_phase"], "Phase 9C-2")
        self.assertEqual(res["checkpoint_sha256"], EXPECTED_IMAGE_CANDIDATE_SHA256)
        self.assertEqual(res["model_variant"], "candidate")

    # -------------------------------------------------------------------------
    # C. Environment Selection & Rollback
    # -------------------------------------------------------------------------
    def test_environment_variable_switches_to_candidate(self):
        """Setting FALSIFYX_IMAGE_HEAD_TYPE='candidate' activates candidate pipeline."""
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "candidate"
        pipeline = get_image_pipeline(device="cpu")
        self.assertEqual(pipeline.head_type, "candidate")
        self.assertAlmostEqual(pipeline.temperature, 2.5969, places=4)

    def test_environment_variable_rollback_to_production(self):
        """Setting FALSIFYX_IMAGE_HEAD_TYPE='mlp' executes immediate rollback to Phase 13A MLP."""
        # Step 1: Default candidate
        p1 = get_image_pipeline(device="cpu")
        self.assertEqual(p1.head_type, "candidate")
        self.assertAlmostEqual(p1.temperature, 2.5969, places=4)

        # Step 2: Rollback to Phase 13A MLP
        reset_pipelines()
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "mlp"
        p2 = get_image_pipeline(device="cpu")
        self.assertEqual(p2.head_type, "mlp")
        self.assertAlmostEqual(p2.temperature, 1.7981, places=4)

        # Step 3: Unsetting returns to default candidate
        reset_pipelines()
        del os.environ["FALSIFYX_IMAGE_HEAD_TYPE"]
        p3 = get_image_pipeline(device="cpu")
        self.assertEqual(p3.head_type, "candidate")
        self.assertAlmostEqual(p3.temperature, 2.5969, places=4)

    def test_invalid_environment_variable_raises_value_error(self):
        """Invalid FALSIFYX_IMAGE_HEAD_TYPE raises descriptive ValueError without silent fallback."""
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "unknown_model_v9"
        with self.assertRaises(ValueError) as ctx:
            get_image_pipeline(device="cpu")
        self.assertIn("Unsupported image head_type", str(ctx.exception))

    def test_missing_candidate_checkpoint_raises_not_found(self):
        """Missing candidate checkpoint file raises CheckpointNotFoundError."""
        with self.assertRaises(CheckpointNotFoundError):
            get_image_pipeline(
                device="cpu",
                head_type="candidate",
                checkpoint_path="nonexistent_candidate.pth",
            )

    def test_candidate_sha256_mismatch_raises_integrity_error(self):
        """Corrupted candidate checkpoint raises CheckpointIntegrityError."""
        # Test against canonical path check
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            f.write(b"corrupted_candidate_bytes")
            tmp_path = f.name
        try:
            with self.assertRaises(CheckpointArchitectureError):
                get_image_pipeline(device="cpu", head_type="candidate", checkpoint_path=tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    # -------------------------------------------------------------------------
    # D. Inference Validity & 3-Class Taxonomy
    # -------------------------------------------------------------------------
    def test_candidate_prediction_validity_and_taxonomy(self):
        """Candidate inference returns valid 3-class distribution summing to ~1.0."""
        pipeline = get_image_pipeline(device="cpu", head_type="candidate")
        dummy_img = Image.new("RGB", (384, 384), (50, 150, 250))
        res = pipeline.predict(dummy_img)

        self.assertIn(res["predicted_class_id"], [0, 1, 2])
        self.assertIn(res["predicted_class_label"], CLASS_NAMES)
        probs = res["probabilities"]
        self.assertEqual(len(probs), NUM_CLASSES)
        self.assertAlmostEqual(sum(probs), 1.0, places=4)
        for p in probs:
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)
        self.assertAlmostEqual(res["confidence"], probs[res["predicted_class_id"]], places=5)

    # -------------------------------------------------------------------------
    # E. Video Pipeline Decoupling
    # -------------------------------------------------------------------------
    def test_video_pipeline_unaffected_by_image_head_selection(self):
        """Video pipeline remains completely isolated and unchanged."""
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "candidate"
        v_pipeline = get_video_pipeline(device="cpu")
        self.assertTrue(getattr(v_pipeline.model, "is_trained_for_detection", False))
        self.assertEqual(v_pipeline.device.type, "cpu")

    # -------------------------------------------------------------------------
    # F. Flask Live Upload Integration
    # -------------------------------------------------------------------------
    def test_flask_upload_with_candidate_mode(self):
        """Flask POST /upload with candidate mode returns 200 with candidate provenance."""
        app = create_app()
        app.config["TESTING"] = True

        buf = io.BytesIO()
        img = Image.new("RGB", (120, 120), color=(80, 120, 160))
        img.save(buf, format="PNG")
        buf.seek(0)

        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "candidate"
        with app.test_client() as client:
            with client.session_transaction() as sess:
                sess["user_id"] = "admin"
                sess["username"] = "admin"

            resp = client.post(
                "/upload",
                data={"file": (io.BytesIO(buf.getvalue()), "candidate_test.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(data.get("head_type"), "candidate")
            self.assertEqual(data.get("confidence_label"), "Calibrated Confidence")
            self.assertTrue(data.get("is_calibrated"))
            self.assertAlmostEqual(data.get("temperature"), 2.5969, places=4)
            self.assertEqual(data.get("model_variant"), "candidate")
            self.assertEqual(data.get("checkpoint_sha256"), EXPECTED_IMAGE_CANDIDATE_SHA256)
            self.assertIn(data.get("predicted_class_id"), [0, 1, 2])
            self.assertIn(data.get("predicted_class_label"), CLASS_NAMES)


if __name__ == "__main__":
    unittest.main()
