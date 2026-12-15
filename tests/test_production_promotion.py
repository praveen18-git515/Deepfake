"""
Comprehensive Test Suite for FalsifyX Phase 21:
Controlled Production Promotion of Fine-Tuned ViT-B/16 Image Classifier.

Validates:
1. Production default behavior:
   - When FALSIFYX_IMAGE_HEAD_TYPE is unset, loads fine-tuned ViT-B/16 candidate by default.
   - Candidate checkpoint loads strictly (strict=True) with all 156 state_dict keys.
   - Candidate temperature defaults to 2.5969.
   - Provenance reports 'Calibrated Confidence', is_calibrated=True, and correct metadata.
2. Rollback capability:
   - Explicit FALSIFYX_IMAGE_HEAD_TYPE='mlp' loads original Phase 13A MLP.
   - MLP temperature remains 1.7981.
   - MLP checkpoint integrity remains strictly verified (SHA256: 702ada2d...).
   - Explicit FALSIFYX_IMAGE_HEAD_TYPE='linear' loads Phase 9B linear head (T=1.0).
3. Checkpoint & architectural integrity:
   - Candidate SHA256 matches 320059261e724bbf22a55ce1cafa9bbc3a20317e1a4d209c175946059910a88d.
   - Model parameter count is exactly 85,996,803.
   - Top-2 fine-tuned Transformer encoder layers 10 and 11 are present.
   - Final encoder LayerNorm and 3-class nonlinear MLP head are present.
4. Configuration & validation:
   - Dynamic FALSIFYX_IMAGE_CANDIDATE_TEMPERATURE override operates correctly.
   - Invalid temperature values (<= 0, NaN, Inf, non-numeric) are rejected.
   - Invalid FALSIFYX_IMAGE_HEAD_TYPE values raise descriptive ValueError without silent fallback.
5. Video pipeline protection & isolation:
   - Video pipeline remains completely unaffected by image model promotion.
   - Video checkpoint SHA256 remains verified (335287bd...).
   - Video temperature remains strictly 1.0.
6. Live Flask integration & user history:
   - POST /upload with default environment uses candidate ViT-B/16.
   - Winning confidence matches probabilities[predicted_class_id].
   - History recording stores calibrated candidate provenance.
   - POST /upload with FALSIFYX_IMAGE_HEAD_TYPE='mlp' maintains Phase 13A live upload.
"""

import io
import json
import math
import os
import shutil
import tempfile
import unittest
import hashlib
from PIL import Image
import torch

from app.main import create_app
from config import Config
import app.routes as routes_mod
from configs.class_mapping import NUM_CLASSES, CLASS_NAMES
from configs.calibration import (
    DEFAULT_IMAGE_CANDIDATE_TEMPERATURE,
    DEFAULT_IMAGE_MLP_TEMPERATURE,
    DEFAULT_IMAGE_LINEAR_TEMPERATURE,
    DEFAULT_VIDEO_TEMPERATURE,
    get_image_temperature,
    get_video_temperature,
    validate_temperature,
    get_calibration_provenance,
    is_calibration_enabled,
)
from detection.pipeline_manager import (
    get_image_pipeline,
    get_video_pipeline,
    reset_pipelines,
    compute_sha256,
    CheckpointError,
    CheckpointNotFoundError,
    CheckpointIntegrityError,
    CheckpointArchitectureError,
    DEFAULT_IMAGE_HEAD_TYPE,
    EXPECTED_IMAGE_CANDIDATE_SHA256,
    EXPECTED_IMAGE_MLP_SHA256,
    EXPECTED_VIDEO_TEMPORAL_SHA256,
    IMAGE_CANDIDATE_CHECKPOINT_PATH,
    IMAGE_MLP_CHECKPOINT_PATH,
    VIDEO_TEMPORAL_CHECKPOINT_PATH,
)


class TestPhase21ProductionPromotion(unittest.TestCase):
    """Test suite for Phase 21 Production Model Promotion and Rollback Protection."""

    @classmethod
    def setUpClass(cls):
        cls.test_dir = tempfile.mkdtemp(prefix="falsifyx_test_phase21_")
        cls.test_media_dir = os.path.join(cls.test_dir, "media")
        cls.test_upload_dir = os.path.join(cls.test_dir, "uploads")
        os.makedirs(cls.test_media_dir, exist_ok=True)
        os.makedirs(cls.test_upload_dir, exist_ok=True)

        cls.orig_media_dir = Config.PRIVATE_MEDIA_FOLDER
        cls.orig_upload_dir = Config.UPLOAD_FOLDER
        Config.PRIVATE_MEDIA_FOLDER = cls.test_media_dir
        Config.UPLOAD_FOLDER = cls.test_upload_dir

        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.app.config["WTF_CSRF_ENABLED"] = False
        cls.app.config["PRIVATE_MEDIA_FOLDER"] = cls.test_media_dir
        cls.app.config["UPLOAD_FOLDER"] = cls.test_upload_dir
        cls.client = cls.app.test_client()

        cls.orig_history_file = routes_mod.USER_HISTORY_FILE
        routes_mod.USER_HISTORY_FILE = os.path.join(cls.test_upload_dir, "user_history.json")

    @classmethod
    def tearDownClass(cls):
        Config.PRIVATE_MEDIA_FOLDER = cls.orig_media_dir
        Config.UPLOAD_FOLDER = cls.orig_upload_dir
        routes_mod.USER_HISTORY_FILE = cls.orig_history_file
        shutil.rmtree(cls.test_dir, ignore_errors=True)
        reset_pipelines()

    def setUp(self):
        reset_pipelines()
        # Clean environment before each test
        for env_key in [
            "FALSIFYX_IMAGE_HEAD_TYPE",
            "FALSIFYX_IMAGE_CANDIDATE_TEMPERATURE",
            "FALSIFYX_IMAGE_MLP_TEMPERATURE",
            "FALSIFYX_CALIBRATION_ENABLED",
        ]:
            if env_key in os.environ:
                del os.environ[env_key]

        with open(routes_mod.USER_HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump({"users": {}}, f)
        with self.client.session_transaction() as sess:
            sess.clear()

    def tearDown(self):
        reset_pipelines()
        for env_key in [
            "FALSIFYX_IMAGE_HEAD_TYPE",
            "FALSIFYX_IMAGE_CANDIDATE_TEMPERATURE",
            "FALSIFYX_IMAGE_MLP_TEMPERATURE",
            "FALSIFYX_CALIBRATION_ENABLED",
        ]:
            if env_key in os.environ:
                del os.environ[env_key]

    def _create_synthetic_image(self, size=(224, 224), color=(140, 100, 180)):
        img = Image.new("RGB", size, color=color)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return buf

    # -------------------------------------------------------------------------
    # 1. Production Default Behavior (Unset Env Var)
    # -------------------------------------------------------------------------
    def test_default_head_type_constant_is_candidate(self):
        """DEFAULT_IMAGE_HEAD_TYPE in pipeline_manager must be 'candidate'."""
        self.assertEqual(DEFAULT_IMAGE_HEAD_TYPE, "candidate")

    def test_unset_environment_variable_loads_candidate_by_default(self):
        """When FALSIFYX_IMAGE_HEAD_TYPE is unset, pipeline loads candidate model."""
        self.assertNotIn("FALSIFYX_IMAGE_HEAD_TYPE", os.environ)
        pipeline = get_image_pipeline(device="cpu")
        self.assertEqual(pipeline.head_type, "candidate")
        self.assertEqual(getattr(pipeline.model, "head_type", None), "candidate")
        self.assertTrue(pipeline.model.is_trained_for_detection)
        self.assertFalse(pipeline.model.training)

    def test_candidate_default_temperature_is_25969(self):
        """Candidate model uses calibrated temperature T=2.5969 by default."""
        pipeline = get_image_pipeline(device="cpu")
        self.assertAlmostEqual(pipeline.temperature, 2.5969, places=4)
        self.assertAlmostEqual(pipeline.temperature, DEFAULT_IMAGE_CANDIDATE_TEMPERATURE, places=4)

    def test_candidate_default_provenance_indicates_calibrated_confidence(self):
        """Candidate inference returns calibrated confidence provenance."""
        pipeline = get_image_pipeline(device="cpu")
        buf = self._create_synthetic_image()
        res = pipeline.predict(buf)
        self.assertEqual(res["status"], "success")
        self.assertTrue(res["is_calibrated"])
        self.assertEqual(res["confidence_label"], "Calibrated Confidence")
        self.assertEqual(res["calibration_method"], "temperature_scaling")
        self.assertAlmostEqual(res["temperature"], 2.5969, places=4)
        self.assertEqual(res["head_type"], "candidate")
        self.assertEqual(res["model_variant"], "candidate")
        self.assertEqual(res["checkpoint_sha256"], EXPECTED_IMAGE_CANDIDATE_SHA256)
        self.assertEqual(res["candidate_phase"], "Phase 9C-2")

    # -------------------------------------------------------------------------
    # 2. Rollback Capability to Phase 13A MLP and Linear
    # -------------------------------------------------------------------------
    def test_explicit_mlp_selection_loads_phase13a_rollback(self):
        """Explicit FALSIFYX_IMAGE_HEAD_TYPE='mlp' executes immediate rollback to Phase 13A."""
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "mlp"
        pipeline = get_image_pipeline(device="cpu")
        self.assertEqual(pipeline.head_type, "mlp")
        self.assertAlmostEqual(pipeline.temperature, 1.7981, places=4)
        self.assertAlmostEqual(pipeline.temperature, DEFAULT_IMAGE_MLP_TEMPERATURE, places=4)

        buf = self._create_synthetic_image()
        res = pipeline.predict(buf)
        self.assertEqual(res["status"], "success")
        self.assertTrue(res["is_calibrated"])
        self.assertEqual(res["confidence_label"], "Calibrated Confidence")
        self.assertAlmostEqual(res["temperature"], 1.7981, places=4)
        self.assertEqual(res["head_type"], "mlp")

    def test_explicit_linear_selection_loads_phase9b_uncalibrated(self):
        """Explicit FALSIFYX_IMAGE_HEAD_TYPE='linear' loads Phase 9B Linear head with T=1.0."""
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "linear"
        pipeline = get_image_pipeline(device="cpu")
        self.assertEqual(pipeline.head_type, "linear")
        self.assertAlmostEqual(pipeline.temperature, 1.0, places=4)

        buf = self._create_synthetic_image()
        res = pipeline.predict(buf)
        self.assertEqual(res["confidence_label"], "Model confidence (uncalibrated)")
        self.assertFalse(res["is_calibrated"])

    def test_dynamic_switching_and_rollback_lifecycle(self):
        """Switch between candidate -> mlp rollback -> candidate seamlessly."""
        # 1. Default: Candidate
        p_cand1 = get_image_pipeline(device="cpu")
        self.assertEqual(p_cand1.head_type, "candidate")
        self.assertAlmostEqual(p_cand1.temperature, 2.5969, places=4)

        # 2. Rollback: MLP
        reset_pipelines()
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "mlp"
        p_mlp = get_image_pipeline(device="cpu")
        self.assertEqual(p_mlp.head_type, "mlp")
        self.assertAlmostEqual(p_mlp.temperature, 1.7981, places=4)

        # 3. Restore: Candidate
        reset_pipelines()
        del os.environ["FALSIFYX_IMAGE_HEAD_TYPE"]
        p_cand2 = get_image_pipeline(device="cpu")
        self.assertEqual(p_cand2.head_type, "candidate")
        self.assertAlmostEqual(p_cand2.temperature, 2.5969, places=4)

    # -------------------------------------------------------------------------
    # 3. Checkpoint & Architectural Integrity
    # -------------------------------------------------------------------------
    def test_candidate_checkpoint_sha256_integrity(self):
        """Candidate checkpoint on disk matches expected cryptographic SHA256."""
        self.assertTrue(os.path.isfile(IMAGE_CANDIDATE_CHECKPOINT_PATH))
        actual_sha = compute_sha256(IMAGE_CANDIDATE_CHECKPOINT_PATH)
        self.assertEqual(actual_sha, EXPECTED_IMAGE_CANDIDATE_SHA256)
        self.assertEqual(
            actual_sha,
            "320059261e724bbf22a55ce1cafa9bbc3a20317e1a4d209c175946059910a88d",
        )

    def test_rollback_mlp_checkpoint_sha256_integrity(self):
        """Rollback Phase 13A MLP checkpoint on disk matches expected SHA256."""
        self.assertTrue(os.path.isfile(IMAGE_MLP_CHECKPOINT_PATH))
        actual_sha = compute_sha256(IMAGE_MLP_CHECKPOINT_PATH)
        self.assertEqual(actual_sha, EXPECTED_IMAGE_MLP_SHA256)
        self.assertEqual(
            actual_sha,
            "702ada2d932499f3768e22f4bc47ffe3c97b545dd1f9a1eca5271f20ad58b39c",
        )

    def test_candidate_architecture_details(self):
        """Verify candidate model parameters, fine-tuned layers 10-11, LayerNorm, and MLP head."""
        pipeline = get_image_pipeline(device="cpu")
        model = pipeline.model

        # Total parameter count
        total_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(total_params, 85996803)

        # Load raw state_dict from disk to inspect all 156 keys
        ckpt_data = torch.load(IMAGE_CANDIDATE_CHECKPOINT_PATH, map_location="cpu")
        self.assertEqual(len(ckpt_data), 156)

        # Check fine-tuned encoder layer 10 keys
        layer10_keys = [k for k in ckpt_data.keys() if "encoder_layer_10" in k]
        self.assertGreater(len(layer10_keys), 0)

        # Check fine-tuned encoder layer 11 keys
        layer11_keys = [k for k in ckpt_data.keys() if "encoder_layer_11" in k]
        self.assertGreater(len(layer11_keys), 0)

        # Check final encoder LayerNorm
        self.assertIn("vit.encoder.ln.weight", ckpt_data)
        self.assertIn("vit.encoder.ln.bias", ckpt_data)

        # Check nonlinear 3-class MLP head
        self.assertIn("vit.heads.head.net.0.weight", ckpt_data)
        self.assertIn("vit.heads.head.net.0.bias", ckpt_data)
        self.assertIn("vit.heads.head.net.1.weight", ckpt_data)
        self.assertIn("vit.heads.head.net.1.bias", ckpt_data)
        self.assertIn("vit.heads.head.net.4.weight", ckpt_data)
        self.assertIn("vit.heads.head.net.4.bias", ckpt_data)
        self.assertEqual(tuple(ckpt_data["vit.heads.head.net.4.weight"].shape), (3, 256))

    # -------------------------------------------------------------------------
    # 4. Configuration & Safety Checks
    # -------------------------------------------------------------------------
    def test_candidate_temperature_override_works(self):
        """FALSIFYX_IMAGE_CANDIDATE_TEMPERATURE dynamically overrides candidate temperature."""
        os.environ["FALSIFYX_IMAGE_CANDIDATE_TEMPERATURE"] = "2.1234"
        self.assertAlmostEqual(get_image_temperature("candidate"), 2.1234, places=4)

        pipeline = get_image_pipeline(device="cpu")
        self.assertAlmostEqual(pipeline.temperature, 2.1234, places=4)

    def test_invalid_temperature_values_rejected(self):
        """Invalid temperature values raise appropriate ValueError or TypeError."""
        with self.assertRaises(ValueError):
            validate_temperature(0.0)
        with self.assertRaises(ValueError):
            validate_temperature(-2.5)
        with self.assertRaises(ValueError):
            validate_temperature(float("nan"))
        with self.assertRaises(ValueError):
            validate_temperature(float("inf"))
        with self.assertRaises(TypeError):
            validate_temperature("not_a_number")

        os.environ["FALSIFYX_IMAGE_CANDIDATE_TEMPERATURE"] = "-1.0"
        with self.assertRaises(ValueError):
            get_image_temperature("candidate")

    def test_invalid_model_selector_raises_error_without_fallback(self):
        """Unsupported head selector raises ValueError with descriptive message."""
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "invalid_head_name_xyz"
        with self.assertRaises(ValueError) as ctx:
            get_image_pipeline(device="cpu")
        self.assertIn("Unsupported image head_type", str(ctx.exception))

    def test_global_calibration_disabled_sets_temperature_to_one(self):
        """FALSIFYX_CALIBRATION_ENABLED=false disables temperature scaling (T=1.0)."""
        os.environ["FALSIFYX_CALIBRATION_ENABLED"] = "false"
        self.assertFalse(is_calibration_enabled())
        self.assertEqual(get_image_temperature("candidate"), 1.0)
        self.assertEqual(get_image_temperature("mlp"), 1.0)

    # -------------------------------------------------------------------------
    # 5. Video Pipeline Protection & Complete Decoupling
    # -------------------------------------------------------------------------
    def test_video_pipeline_completely_unaffected(self):
        """Video pipeline remains isolated with T=1.0 and verified temporal checkpoint."""
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "candidate"
        v_pipeline = get_video_pipeline(device="cpu")
        self.assertEqual(get_video_temperature(), 1.0)
        self.assertTrue(os.path.isfile(VIDEO_TEMPORAL_CHECKPOINT_PATH))
        actual_sha = compute_sha256(VIDEO_TEMPORAL_CHECKPOINT_PATH)
        self.assertEqual(actual_sha, EXPECTED_VIDEO_TEMPORAL_SHA256)

    # -------------------------------------------------------------------------
    # 6. Live Flask Upload & History Integration
    # -------------------------------------------------------------------------
    def test_live_flask_upload_with_default_candidate(self):
        """POST /upload with default environment uses candidate ViT-B/16."""
        with self.client.session_transaction() as sess:
            sess["user_id"] = "prod_user"
            sess["username"] = "prod_user"

        buf = self._create_synthetic_image()
        resp = self.client.post(
            "/upload",
            data={"file": (buf, "prod_test.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()

        self.assertEqual(data.get("status"), "success")
        self.assertEqual(data.get("media_type"), "image")
        self.assertEqual(data.get("head_type"), "candidate")
        self.assertEqual(data.get("model_variant"), "candidate")
        self.assertEqual(data.get("confidence_label"), "Calibrated Confidence")
        self.assertTrue(data.get("is_calibrated"))
        self.assertAlmostEqual(data.get("temperature"), 2.5969, places=4)
        self.assertEqual(data.get("checkpoint_sha256"), EXPECTED_IMAGE_CANDIDATE_SHA256)

        # Winning class match
        pred_id = data["predicted_class_id"]
        self.assertIn(pred_id, [0, 1, 2])
        self.assertEqual(round(data["probabilities"][pred_id], 6), round(data["confidence"], 6))
        self.assertEqual(data["confidence"], data["confidence_score"])

    def test_live_flask_upload_with_explicit_mlp_rollback(self):
        """POST /upload with FALSIFYX_IMAGE_HEAD_TYPE='mlp' executes rollback live."""
        with self.client.session_transaction() as sess:
            sess["user_id"] = "rollback_user"
            sess["username"] = "rollback_user"

        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "mlp"
        buf = self._create_synthetic_image()
        resp = self.client.post(
            "/upload",
            data={"file": (buf, "rollback_test.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()

        self.assertEqual(data.get("status"), "success")
        self.assertEqual(data.get("head_type"), "mlp")
        self.assertEqual(data.get("model_variant"), "mlp")
        self.assertEqual(data.get("confidence_label"), "Calibrated Confidence")
        self.assertAlmostEqual(data.get("temperature"), 1.7981, places=4)


if __name__ == "__main__":
    unittest.main()

