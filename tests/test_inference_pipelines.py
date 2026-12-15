"""
Unit and integration tests for FalsifyX Image and Video Inference Pipelines.

Verifies:
- Pretrained weight parameter handling and zero-download enforcement.
- Official TorchVision preprocessing transforms.
- ImageInferencePipeline execution, error handling, and output contracts.
- VideoInferencePipeline frame streaming, sequence handling, and error handling.
- Evaluation mode guarantees, no-gradient enforcement, and probability normalization.
"""

import os
import tempfile
import unittest
import numpy as np
from PIL import Image
import torch
import torchvision.models as models

from configs.class_mapping import CLASS_MAPPING, CLASS_NAMES, NUM_CLASSES
from detection.image_inference import (
    ImageInferencePipeline,
    ImageInferenceError,
    InvalidImageInputError,
    ImageReadError,
)
from detection.video_inference import (
    VideoInferencePipeline,
    VideoInferenceError,
    InvalidVideoInputError,
    VideoReadError,
)
from training.image.image_model import ViTImageClassifier
from training.video.video_model import EfficientNetGRUVideoClassifier


class TestViTPretrainedWeightHandling(unittest.TestCase):
    """Test ViT-B/16 weight loading parameters and zero-download enforcement."""

    def test_default_construction_unweighted(self):
        """Verify default construction creates clean model with weights=None."""
        model = ViTImageClassifier(num_classes=NUM_CLASSES)
        self.assertFalse(model.is_pretrained)
        self.assertEqual(model.num_classes, 3)
        self.assertEqual(model.vit.heads.head.out_features, 3)

    def test_cached_weight_enum_loads_pretrained(self):
        """Verify requesting official weight enum successfully loads cached ImageNet checkpoint."""
        model = ViTImageClassifier(
            num_classes=NUM_CLASSES,
            weights=models.ViT_B_16_Weights.IMAGENET1K_V1,
        )
        self.assertTrue(model.is_pretrained)
        self.assertEqual(model.num_classes, 3)
        self.assertEqual(model.in_features, 768)
        self.assertEqual(model.vit.heads.head.out_features, 3)

    def test_uncached_weight_raises_filenotfound(self):
        """Verify requesting uncached checkpoint raises FileNotFoundError per zero-download rules."""
        # Temporarily test with a non-existent checkpoint filename
        original_filename = ViTImageClassifier.CHECKPOINT_FILENAME
        try:
            ViTImageClassifier.CHECKPOINT_FILENAME = "vit_b_16_uncached_dummy.pth"
            with self.assertRaises(FileNotFoundError) as ctx:
                ViTImageClassifier(
                    num_classes=NUM_CLASSES,
                    weights=models.ViT_B_16_Weights.IMAGENET1K_V1,
                )
            self.assertIn("Automatic downloading without explicit user authorization is blocked", str(ctx.exception))
        finally:
            ViTImageClassifier.CHECKPOINT_FILENAME = original_filename

    def test_invalid_weights_path_raises_filenotfound(self):
        """Verify non-existent weights_path raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError) as ctx:
            ViTImageClassifier(
                num_classes=NUM_CLASSES,
                weights_path="non_existent_vit_weights.pth",
            )
        self.assertIn("Specified pretrained ViT-B/16 weights file not found", str(ctx.exception))

    def test_default_transforms_contract(self):
        """Verify get_default_transforms returns valid preprocessing pipeline."""
        transforms = ViTImageClassifier.get_default_transforms()
        dummy_img = Image.new("RGB", (300, 400), color=(128, 64, 32))
        tensor = transforms(dummy_img)
        self.assertEqual(tensor.shape, (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)


class TestEfficientNetPretrainedWeightHandling(unittest.TestCase):
    """Test EfficientNet-B0 weight loading parameters and zero-download enforcement."""

    def test_default_construction_unweighted(self):
        """Verify default construction creates clean model with weights=None."""
        model = EfficientNetGRUVideoClassifier(num_classes=NUM_CLASSES)
        self.assertFalse(model.is_backbone_pretrained)
        self.assertFalse(model.is_temporal_pretrained)
        self.assertEqual(model.feature_dim, 1280)
        self.assertEqual(model.classifier[1].out_features, 3)

    def test_cached_weight_enum_loads_pretrained(self):
        """Verify requesting official weight enum successfully loads cached ImageNet checkpoint."""
        model = EfficientNetGRUVideoClassifier(
            num_classes=NUM_CLASSES,
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        )
        self.assertTrue(model.is_backbone_pretrained)
        self.assertFalse(model.is_temporal_pretrained)
        self.assertEqual(model.feature_dim, 1280)
        self.assertEqual(model.classifier[1].out_features, 3)

    def test_uncached_weight_raises_filenotfound(self):
        """Verify requesting uncached checkpoint raises FileNotFoundError."""
        original_filename = EfficientNetGRUVideoClassifier.CHECKPOINT_FILENAME
        try:
            EfficientNetGRUVideoClassifier.CHECKPOINT_FILENAME = "effnet_uncached_dummy.pth"
            with self.assertRaises(FileNotFoundError) as ctx:
                EfficientNetGRUVideoClassifier(
                    num_classes=NUM_CLASSES,
                    weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1,
                )
            self.assertIn("Automatic downloading without explicit user authorization is blocked", str(ctx.exception))
        finally:
            EfficientNetGRUVideoClassifier.CHECKPOINT_FILENAME = original_filename

    def test_invalid_weights_path_raises_filenotfound(self):
        """Verify non-existent weights_path raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError) as ctx:
            EfficientNetGRUVideoClassifier(
                num_classes=NUM_CLASSES,
                weights_path="non_existent_effnet_weights.pth",
            )
        self.assertIn("Specified pretrained EfficientNet-B0 weights file not found", str(ctx.exception))

    def test_default_transforms_contract(self):
        """Verify get_default_transforms returns valid preprocessing pipeline."""
        transforms = EfficientNetGRUVideoClassifier.get_default_transforms()
        dummy_img = Image.new("RGB", (300, 400), color=(64, 128, 255))
        tensor = transforms(dummy_img)
        self.assertEqual(tensor.shape, (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)


class TestImageInferencePipeline(unittest.TestCase):
    """Test ImageInferencePipeline functionality, contracts, and error handling."""

    def setUp(self):
        self.pipeline = ImageInferencePipeline()

    def test_pipeline_initialization(self):
        """Verify pipeline initializes with model in eval mode on CPU."""
        self.assertEqual(str(self.pipeline.device), "cpu")
        self.assertFalse(self.pipeline.model.training)

    def test_predict_on_pil_image(self):
        """Verify prediction on a valid PIL RGB image."""
        img = Image.new("RGB", (256, 256), color=(200, 100, 50))
        result = self.pipeline.predict(img)

        self.assertEqual(result["status"], "success")
        self.assertIn(result["predicted_class_id"], [0, 1, 2])
        self.assertIn(result["predicted_class_label"], CLASS_NAMES)
        self.assertEqual(len(result["raw_logits"]), 3)
        self.assertEqual(len(result["probabilities"]), 3)

        # Probabilities must sum approximately to 1.0
        self.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=4)

        # Logits must be finite
        for logit in result["raw_logits"]:
            self.assertTrue(np.isfinite(logit))

        # Untrained flag and experimental warning must be set
        self.assertFalse(result["is_model_trained"])
        self.assertIn("CRITICAL NOTICE", result["experimental_warning"])
        self.assertGreater(result["inference_duration_ms"], 0.0)

        # Ensure model remained in eval mode
        self.assertFalse(self.pipeline.model.training)

    def test_predict_on_temp_image_file(self):
        """Verify prediction on a saved image file."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
            img = Image.new("RGB", (100, 100), color=(10, 20, 30))
            img.save(tmp_path)

        try:
            result = self.pipeline.predict(tmp_path)
            self.assertEqual(result["status"], "success")
            self.assertIn(result["predicted_class_id"], [0, 1, 2])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_predict_on_bytes(self):
        """Verify prediction on raw image bytes."""
        import io
        img = Image.new("RGB", (64, 64), color=(50, 150, 250))
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG")
        raw_bytes = buffer.getvalue()

        result = self.pipeline.predict(raw_bytes)
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["probabilities"]), 3)

    def test_predict_on_webp_file(self):
        """Verify prediction on a saved WebP image file (RGB and RGBA)."""
        with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as tmp:
            tmp_path = tmp.name
            img = Image.new("RGB", (128, 128), color=(40, 80, 160))
            img.save(tmp_path, format="WEBP")

        try:
            result = self.pipeline.predict(tmp_path)
            self.assertEqual(result["status"], "success")
            self.assertIn(result["predicted_class_id"], [0, 1, 2])
            self.assertEqual(len(result["probabilities"]), 3)
            self.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=4)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_predict_on_webp_bytes(self):
        """Verify prediction on raw WebP image bytes."""
        import io
        img = Image.new("RGBA", (96, 96), color=(20, 60, 100, 200))
        buffer = io.BytesIO()
        img.save(buffer, format="WEBP")
        raw_bytes = buffer.getvalue()

        result = self.pipeline.predict(raw_bytes)
        self.assertEqual(result["status"], "success")
        self.assertIn(result["predicted_class_id"], [0, 1, 2])
        self.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=4)

    def test_invalid_input_none(self):
        """Verify None input raises InvalidImageInputError."""
        with self.assertRaises(InvalidImageInputError):
            self.pipeline.predict(None)

    def test_invalid_input_type(self):
        """Verify unsupported type raises InvalidImageInputError."""
        with self.assertRaises(InvalidImageInputError):
            self.pipeline.predict(12345)

    def test_nonexistent_file(self):
        """Verify non-existent file path raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            self.pipeline.predict("non_existent_image_12345.png")

    def test_zero_byte_file(self):
        """Verify zero-byte image file raises ImageReadError."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            with self.assertRaises(ImageReadError):
                self.pipeline.predict(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_corrupted_image_file(self):
        """Verify corrupted image file raises ImageReadError."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
            tmp.write(b"NOT_A_VALID_IMAGE_HEADER_12345")

        try:
            with self.assertRaises(ImageReadError):
                self.pipeline.predict(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_predict_with_pretrained_model(self):
        """Verify image inference using pretrained ViT-B/16 backbone."""
        pretrained_vit = ViTImageClassifier(
            num_classes=NUM_CLASSES,
            weights=models.ViT_B_16_Weights.IMAGENET1K_V1,
        )
        pipe = ImageInferencePipeline(model=pretrained_vit)
        img = Image.new("RGB", (224, 224), color=(180, 120, 60))
        result = pipe.predict(img)
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["raw_logits"]), 3)
        self.assertEqual(len(result["probabilities"]), 3)
        self.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=4)
        del pretrained_vit, pipe
        import gc; gc.collect()


class TestVideoInferencePipeline(unittest.TestCase):
    """Test VideoInferencePipeline functionality, contracts, and error handling."""

    def setUp(self):
        self.pipeline = VideoInferencePipeline(target_num_frames=4)

    def test_pipeline_initialization(self):
        """Verify video pipeline initializes in eval mode with correct frame target."""
        self.assertEqual(self.pipeline.target_num_frames, 4)
        self.assertEqual(str(self.pipeline.device), "cpu")
        self.assertFalse(self.pipeline.model.training)

    def test_invalid_target_frames(self):
        """Verify target_num_frames < 1 raises ValueError."""
        with self.assertRaises(ValueError):
            VideoInferencePipeline(target_num_frames=0)

    def test_invalid_input_none(self):
        """Verify None video input raises InvalidVideoInputError."""
        with self.assertRaises(InvalidVideoInputError):
            self.pipeline.predict(None)

    def test_invalid_input_type(self):
        """Verify non-path video input raises InvalidVideoInputError."""
        with self.assertRaises(InvalidVideoInputError):
            self.pipeline.predict(999)

    def test_nonexistent_video(self):
        """Verify non-existent video path raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            self.pipeline.predict("non_existent_video.mp4")

    def test_zero_byte_video(self):
        """Verify zero-byte video file raises VideoReadError."""
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            with self.assertRaises(VideoReadError):
                self.pipeline.predict(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_corrupted_video_file(self):
        """Verify non-video file with .mp4 extension raises VideoReadError."""
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_path = tmp.name
            tmp.write(b"CORRUPTED_VIDEO_HEADER_DATA_NOT_VALID")

        try:
            with self.assertRaises(VideoReadError):
                self.pipeline.predict(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_synthetic_video_inference(self):
        """Verify inference on a synthesized lightweight temporary video."""
        import cv2

        with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # Create a 6-frame synthetic video: 64x64 at 10 fps
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            out = cv2.VideoWriter(tmp_path, fourcc, 10.0, (64, 64))
            for i in range(6):
                frame = np.full((64, 64, 3), fill_value=(i * 40) % 256, dtype=np.uint8)
                out.write(frame)
            out.release()

            result = self.pipeline.predict(tmp_path)

            self.assertEqual(result["status"], "success")
            self.assertEqual(result["num_sampled_frames"], 4)
            self.assertEqual(result["feature_sequence_shape"], [1, 4, 1280])
            self.assertIn(result["predicted_class_id"], [0, 1, 2])
            self.assertIn(result["predicted_class_label"], CLASS_NAMES)
            self.assertEqual(len(result["raw_logits"]), 3)
            self.assertEqual(len(result["probabilities"]), 3)
            self.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=4)
            self.assertFalse(result["is_model_trained"])
            self.assertIn("CRITICAL NOTICE", result["experimental_warning"])
            self.assertGreater(result["inference_duration_ms"], 0.0)

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_synthetic_video_inference_with_pretrained_backbone(self):
        """Verify video inference using pretrained EfficientNet-B0 backbone."""
        import cv2

        with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            out = cv2.VideoWriter(tmp_path, fourcc, 10.0, (64, 64))
            for i in range(4):
                frame = np.full((64, 64, 3), fill_value=i * 60, dtype=np.uint8)
                out.write(frame)
            out.release()

            pretrained_vid = EfficientNetGRUVideoClassifier(
                num_classes=NUM_CLASSES,
                weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1,
            )
            pipe = VideoInferencePipeline(model=pretrained_vid, target_num_frames=2)
            result = pipe.predict(tmp_path)

            self.assertEqual(result["status"], "success")
            self.assertEqual(result["num_sampled_frames"], 2)
            self.assertEqual(len(result["raw_logits"]), 3)
            self.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=4)
            del pretrained_vid, pipe
            import gc; gc.collect()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class TestInferenceIntegrityAndProperties(unittest.TestCase):
    """Verify general deep learning inference invariants."""

    def test_no_gradients_during_inference(self):
        """Verify inference does not compute gradients or modify requires_grad."""
        pipeline = ImageInferencePipeline()
        img = Image.new("RGB", (224, 224), color=(100, 150, 200))
        
        # Test that torch.is_grad_enabled is True outside, but forward pass inside inference_mode has no grad
        result = pipeline.predict(img)
        self.assertEqual(result["status"], "success")

        # Verify all model parameters have grad is None
        for name, param in pipeline.model.named_parameters():
            self.assertIsNone(param.grad, f"Parameter {name} has unexpected gradient.")


class TestTrainedPipelineIntegrationAndVerification(unittest.TestCase):
    """Verify Phase 10B trained checkpoint integration, SHA-256 checks, and failure handling."""

    def setUp(self):
        from detection.pipeline_manager import reset_pipelines
        reset_pipelines()

    def tearDown(self):
        from detection.pipeline_manager import reset_pipelines
        reset_pipelines()

    def test_image_pipeline_loads_trained_checkpoint(self):
        """Verify get_image_pipeline loads best_image_head.pth strictly and sets is_model_trained=True."""
        from detection.pipeline_manager import get_image_pipeline
        pipeline = get_image_pipeline(device="cpu")
        self.assertTrue(pipeline.model.is_trained_for_detection)
        self.assertFalse(pipeline.model.training)
        
        # Verify forward pass produces shape [1, 3] and sum ~ 1.0
        dummy_img = Image.new("RGB", (224, 224), color=(120, 180, 240))
        pred = pipeline.predict(dummy_img)
        self.assertEqual(pred["status"], "success")
        self.assertEqual(len(pred["raw_logits"]), 3)
        self.assertEqual(len(pred["probabilities"]), 3)
        self.assertAlmostEqual(sum(pred["probabilities"]), 1.0, places=4)
        self.assertTrue(pred["is_model_trained"])
        self.assertEqual(pred["experimental_warning"], "")

    def test_video_pipeline_loads_trained_checkpoint_16_frames(self):
        """Verify get_video_pipeline loads best_video_temporal.pth strictly with 16 frames."""
        from detection.pipeline_manager import get_video_pipeline
        pipeline = get_video_pipeline(device="cpu", target_num_frames=16)
        self.assertTrue(pipeline.model.is_trained_for_detection)
        self.assertEqual(pipeline.target_num_frames, 16)
        self.assertFalse(pipeline.model.training)

    def test_image_checkpoint_missing_raises_error(self):
        """Verify requesting non-existent checkpoint raises CheckpointNotFoundError."""
        from detection.pipeline_manager import get_image_pipeline, CheckpointNotFoundError
        with self.assertRaises(CheckpointNotFoundError):
            get_image_pipeline(device="cpu", checkpoint_path="non_existent_head.pth", enforce_trained=True)

    def test_video_checkpoint_missing_raises_error(self):
        """Verify requesting non-existent video checkpoint raises CheckpointNotFoundError."""
        from detection.pipeline_manager import get_video_pipeline, CheckpointNotFoundError
        with self.assertRaises(CheckpointNotFoundError):
            get_video_pipeline(device="cpu", checkpoint_path="non_existent_video.pth", enforce_trained=True)

    def test_image_checkpoint_sha256_mismatch_raises_error(self):
        """Verify tampered checkpoint raises CheckpointIntegrityError."""
        from detection.pipeline_manager import get_image_pipeline, CheckpointIntegrityError, IMAGE_HEAD_CHECKPOINT_PATH
        from unittest.mock import patch
        with patch("detection.pipeline_manager.compute_sha256", return_value="bad_hash_00000000000000000000000000000000"):
            with self.assertRaises(CheckpointIntegrityError):
                get_image_pipeline(device="cpu", checkpoint_path=IMAGE_HEAD_CHECKPOINT_PATH, enforce_trained=True)

    def test_video_checkpoint_sha256_mismatch_raises_error(self):
        """Verify tampered video checkpoint raises CheckpointIntegrityError."""
        from detection.pipeline_manager import get_video_pipeline, CheckpointIntegrityError, VIDEO_TEMPORAL_CHECKPOINT_PATH
        from unittest.mock import patch
        with patch("detection.pipeline_manager.compute_sha256", return_value="bad_hash_00000000000000000000000000000000"):
            with self.assertRaises(CheckpointIntegrityError):
                get_video_pipeline(device="cpu", checkpoint_path=VIDEO_TEMPORAL_CHECKPOINT_PATH, enforce_trained=True)


class TestMLPPipelineIntegrationAndVerification(unittest.TestCase):
    """Verify Phase 13A MLP checkpoint integration, SHA-256 checks, strict loading, and failure handling."""

    def setUp(self):
        from detection.pipeline_manager import reset_pipelines
        reset_pipelines()

    def tearDown(self):
        from detection.pipeline_manager import reset_pipelines
        reset_pipelines()

    def test_mlp_checkpoint_loads_successfully(self):
        """1. Verify MLP checkpoint loads successfully with trained status and eval mode."""
        from detection.pipeline_manager import get_image_pipeline
        pipeline = get_image_pipeline(device="cpu", head_type="mlp")
        self.assertEqual(pipeline.model.head_type, "mlp")
        self.assertTrue(pipeline.model.is_trained_for_detection)
        self.assertFalse(pipeline.model.training)

    def test_mlp_sha256_verification_succeeds(self):
        """2. Verify SHA-256 verification succeeds for canonical MLP checkpoint."""
        from detection.pipeline_manager import compute_sha256, IMAGE_MLP_CHECKPOINT_PATH, EXPECTED_IMAGE_MLP_SHA256
        self.assertTrue(os.path.isfile(IMAGE_MLP_CHECKPOINT_PATH))
        actual_sha = compute_sha256(IMAGE_MLP_CHECKPOINT_PATH)
        self.assertEqual(actual_sha, EXPECTED_IMAGE_MLP_SHA256)

    def test_mlp_state_dict_loads_strictly(self):
        """3. Verify state dictionary loads strictly with expected key names and shapes."""
        from detection.pipeline_manager import get_image_pipeline, IMAGE_MLP_CHECKPOINT_PATH
        pipeline = get_image_pipeline(device="cpu", head_type="mlp")
        ckpt_data = torch.load(IMAGE_MLP_CHECKPOINT_PATH, map_location="cpu")
        expected_keys = {
            "net.0.weight", "net.0.bias",
            "net.1.weight", "net.1.bias",
            "net.4.weight", "net.4.bias",
        }
        self.assertEqual(set(ckpt_data.keys()), expected_keys)
        # Verify model head state matches checkpoint tensors
        mlp_head = pipeline.model.vit.heads.head
        self.assertTrue(torch.equal(mlp_head.net[0].weight, ckpt_data["net.0.weight"]))
        self.assertTrue(torch.equal(mlp_head.net[4].bias, ckpt_data["net.4.bias"]))

    def test_mlp_incorrect_sha256_rejected(self):
        """4. Verify tampered SHA-256 for canonical MLP checkpoint raises CheckpointIntegrityError."""
        from detection.pipeline_manager import get_image_pipeline, CheckpointIntegrityError, IMAGE_MLP_CHECKPOINT_PATH
        from unittest.mock import patch
        with patch("detection.pipeline_manager.compute_sha256", return_value="deadbeef" * 8):
            with self.assertRaises(CheckpointIntegrityError):
                get_image_pipeline(device="cpu", checkpoint_path=IMAGE_MLP_CHECKPOINT_PATH, head_type="mlp")

    def test_mlp_missing_checkpoint_rejected(self):
        """5. Verify requesting non-existent MLP checkpoint raises CheckpointNotFoundError."""
        from detection.pipeline_manager import get_image_pipeline, CheckpointNotFoundError
        with self.assertRaises(CheckpointNotFoundError):
            get_image_pipeline(device="cpu", checkpoint_path="non_existent_mlp.pth", head_type="mlp")

    def test_mlp_incorrect_state_dict_keys_rejected(self):
        """6. Verify state dict with incorrect keys raises CheckpointArchitectureError."""
        from detection.pipeline_manager import get_image_pipeline, CheckpointArchitectureError
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as tmp:
            tmp_path = tmp.name
            torch.save({"net.invalid.weight": torch.randn(3, 10)}, tmp_path)
        try:
            with self.assertRaises(CheckpointArchitectureError):
                get_image_pipeline(device="cpu", checkpoint_path=tmp_path, head_type="mlp")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_mlp_parameters_no_grad(self):
        """7. Verify all model parameters have requires_grad=False."""
        from detection.pipeline_manager import get_image_pipeline
        pipeline = get_image_pipeline(device="cpu", head_type="mlp")
        for name, param in pipeline.model.named_parameters():
            self.assertFalse(param.requires_grad, f"Parameter {name} has requires_grad=True")

    def test_mlp_runs_in_evaluation_mode(self):
        """8. Verify model runs in evaluation mode before and after inference."""
        from detection.pipeline_manager import get_image_pipeline
        pipeline = get_image_pipeline(device="cpu", head_type="mlp")
        self.assertFalse(pipeline.model.training)
        dummy_img = Image.new("RGB", (224, 224), color=(60, 120, 180))
        pipeline.predict(dummy_img)
        self.assertFalse(pipeline.model.training)

    def test_mlp_prediction_returns_three_valid_probabilities(self):
        """9. Verify prediction returns three valid probabilities between 0.0 and 1.0."""
        from detection.pipeline_manager import get_image_pipeline
        pipeline = get_image_pipeline(device="cpu", head_type="mlp")
        dummy_img = Image.new("RGB", (224, 224), color=(80, 140, 200))
        pred = pipeline.predict(dummy_img)
        self.assertEqual(pred["status"], "success")
        self.assertEqual(len(pred["probabilities"]), 3)
        for p in pred["probabilities"]:
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_mlp_probabilities_sum_to_one(self):
        """10. Verify predicted probabilities sum approximately to 1.0."""
        from detection.pipeline_manager import get_image_pipeline
        pipeline = get_image_pipeline(device="cpu", head_type="mlp")
        dummy_img = Image.new("RGB", (224, 224), color=(90, 150, 210))
        pred = pipeline.predict(dummy_img)
        self.assertAlmostEqual(sum(pred["probabilities"]), 1.0, places=4)

    def test_mlp_class_ids_and_labels_mapping(self):
        """11. Verify class IDs and labels follow the existing taxonomy."""
        from detection.pipeline_manager import get_image_pipeline
        pipeline = get_image_pipeline(device="cpu", head_type="mlp")
        dummy_img = Image.new("RGB", (224, 224), color=(110, 170, 230))
        pred = pipeline.predict(dummy_img)
        self.assertIn(pred["predicted_class_id"], [0, 1, 2])
        self.assertEqual(pred["predicted_class_label"], CLASS_NAMES[pred["predicted_class_id"]])

    def test_explicit_linear_configuration_loads_phase9b(self):
        """12. Verify explicit linear configuration still loads Phase 9B linear checkpoint."""
        from detection.pipeline_manager import get_image_pipeline
        pipeline = get_image_pipeline(device="cpu", head_type="linear")
        self.assertEqual(pipeline.model.head_type, "linear")
        self.assertIsInstance(pipeline.model.vit.heads.head, torch.nn.Linear)
        self.assertTrue(pipeline.model.is_trained_for_detection)

    def test_explicit_mlp_never_falls_back_to_linear(self):
        """13. Verify explicit MLP configuration raises error rather than falling back to linear."""
        from detection.pipeline_manager import get_image_pipeline, CheckpointNotFoundError
        with self.assertRaises(CheckpointNotFoundError):
            get_image_pipeline(
                device="cpu",
                checkpoint_path="non_existent_mlp_explicit.pth",
                enforce_trained=True,
                head_type="mlp",
            )


class TestProductionActivationAndPromotion(unittest.TestCase):
    """Test suite for Phase 13B Production Activation & Promotion of MLP as default head."""

    def setUp(self):
        from detection.pipeline_manager import reset_pipelines
        reset_pipelines()
        self.orig_env = os.environ.get("FALSIFYX_IMAGE_HEAD_TYPE")

    def tearDown(self):
        from detection.pipeline_manager import reset_pipelines
        if self.orig_env is not None:
            os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = self.orig_env
        elif "FALSIFYX_IMAGE_HEAD_TYPE" in os.environ:
            del os.environ["FALSIFYX_IMAGE_HEAD_TYPE"]
        reset_pipelines()

    def test_default_configuration_selects_candidate(self):
        """1. Verify default configuration without arguments selects candidate (Phase 21)."""
        from detection.pipeline_manager import get_image_pipeline
        pipeline = get_image_pipeline(device="cpu")
        self.assertEqual(pipeline.model.head_type, "candidate")
        self.assertTrue(pipeline.model.is_trained_for_detection)

    def test_explicit_mlp_configuration_selects_mlp(self):
        """2. Verify explicit mlp argument selects MLP."""
        from detection.pipeline_manager import get_image_pipeline
        pipeline = get_image_pipeline(device="cpu", head_type="mlp")
        self.assertEqual(pipeline.model.head_type, "mlp")

    def test_explicit_linear_configuration_selects_linear(self):
        """3. Verify explicit linear argument selects Linear."""
        from detection.pipeline_manager import get_image_pipeline
        pipeline = get_image_pipeline(device="cpu", head_type="linear")
        self.assertEqual(pipeline.model.head_type, "linear")
        self.assertIsInstance(pipeline.model.vit.heads.head, torch.nn.Linear)

    def test_unset_environment_variable_selects_candidate(self):
        """4. Verify unset environment variable selects candidate as production default."""
        from detection.pipeline_manager import get_image_pipeline
        if "FALSIFYX_IMAGE_HEAD_TYPE" in os.environ:
            del os.environ["FALSIFYX_IMAGE_HEAD_TYPE"]
        pipeline = get_image_pipeline(device="cpu")
        self.assertEqual(pipeline.model.head_type, "candidate")

    def test_invalid_configuration_fails_safely(self):
        """5. Verify invalid configuration raises ValueError."""
        from detection.pipeline_manager import get_image_pipeline
        with self.assertRaises(ValueError):
            get_image_pipeline(device="cpu", head_type="unsupported_head")
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "invalid_head"
        with self.assertRaises(ValueError):
            get_image_pipeline(device="cpu")

    def test_mlp_checkpoint_integrity_remains_active(self):
        """6. Verify MLP checkpoint integrity verification rejects bad hash."""
        from detection.pipeline_manager import get_image_pipeline, CheckpointIntegrityError, IMAGE_MLP_CHECKPOINT_PATH
        from unittest.mock import patch
        with patch("detection.pipeline_manager.compute_sha256", return_value="0" * 64):
            with self.assertRaises(CheckpointIntegrityError):
                get_image_pipeline(device="cpu", checkpoint_path=IMAGE_MLP_CHECKPOINT_PATH)

    def test_mlp_loading_errors_do_not_silent_fallback(self):
        """7. Verify MLP loading failure never falls back silently to Linear."""
        from detection.pipeline_manager import get_image_pipeline, CheckpointNotFoundError
        with self.assertRaises(CheckpointNotFoundError):
            get_image_pipeline(device="cpu", checkpoint_path="missing_mlp_model.pth")

    def test_pipeline_reset_and_reinitialization(self):
        """8. Verify pipeline reset and reinitialization allows dynamic head switching."""
        from detection.pipeline_manager import get_image_pipeline, reset_pipelines
        # Step 1: Default Candidate (Phase 21)
        pipe1 = get_image_pipeline(device="cpu")
        self.assertEqual(pipe1.model.head_type, "candidate")

        # Step 2: Switch to Linear via env var + reset
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "linear"
        reset_pipelines()
        pipe2 = get_image_pipeline(device="cpu")
        self.assertEqual(pipe2.model.head_type, "linear")

        # Step 3: Switch to MLP via env var + reset
        os.environ["FALSIFYX_IMAGE_HEAD_TYPE"] = "mlp"
        reset_pipelines()
        pipe3 = get_image_pipeline(device="cpu")
        self.assertEqual(pipe3.model.head_type, "mlp")


if __name__ == "__main__":
    unittest.main()

