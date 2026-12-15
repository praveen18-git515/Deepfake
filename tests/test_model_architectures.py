"""
Unit tests for FalsifyX Three-Class Deep Learning Architectures.

Verifies:
1. Shared three-class taxonomy configuration (0: Real, 1: AI-generated, 2: Manipulated).
2. ViT-B/16 image classifier construction, dimensions, validation, and parameter counts.
3. EfficientNet-B0 + GRU video classifier construction, dimensions, validation, and parameter counts.
4. Lightweight forward pass tensor shapes (image: [1, 3, 224, 224] -> [1, 3]; video: [1, 2, 3, 224, 224] -> [1, 3]).
5. Configurable sequence lengths for video detection.
"""

import sys
import unittest
import torch

from configs.class_mapping import (
    CLASS_MAPPING,
    CLASS_NAMES,
    NUM_CLASSES,
    get_class_id,
    get_class_name,
    validate_three_class_logits_shape,
)
from training.image.image_model import ViTImageClassifier, ImageMLPClassifier
from training.video.video_model import EfficientNetGRUVideoClassifier


class TestClassMapping(unittest.TestCase):
    """Test suite for the shared three-class taxonomy configuration."""

    def test_class_count(self):
        """Verify exactly three classes are defined."""
        self.assertEqual(NUM_CLASSES, 3)
        self.assertEqual(len(CLASS_MAPPING), 3)
        self.assertEqual(len(CLASS_NAMES), 3)

    def test_class_ids_and_names(self):
        """Verify exact class IDs and labels in order."""
        self.assertEqual(CLASS_MAPPING[0], "Real")
        self.assertEqual(CLASS_MAPPING[1], "AI-generated")
        self.assertEqual(CLASS_MAPPING[2], "Manipulated")
        self.assertEqual(CLASS_NAMES, ["Real", "AI-generated", "Manipulated"])

    def test_class_lookup_helpers(self):
        """Verify label to ID and ID to label lookups."""
        self.assertEqual(get_class_name(0), "Real")
        self.assertEqual(get_class_name(1), "AI-generated")
        self.assertEqual(get_class_name(2), "Manipulated")
        self.assertEqual(get_class_id("Real"), 0)
        self.assertEqual(get_class_id("AI-generated"), 1)
        self.assertEqual(get_class_id("Manipulated"), 2)

    def test_invalid_class_lookup(self):
        """Verify invalid class lookups raise ValueError."""
        with self.assertRaises(ValueError):
            get_class_name(99)
        with self.assertRaises(ValueError):
            get_class_id("UnknownClass")

    def test_validate_logits_shape_helper(self):
        """Verify validation helper strictly requires [B, 3]."""
        validate_three_class_logits_shape((1, 3))
        validate_three_class_logits_shape((8, 3))
        with self.assertRaises(ValueError):
            validate_three_class_logits_shape((1, 2))  # Binary not allowed
        with self.assertRaises(ValueError):
            validate_three_class_logits_shape((1, 4))  # 4 classes not allowed
        with self.assertRaises(ValueError):
            validate_three_class_logits_shape((1, 3, 3))  # 3D not allowed


class TestViTImageClassifierStructure(unittest.TestCase):
    """Test suite for the ViT-B/16 image classifier structure and parameters."""

    def setUp(self):
        self.model = ViTImageClassifier(num_classes=3)

    def test_model_construction(self):
        """Verify ViT-B/16 constructs cleanly with weights=None."""
        self.assertIsInstance(self.model, ViTImageClassifier)
        self.assertEqual(self.model.num_classes, 3)
        self.assertEqual(self.model.in_features, 768)

    def test_classification_head_dimensions(self):
        """Verify the head has in_features=768 and out_features=3."""
        head = self.model.vit.heads.head
        self.assertIsInstance(head, torch.nn.Linear)
        self.assertEqual(head.in_features, 768)
        self.assertEqual(head.out_features, 3)

    def test_parameter_counts(self):
        """Verify parameter count calculation."""
        params = self.model.get_num_parameters()
        self.assertIn("total_parameters", params)
        self.assertIn("trainable_parameters", params)
        self.assertIn("frozen_parameters", params)
        self.assertGreater(params["total_parameters"], 85_000_000)
        self.assertEqual(params["total_parameters"], params["trainable_parameters"])
        self.assertEqual(params["frozen_parameters"], 0)

    def test_input_validation_dimension(self):
        """Verify input validation rejects non-4D tensors."""
        with self.assertRaises(ValueError):
            self.model(torch.randn(3, 224, 224))  # 3D tensor
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 1, 3, 224, 224))  # 5D tensor

    def test_input_validation_channels(self):
        """Verify input validation rejects non-RGB images."""
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 1, 224, 224))  # 1 channel (grayscale)
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 4, 224, 224))  # 4 channels (RGBA)

    def test_input_validation_resolution(self):
        """Verify input validation rejects non-224x224 resolutions."""
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 3, 128, 128))
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 3, 256, 256))

    def test_input_validation_batch_size(self):
        """Verify input validation rejects empty batches."""
        with self.assertRaises(ValueError):
            self.model(torch.randn(0, 3, 224, 224))


class TestEfficientNetGRUVideoClassifierStructure(unittest.TestCase):
    """Test suite for EfficientNet-B0 + GRU video classifier structure and parameters."""

    def setUp(self):
        self.model = EfficientNetGRUVideoClassifier(num_classes=3, hidden_dim=256, num_gru_layers=2)

    def test_model_construction(self):
        """Verify video model constructs cleanly with weights=None."""
        self.assertIsInstance(self.model, EfficientNetGRUVideoClassifier)
        self.assertEqual(self.model.num_classes, 3)
        self.assertEqual(self.model.feature_dim, 1280)
        self.assertEqual(self.model.hidden_dim, 256)
        self.assertEqual(self.model.num_gru_layers, 2)

    def test_gru_configuration(self):
        """Verify GRU dimensions and flags."""
        gru = self.model.gru
        self.assertEqual(gru.input_size, 1280)
        self.assertEqual(gru.hidden_size, 256)
        self.assertEqual(gru.num_layers, 2)
        self.assertTrue(gru.batch_first)

    def test_classification_head_dimensions(self):
        """Verify classifier output produces exactly 3 logits."""
        # self.model.classifier has Dropout and Linear
        linear = self.model.classifier[1]
        self.assertIsInstance(linear, torch.nn.Linear)
        self.assertEqual(linear.in_features, 256)
        self.assertEqual(linear.out_features, 3)

    def test_backbone_freezing(self):
        """Verify freezing backbone correctly sets requires_grad."""
        frozen_model = EfficientNetGRUVideoClassifier(num_classes=3, freeze_backbone=True)
        params = frozen_model.get_num_parameters()
        self.assertGreater(params["frozen_parameters"], 0)
        self.assertEqual(params["spatial_extractor_trainable"], 0)
        # GRU and classifier remain trainable
        self.assertGreater(params["trainable_parameters"], 0)

    def test_input_validation_dimension(self):
        """Verify input validation rejects non-5D tensors."""
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 3, 224, 224))  # 4D tensor

    def test_input_validation_empty_sequence(self):
        """Verify input validation rejects sequences with T=0."""
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 0, 3, 224, 224))

    def test_input_validation_channels(self):
        """Verify input validation rejects non-RGB video frames."""
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 2, 1, 224, 224))


class TestModelForwardPasses(unittest.TestCase):
    """Test suite for lightweight forward pass verification in evaluation mode."""

    def test_vit_forward_pass_lightweight(self):
        """
        Verify ViT-B/16 forward pass with batch size 1 and image [1, 3, 224, 224].
        Executed on CPU under torch.no_grad().
        """
        model = ViTImageClassifier(num_classes=3)
        model.eval()
        
        dummy_image = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            logits = model(dummy_image)
            
        self.assertEqual(logits.shape, torch.Size([1, 3]))
        self.assertFalse(torch.isnan(logits).any().item())
        self.assertFalse(torch.isinf(logits).any().item())

    def test_video_forward_pass_short_sequence(self):
        """
        Verify EfficientNet-B0 + GRU forward pass with batch size 1 and T=2 frames.
        Executed on CPU under torch.no_grad().
        """
        model = EfficientNetGRUVideoClassifier(num_classes=3, hidden_dim=256, num_gru_layers=2)
        model.eval()
        
        # Short sequence of T=2 frames at 224x224
        dummy_video = torch.randn(1, 2, 3, 224, 224)
        with torch.no_grad():
            logits = model(dummy_video)
            
        self.assertEqual(logits.shape, torch.Size([1, 3]))
        self.assertFalse(torch.isnan(logits).any().item())
        self.assertFalse(torch.isinf(logits).any().item())

    def test_video_forward_pass_variable_sequence_length(self):
        """
        Verify video model supports configurable sequence lengths (e.g., T=3 frames).
        """
        model = EfficientNetGRUVideoClassifier(num_classes=3, hidden_dim=256, num_gru_layers=2)
        model.eval()
        
        # Configurable sequence of T=3 frames
        dummy_video = torch.randn(1, 3, 3, 224, 224)
        with torch.no_grad():
            logits = model(dummy_video)
            
        self.assertEqual(logits.shape, torch.Size([1, 3]))


class TestImageMLPArchitectureAndViTIntegration(unittest.TestCase):
    """Test suite for Phase 13A Nonlinear MLP head and ViT-B/16 dual-head integration."""

    def test_mlp_head_parameter_count(self):
        """Verify MLP head parameter count exactly equals 198,147."""
        mlp = ImageMLPClassifier(in_features=768, hidden_dim=256, num_classes=3, dropout=0.30)
        total_params = sum(p.numel() for p in mlp.parameters())
        self.assertEqual(total_params, 198_147)

    def test_mlp_input_dimension(self):
        """Verify MLP input dimension equals 768."""
        mlp = ImageMLPClassifier(in_features=768, hidden_dim=256, num_classes=3, dropout=0.30)
        self.assertEqual(mlp.in_features, 768)
        self.assertEqual(mlp.net[0].in_features, 768)

    def test_mlp_output_dimension(self):
        """Verify MLP output dimension equals 3."""
        mlp = ImageMLPClassifier(in_features=768, hidden_dim=256, num_classes=3, dropout=0.30)
        self.assertEqual(mlp.num_classes, 3)
        self.assertEqual(mlp.net[4].out_features, 3)

    def test_mlp_dropout_probability(self):
        """Verify MLP dropout probability equals 0.30."""
        mlp = ImageMLPClassifier(in_features=768, hidden_dim=256, num_classes=3, dropout=0.30)
        self.assertEqual(mlp.dropout_p, 0.30)
        self.assertEqual(mlp.net[3].p, 0.30)

    def test_mlp_forward_pass_single(self):
        """Verify ViT with MLP head forward pass produces [1, 3]."""
        model = ViTImageClassifier(num_classes=3, head_type="mlp")
        model.eval()
        dummy_image = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            logits = model(dummy_image)
        self.assertEqual(logits.shape, torch.Size([1, 3]))
        self.assertFalse(torch.isnan(logits).any().item())

    def test_mlp_forward_pass_batch(self):
        """Verify ViT with MLP head batch forward pass produces [2, 3]."""
        model = ViTImageClassifier(num_classes=3, head_type="mlp")
        model.eval()
        dummy_batch = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits = model(dummy_batch)
        self.assertEqual(logits.shape, torch.Size([2, 3]))
        self.assertFalse(torch.isnan(logits).any().item())

    def test_linear_mode_uses_linear_layer(self):
        """Verify linear mode still uses nn.Linear(768, 3)."""
        model = ViTImageClassifier(num_classes=3, head_type="linear")
        self.assertEqual(model.head_type, "linear")
        self.assertIsInstance(model.vit.heads.head, torch.nn.Linear)
        self.assertEqual(model.vit.heads.head.in_features, 768)
        self.assertEqual(model.vit.heads.head.out_features, 3)

    def test_default_constructor_selects_linear(self):
        """Verify default constructor still selects linear mode."""
        model = ViTImageClassifier(num_classes=3)
        self.assertEqual(model.head_type, "linear")
        self.assertIsInstance(model.vit.heads.head, torch.nn.Linear)
        self.assertEqual(model.vit.heads.head.in_features, 768)
        self.assertEqual(model.vit.heads.head.out_features, 3)

    def test_invalid_head_type_rejected(self):
        """Verify invalid head type raises ValueError."""
        with self.assertRaises(ValueError):
            ViTImageClassifier(num_classes=3, head_type="unsupported_architecture")
        with self.assertRaises(TypeError):
            ViTImageClassifier(num_classes=3, head_type=123)  # Non-string


if __name__ == "__main__":
    unittest.main()

