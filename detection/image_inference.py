"""
Reusable Image Inference Pipeline for FalsifyX.

Provides robust, memory-safe inference for the Vision Transformer (ViT-B/16)
three-class classifier (Real, AI-generated, Manipulated).

Features:
- Validates image readability, format, and content.
- Applies official TorchVision ViT-B/16 preprocessing (256 bilinear resize, 224 center crop, ImageNet normalization).
- Executes inference in torch.inference_mode() with model.eval().
- Returns structured results with raw logits, softmax probabilities, and timing.
- Handles CPU/device allocation safely without unnecessary tensor copies.
- Explicitly flags untrained classification heads to prevent misleading claims.
"""

from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Union
import io
import os
import time

import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from configs.class_mapping import (
    CLASS_MAPPING,
    CLASS_NAMES,
    NUM_CLASSES,
    get_class_name,
)
from configs.calibration import (
    DEFAULT_IMAGE_MLP_TEMPERATURE,
    get_calibration_provenance,
    get_image_temperature,
    validate_temperature,
)
from training.image.image_model import ViTImageClassifier


class ImageInferenceError(Exception):
    """Base exception for image inference failures."""
    pass


class InvalidImageInputError(ImageInferenceError, ValueError):
    """Raised when the input path, format, or tensor is invalid."""
    pass


class ImageReadError(ImageInferenceError, IOError):
    """Raised when an image cannot be decoded or read."""
    pass


class ImageInferencePipeline:
    """
    Inference pipeline for three-class image deepfake detection using ViT-B/16.
    
    Attributes:
        model (ViTImageClassifier): The underlying 3-class Vision Transformer.
        device (torch.device): Execution device (CPU or CUDA).
        transforms (torchvision.transforms.Compose): Preprocessing transformation pipeline.
    """

    def __init__(
        self,
        model: Optional[ViTImageClassifier] = None,
        device: Optional[Union[str, torch.device]] = None,
        custom_transforms: Optional[Any] = None,
        temperature: Optional[float] = None,
        head_type: Optional[str] = None,
    ) -> None:
        """
        Initialize the Image Inference Pipeline.
        
        Args:
            model: Optional ViTImageClassifier instance. If None, instantiates a default
                   ViTImageClassifier(weights=None) in evaluation mode.
            device: Execution device ('cpu', 'cuda', etc.). Defaults to CPU.
            custom_transforms: Optional torchvision transform pipeline. If None, uses
                              ViTImageClassifier.get_default_transforms().
            temperature: Optional explicit calibration temperature T. If None, resolves
                         automatically from active configuration and head type.
            head_type: Optional classification head identifier ('mlp' or 'linear').
        """
        # Determine execution device
        if device is None:
            self.device = torch.device("cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        elif isinstance(device, torch.device):
            self.device = device
        else:
            raise TypeError(f"Expected str or torch.device for device, got {type(device).__name__}")

        # Instantiate or assign model
        if model is None:
            self.model = ViTImageClassifier(num_classes=NUM_CLASSES)
        elif isinstance(model, (ViTImageClassifier, torch.nn.Module)):
            self.model = model
        else:
            raise TypeError(
                f"Expected ViTImageClassifier or nn.Module instance, got {type(model).__name__}"
            )

        # Move to target device and lock in evaluation mode
        self.model.to(self.device)
        self.model.eval()

        # Resolve head type
        self.head_type = (head_type or getattr(self.model, "head_type", "linear")).strip().lower()

        # Requirement 9B: Resolve and validate calibration temperature
        if temperature is not None:
            self.temperature = validate_temperature(temperature)
        else:
            self.temperature = get_image_temperature(self.head_type)

        # Set preprocessing transform pipeline
        if custom_transforms is not None:
            self.transforms = custom_transforms
        else:
            self.transforms = ViTImageClassifier.get_default_transforms()

    def predict(
        self,
        image_input: Union[str, Path, bytes, BinaryIO, Image.Image],
    ) -> Dict[str, Any]:
        """
        Execute three-class deepfake detection inference on a single image.
        
        Args:
            image_input: File path (str/Path), raw bytes, binary stream, or PIL Image.
            
        Returns:
            Dict[str, Any] containing:
                - status: 'success'
                - predicted_class_id: int (0, 1, or 2)
                - predicted_class_label: str ('Real', 'AI-generated', 'Manipulated')
                - raw_logits: List[float] of shape [3]
                - probabilities: List[float] of shape [3] summing to ~1.0
                - confidence: float (probability of predicted class)
                - inference_duration_ms: float (elapsed inference time in milliseconds)
                - device: str ('cpu')
                - is_model_trained: bool
                - experimental_warning: str
        """
        # Step 1: Ingest and validate image
        pil_image = self._load_and_validate_image(image_input)

        try:
            # Step 2: Apply preprocessing transformations
            # Transforms output shape: [3, 224, 224]
            input_tensor = self.transforms(pil_image)
            
            # Step 3: Add batch dimension -> [1, 3, 224, 224]
            input_batch = input_tensor.unsqueeze(0).to(self.device)
            
            # Step 4: Execute inference under inference_mode
            start_time = time.perf_counter()
            with torch.inference_mode():
                # Raw unnormalized model logits: [1, 3]
                logits = self.model(input_batch)

                # Numerical validity checks on raw model logits
                if not torch.isfinite(logits).all():
                    raise ImageInferenceError("Image classifier produced non-finite (NaN or Inf) logits.")
                if logits.shape[-1] != NUM_CLASSES:
                    raise ImageInferenceError(
                        f"Expected {NUM_CLASSES} output logits, got shape {list(logits.shape)}."
                    )

                # Step 4A: Determine raw winning class
                raw_pred_id = int(torch.argmax(logits, dim=1).item())

                # Step 4B: Requirement 9B — Temperature Scaling before softmax: z_scaled = z / T
                scaled_logits = logits / self.temperature

                # Step 4C: Compute calibrated softmax probabilities
                probabilities = torch.softmax(scaled_logits, dim=1)

                # Step 4D: Enforce strictly invariant winning prediction: argmax(z) == argmax(z/T)
                cal_pred_id = int(torch.argmax(probabilities, dim=1).item())
                if raw_pred_id != cal_pred_id:
                    raise ImageInferenceError(
                        f"Temperature scaling violated predicted-class invariance! "
                        f"Raw argmax: {raw_pred_id}, Scaled argmax: {cal_pred_id} (T={self.temperature})"
                    )

                # Step 4E: Validate calibrated probability vector
                if not torch.isfinite(probabilities).all():
                    raise ImageInferenceError("Calibrated probabilities contain non-finite (NaN or Inf) values.")
                if (probabilities < 0.0).any() or (probabilities > 1.0).any():
                    raise ImageInferenceError("Calibrated probability contains values outside valid range [0.0, 1.0].")
                prob_sum = float(torch.sum(probabilities, dim=1).item())
                if abs(prob_sum - 1.0) > 1e-4:
                    raise ImageInferenceError(
                        f"Calibrated probabilities do not sum to 1.0 (sum={prob_sum:.6f})."
                    )

            duration_ms = (time.perf_counter() - start_time) * 1000.0

            # Step 5: Format structured output
            logits_list = logits[0].detach().cpu().tolist()
            scaled_logits_list = scaled_logits[0].detach().cpu().tolist()
            probs_list = probabilities[0].detach().cpu().tolist()
            pred_class_id = cal_pred_id
            pred_class_label = get_class_name(pred_class_id)
            confidence = probs_list[pred_class_id]

            is_trained = getattr(self.model, "is_trained_for_detection", False)

            provenance = get_calibration_provenance(
                modality="image",
                head_type=self.head_type,
                temperature=self.temperature,
            )

            result_payload = {
                "status": "success",
                "predicted_class_id": pred_class_id,
                "predicted_class_label": pred_class_label,
                "raw_logits": logits_list,
                "scaled_logits": scaled_logits_list,
                "probabilities": probs_list,
                "confidence": round(confidence, 6),
                "confidence_score": round(confidence, 6),
                "temperature": self.temperature,
                "head_type": self.head_type,
                "calibration_method": provenance["calibration_method"],
                "confidence_label": provenance["confidence_label"],
                "is_calibrated": provenance["is_calibrated"],
                "disclaimer": provenance["disclaimer"],
                "inference_duration_ms": round(duration_ms, 3),
                "device": str(self.device),
                "is_model_trained": is_trained,
                "experimental_warning": (
                    "CRITICAL NOTICE: The Vision Transformer classification head has NOT been fine-tuned "
                    "on deepfake training data. Output logits reflect untrained/ImageNet-pretrained initializations "
                    "and MUST NOT be interpreted as verified detection results."
                    if not is_trained else ""
                ),
            }

            if self.head_type == "candidate":
                result_payload.update({
                    "model_architecture": provenance.get("model_architecture", "ViT-B/16 + ImageMLPClassifier"),
                    "candidate_phase": provenance.get("candidate_phase", "Phase 9C-2"),
                    "checkpoint_path": provenance.get("checkpoint_path", ""),
                    "checkpoint_sha256": provenance.get("checkpoint_sha256", ""),
                    "model_variant": provenance.get("model_variant", "candidate"),
                    "calibration_status": provenance.get("calibration_status", "uncalibrated"),
                })

            return result_payload

        finally:
            # Step 6: Memory safety - close PIL image if it was opened from file/bytes
            if isinstance(image_input, (str, Path, bytes, io.BytesIO)):
                try:
                    pil_image.close()
                except Exception:
                    pass

    def extract_features(
        self,
        image_input: Union[str, Path, bytes, BinaryIO, Image.Image],
    ) -> Dict[str, Any]:
        """
        Extract the 768-dimensional intermediate feature representation (CLS token)
        from a single image without evaluating classification logits.
        
        Args:
            image_input: File path, raw bytes, binary stream, or PIL Image.
            
        Returns:
            Dict[str, Any] containing feature metadata, vector, tensor, and timing.
        """
        pil_image = self._load_and_validate_image(image_input)
        try:
            input_tensor = self.transforms(pil_image)
            input_batch = input_tensor.unsqueeze(0).to(self.device)
            start_time = time.perf_counter()
            with torch.inference_mode():
                feat_tensor = self.model.extract_features(input_batch)
            duration_ms = (time.perf_counter() - start_time) * 1000.0

            is_valid = bool(torch.isfinite(feat_tensor).all().item())
            feat_list = feat_tensor[0].detach().cpu().tolist()

            return {
                "status": "success",
                "feature_dim": feat_tensor.shape[1],
                "feature_shape": list(feat_tensor.shape),
                "features": feat_list,
                "feature_tensor": feat_tensor.detach().cpu(),
                "extraction_duration_ms": round(duration_ms, 3),
                "numerical_validity": is_valid,
                "device": str(self.device),
            }
        finally:
            if isinstance(image_input, (str, Path, bytes, io.BytesIO)):
                try:
                    pil_image.close()
                except Exception:
                    pass

    @staticmethod
    def _safe_exif_transpose(img: Image.Image) -> Image.Image:
        """
        Safely apply PIL.ImageOps.exif_transpose to correct orientation using EXIF metadata.
        
        Preserves existing behaviour for images without EXIF orientation metadata.
        Does not modify the original image file on disk.
        Safely handles missing, invalid, or corrupted EXIF tags without crashing.
        Avoids applying orientation correction twice because exif_transpose strips
        the orientation tag from the returned image.
        """
        try:
            transposed = ImageOps.exif_transpose(img)
            return transposed if transposed is not None else img
        except Exception:
            return img

    def _load_and_validate_image(
        self,
        image_input: Union[str, Path, bytes, BinaryIO, Image.Image],
    ) -> Image.Image:
        """
        Validate input source, load image, correct EXIF orientation, and convert to RGB.
        
        Args:
            image_input: Supported image source.
            
        Returns:
            PIL.Image.Image: Decoded RGB image with corrected orientation.
        """
        if image_input is None:
            raise InvalidImageInputError("Image input cannot be None.")

        # Case 1: Existing PIL Image instance
        if isinstance(image_input, Image.Image):
            try:
                # Correct orientation from EXIF metadata safely
                transposed = self._safe_exif_transpose(image_input)
                # Ensure it is in RGB format
                if transposed.mode != "RGB":
                    return transposed.convert("RGB")
                return transposed
            except Exception as e:
                raise ImageReadError(f"Failed to convert PIL image to RGB: {e}") from e

        # Case 2: File path (str or Path)
        if isinstance(image_input, (str, Path)):
            path_str = str(image_input)
            if not os.path.exists(path_str):
                raise FileNotFoundError(f"Image file does not exist: {path_str}")
            if not os.path.isfile(path_str):
                raise InvalidImageInputError(f"Path is not a regular file: {path_str}")
            if os.path.getsize(path_str) == 0:
                raise ImageReadError(f"Image file is empty (0 bytes): {path_str}")
            
            try:
                # Open, correct orientation from EXIF, and convert to RGB
                img = Image.open(path_str)
                img = self._safe_exif_transpose(img)
                img.load()  # Force load pixel data to catch corrupted files immediately
                if img.mode != "RGB":
                    img = img.convert("RGB")
                return img
            except UnidentifiedImageError as e:
                raise ImageReadError(
                    f"Unsupported or unrecognized image format for file: {path_str}"
                ) from e
            except Exception as e:
                raise ImageReadError(f"Failed to read image from {path_str}: {e}") from e

        # Case 3: Raw bytes
        if isinstance(image_input, bytes):
            if len(image_input) == 0:
                raise ImageReadError("Image byte buffer is empty (0 bytes).")
            try:
                buffer = io.BytesIO(image_input)
                img = Image.open(buffer)
                img = self._safe_exif_transpose(img)
                img.load()
                if img.mode != "RGB":
                    img = img.convert("RGB")
                return img
            except UnidentifiedImageError as e:
                raise ImageReadError("Byte buffer is not a recognized image format.") from e
            except Exception as e:
                raise ImageReadError(f"Failed to decode image from byte buffer: {e}") from e

        # Case 4: File-like binary stream
        if hasattr(image_input, "read"):
            try:
                img = Image.open(image_input)
                img = self._safe_exif_transpose(img)
                img.load()
                if img.mode != "RGB":
                    img = img.convert("RGB")
                return img
            except Exception as e:
                raise ImageReadError(f"Failed to decode image from stream: {e}") from e

        raise InvalidImageInputError(
            f"Unsupported image input type: {type(image_input).__name__}. "
            f"Expected str, Path, bytes, binary stream, or PIL.Image.Image."
        )

