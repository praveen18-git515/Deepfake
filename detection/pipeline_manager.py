"""
Pipeline Manager for FalsifyX Web Service.

Provides thread-safe, lazy singleton management for image and video deepfake
inference pipelines to prevent redundant memory allocation and multiple model copies.
Enforces strict cryptographic verification (SHA-256) and strict state-dict loading
for Phase 9B trained checkpoints.
"""

from typing import Dict, Optional, Tuple
import hashlib
import logging
import os
import threading
import torch

from configs.class_mapping import NUM_CLASSES
from detection.image_inference import ImageInferencePipeline
from detection.video_inference import VideoInferencePipeline
from training.image.image_model import ViTImageClassifier
from training.video.video_model import EfficientNetGRUVideoClassifier

logger = logging.getLogger(__name__)

# Base directories and checkpoint paths
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXPECTED_IMAGE_HEAD_SHA256 = (
    "75d3bfa99fdc2c1ebbae7290fe6e6800a9e50aab12e1f4462509049a7d6b1a57"
)
IMAGE_HEAD_CHECKPOINT_PATH = os.path.join(
    _BASE_DIR, "models", "trained", "phase9b", "image", "best_image_head.pth"
)

EXPECTED_IMAGE_MLP_SHA256 = (
    "702ada2d932499f3768e22f4bc47ffe3c97b545dd1f9a1eca5271f20ad58b39c"
)
IMAGE_MLP_CHECKPOINT_PATH = os.path.join(
    _BASE_DIR, "models", "trained", "phase13a", "image", "best_image_mlp.pth"
)
DEFAULT_IMAGE_HEAD_TYPE = "candidate"

EXPECTED_IMAGE_CANDIDATE_SHA256 = (
    "320059261e724bbf22a55ce1cafa9bbc3a20317e1a4d209c175946059910a88d"
)
IMAGE_CANDIDATE_CHECKPOINT_PATH = os.path.join(
    _BASE_DIR,
    "models",
    "experimental",
    "phase9c2",
    "vit_b16_top2_finetuned_candidate.pth",
)

EXPECTED_VIDEO_TEMPORAL_SHA256 = (
    "335287bdcd368ee81661bd6446b191a0b4c01d8ee3f3dd0d73823a651717aee6"
)
VIDEO_TEMPORAL_CHECKPOINT_PATH = os.path.join(
    _BASE_DIR, "models", "trained", "phase9b", "video", "best_video_temporal.pth"
)


class CheckpointError(Exception):
    """Base exception for checkpoint loading and verification failures."""
    pass


class CheckpointNotFoundError(CheckpointError, FileNotFoundError):
    """Raised when a required checkpoint file is missing from disk."""
    pass


class CheckpointIntegrityError(CheckpointError, ValueError):
    """Raised when checkpoint SHA-256 hash does not match expected cryptographic value."""
    pass


class CheckpointArchitectureError(CheckpointError, RuntimeError):
    """Raised when checkpoint tensor dimensions or keys do not match architecture."""
    pass


def compute_sha256(filepath: str) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


_image_pipeline_instance: Optional[ImageInferencePipeline] = None
_video_pipeline_instance: Optional[VideoInferencePipeline] = None

_image_lock = threading.Lock()
_video_lock = threading.Lock()


def get_image_pipeline(
    device: str = "cpu",
    checkpoint_path: Optional[str] = None,
    enforce_trained: bool = True,
    head_type: Optional[str] = None,
    temperature: Optional[float] = None,
) -> ImageInferencePipeline:
    """
    Retrieve or lazily initialize the singleton ImageInferencePipeline
    backed by the Phase 9C-2 fine-tuned ViT-B/16 classifier (Phase 21 default),
    or the Phase 13A nonlinear MLP classification head (rollback),
    with post-hoc temperature scaling calibration.
    
    Args:
        device: Execution device (default: 'cpu').
        checkpoint_path: Optional custom path to head checkpoint (defaults to canonical path).
        enforce_trained: If True (default), strictly verifies and loads the trained checkpoint.
                         Raises CheckpointError if verification or loading fails. Never falls back
                         silently to an untrained model or wrong head architecture.
        head_type: Optional classification head type: 'candidate', 'mlp', or 'linear'.
                   If omitted, defaults to the FALSIFYX_IMAGE_HEAD_TYPE environment variable
                   (or DEFAULT_IMAGE_HEAD_TYPE='candidate' if unset).
        temperature: Optional calibration temperature T. If None, resolves from configs/calibration.py.
        
    Returns:
        ImageInferencePipeline instance ready for evaluation.
        
    Raises:
        ValueError: If head_type or temperature is invalid.
        FileNotFoundError: If the official cached backbone checkpoint is missing.
        CheckpointNotFoundError: If the trained head checkpoint is missing.
        CheckpointIntegrityError: If the head checkpoint SHA-256 does not match.
        CheckpointArchitectureError: If head tensors do not match expected shapes or keys.
    """
    # Resolve head type
    if head_type is not None:
        if not isinstance(head_type, str):
            raise TypeError(f"head_type must be a str, got {type(head_type).__name__}")
        resolved_head_type = head_type.lower().strip()
    else:
        env_head_type = os.getenv("FALSIFYX_IMAGE_HEAD_TYPE", DEFAULT_IMAGE_HEAD_TYPE)
        resolved_head_type = env_head_type.lower().strip()

    if resolved_head_type not in ("linear", "mlp", "candidate"):
        raise ValueError(
            f"Unsupported image head_type: '{resolved_head_type}'. "
            f"Supported types are 'linear', 'mlp', and 'candidate'."
        )

    global _image_pipeline_instance
    if _image_pipeline_instance is not None:
        cached_head_type = getattr(_image_pipeline_instance.model, "head_type", "linear")
        cached_temp = getattr(_image_pipeline_instance, "temperature", 1.0)
        temp_match = (temperature is None) or (abs(cached_temp - temperature) < 1e-5)
        if cached_head_type == resolved_head_type and checkpoint_path is None and temp_match:
            return _image_pipeline_instance

    with _image_lock:
        # Double-check inside lock
        if _image_pipeline_instance is not None:
            cached_head_type = getattr(_image_pipeline_instance.model, "head_type", "linear")
            cached_temp = getattr(_image_pipeline_instance, "temperature", 1.0)
            temp_match = (temperature is None) or (abs(cached_temp - temperature) < 1e-5)
            if cached_head_type == resolved_head_type and checkpoint_path is None and temp_match:
                return _image_pipeline_instance

        # Step 1: Construct ViT-B/16 architecture
        if resolved_head_type == "candidate":
            # Complete candidate checkpoint contains all 156 backbone and head parameter entries.
            # Avoid redundant ImageNet weight loading; state_dict will be strictly loaded below.
            model = ViTImageClassifier(
                num_classes=NUM_CLASSES,
                weights=None,
                head_type="mlp",
            )
            model.head_type = "candidate"
        else:
            model = ViTImageClassifier(
                num_classes=NUM_CLASSES,
                weights=ViTImageClassifier.OFFICIAL_WEIGHTS_ENUM,
                head_type=resolved_head_type,
            )

        # Step 2: Resolve and verify trained classification head checkpoint
        if resolved_head_type == "linear":
            ckpt_path = checkpoint_path or IMAGE_HEAD_CHECKPOINT_PATH
            expected_sha = EXPECTED_IMAGE_HEAD_SHA256
        elif resolved_head_type == "mlp":
            ckpt_path = checkpoint_path or IMAGE_MLP_CHECKPOINT_PATH
            expected_sha = EXPECTED_IMAGE_MLP_SHA256
        elif resolved_head_type == "candidate":
            ckpt_path = checkpoint_path or IMAGE_CANDIDATE_CHECKPOINT_PATH
            expected_sha = EXPECTED_IMAGE_CANDIDATE_SHA256

        if enforce_trained:
            if not os.path.isfile(ckpt_path):
                raise CheckpointNotFoundError(
                    f"Trained image classification {resolved_head_type} checkpoint not found at: {ckpt_path}"
                )

            # Cryptographic hash verification (only for canonical paths)
            canonical_paths = (
                IMAGE_HEAD_CHECKPOINT_PATH,
                IMAGE_MLP_CHECKPOINT_PATH,
                IMAGE_CANDIDATE_CHECKPOINT_PATH,
            )
            if ckpt_path in canonical_paths:
                actual_sha = compute_sha256(ckpt_path)
                if actual_sha != expected_sha:
                    raise CheckpointIntegrityError(
                        f"Image {resolved_head_type} checkpoint SHA-256 mismatch!\n"
                        f"Expected: {expected_sha}\n"
                        f"Actual:   {actual_sha}"
                    )

            # Load checkpoint
            try:
                ckpt_data = torch.load(ckpt_path, map_location=device)
            except Exception as e:
                raise CheckpointArchitectureError(
                    f"Failed to load checkpoint file at {ckpt_path}: {e}"
                ) from e

            if resolved_head_type == "linear":
                # Verify and load linear head
                head_sd = ckpt_data.get("head_state_dict") if isinstance(ckpt_data, dict) else None
                model_sd = ckpt_data.get("model_state_dict") if isinstance(ckpt_data, dict) else None

                if head_sd is not None:
                    weight_key = "heads.head.weight"
                    bias_key = "heads.head.bias"
                    if weight_key not in head_sd or bias_key not in head_sd:
                        raise CheckpointArchitectureError(
                            f"Missing expected keys {weight_key}, {bias_key} in head_state_dict."
                        )
                    if tuple(head_sd[weight_key].shape) != (3, 768):
                        raise CheckpointArchitectureError(
                            f"Expected weight shape (3, 768), got {head_sd[weight_key].shape}."
                        )
                    if tuple(head_sd[bias_key].shape) != (3,):
                        raise CheckpointArchitectureError(
                            f"Expected bias shape (3,), got {head_sd[bias_key].shape}."
                        )
                    clean_head = {
                        "weight": head_sd[weight_key],
                        "bias": head_sd[bias_key],
                    }
                    model.vit.heads.head.load_state_dict(clean_head, strict=True)
                elif model_sd is not None:
                    weight_key = "head.weight"
                    bias_key = "head.bias"
                    if weight_key not in model_sd or bias_key not in model_sd:
                        raise CheckpointArchitectureError(
                            f"Missing expected keys {weight_key}, {bias_key} in model_state_dict."
                        )
                    if tuple(model_sd[weight_key].shape) != (3, 768):
                        raise CheckpointArchitectureError(
                            f"Expected weight shape (3, 768), got {model_sd[weight_key].shape}."
                        )
                    clean_head = {
                        "weight": model_sd[weight_key],
                        "bias": model_sd[bias_key],
                    }
                    model.vit.heads.head.load_state_dict(clean_head, strict=True)
                else:
                    raise CheckpointArchitectureError(
                        "Checkpoint does not contain head_state_dict or model_state_dict."
                    )

            elif resolved_head_type == "mlp":
                # Verify and load MLP head
                if not isinstance(ckpt_data, dict):
                    raise CheckpointArchitectureError(
                        f"Expected dictionary state_dict for MLP checkpoint, got {type(ckpt_data).__name__}."
                    )

                expected_mlp_specs = {
                    "net.0.weight": (256, 768),
                    "net.0.bias": (256,),
                    "net.1.weight": (256,),
                    "net.1.bias": (256,),
                    "net.4.weight": (3, 256),
                    "net.4.bias": (3,),
                }

                actual_keys = set(ckpt_data.keys())
                expected_keys = set(expected_mlp_specs.keys())

                missing_keys = expected_keys - actual_keys
                if missing_keys:
                    raise CheckpointArchitectureError(
                        f"Missing required MLP state_dict keys: {sorted(missing_keys)}"
                    )

                extra_keys = actual_keys - expected_keys
                if extra_keys:
                    raise CheckpointArchitectureError(
                        f"Unexpected keys in MLP state_dict: {sorted(extra_keys)}"
                    )

                for tensor_key, expected_shape in expected_mlp_specs.items():
                    actual_shape = tuple(ckpt_data[tensor_key].shape)
                    if actual_shape != expected_shape:
                        raise CheckpointArchitectureError(
                            f"Shape mismatch for MLP key '{tensor_key}': expected {expected_shape}, got {actual_shape}."
                        )

                # Strictly load into model.vit.heads.head
                model.vit.heads.head.load_state_dict(ckpt_data, strict=True)

            elif resolved_head_type == "candidate":
                # Verify and load complete candidate state_dict (all 156 keys)
                if not isinstance(ckpt_data, dict):
                    raise CheckpointArchitectureError(
                        f"Expected dictionary state_dict for candidate checkpoint, got {type(ckpt_data).__name__}."
                    )

                if len(ckpt_data) != 156:
                    raise CheckpointArchitectureError(
                        f"Expected candidate checkpoint to contain 156 parameter entries, got {len(ckpt_data)}."
                    )

                try:
                    load_res = model.load_state_dict(ckpt_data, strict=True)
                except Exception as e:
                    raise CheckpointArchitectureError(
                        f"Strict loading failed for candidate checkpoint: {e}"
                    ) from e

                if load_res.missing_keys or load_res.unexpected_keys:
                    raise CheckpointArchitectureError(
                        f"Candidate checkpoint state_dict keys do not strictly match architecture. "
                        f"Missing: {load_res.missing_keys}, Unexpected: {load_res.unexpected_keys}"
                    )

            # Freeze backbone and head parameters
            for param in model.parameters():
                param.requires_grad = False

            model.is_trained_for_detection = True
        else:
            model.is_trained_for_detection = False

        # Set model in evaluation mode
        model.eval()

        # Safely assign singleton instance only after full initialization succeeds
        new_instance = ImageInferencePipeline(
            model=model,
            device=device,
            temperature=temperature,
            head_type=resolved_head_type,
        )
        _image_pipeline_instance = new_instance

    return _image_pipeline_instance


def get_video_pipeline(
    device: str = "cpu",
    target_num_frames: int = 16,
    checkpoint_path: Optional[str] = None,
    enforce_trained: bool = True,
) -> VideoInferencePipeline:
    """
    Retrieve or lazily initialize the singleton VideoInferencePipeline
    backed by the official ImageNet-pretrained EfficientNet-B0 checkpoint
    and the Phase 9B trained 2-layer temporal GRU + classification head.
    
    Args:
        device: Execution device (default: 'cpu').
        target_num_frames: Uniform temporal frame sampling count (default: 16).
        checkpoint_path: Optional custom path to temporal checkpoint (defaults to Phase 9B).
        enforce_trained: If True (default), strictly verifies and loads the trained checkpoint.
                         Raises CheckpointError if verification or loading fails. Never falls back
                         silently to an untrained model.
        
    Returns:
        VideoInferencePipeline instance ready for evaluation.
        
    Raises:
        FileNotFoundError: If the official cached backbone checkpoint is missing.
        CheckpointNotFoundError: If the trained video checkpoint is missing.
        CheckpointIntegrityError: If the video checkpoint SHA-256 does not match.
        CheckpointArchitectureError: If GRU or head tensors do not match expected shapes.
    """
    global _video_pipeline_instance
    if _video_pipeline_instance is not None:
        return _video_pipeline_instance

    with _video_lock:
        if _video_pipeline_instance is None:
            # Step 1: Construct EfficientNet-B0 + GRU with official pretrained weights from local cache
            model = EfficientNetGRUVideoClassifier(
                num_classes=NUM_CLASSES,
                hidden_dim=256,
                num_gru_layers=2,
                weights=EfficientNetGRUVideoClassifier.OFFICIAL_WEIGHTS_ENUM,
            )

            # Step 2: Resolve and verify trained temporal & classifier checkpoint
            ckpt_path = checkpoint_path or VIDEO_TEMPORAL_CHECKPOINT_PATH
            if enforce_trained:
                if not os.path.isfile(ckpt_path):
                    raise CheckpointNotFoundError(
                        f"Trained video temporal checkpoint not found at: {ckpt_path}"
                    )

                # Cryptographic hash verification (only for canonical Phase 9B path)
                if ckpt_path == VIDEO_TEMPORAL_CHECKPOINT_PATH:
                    actual_sha = compute_sha256(ckpt_path)
                    if actual_sha != EXPECTED_VIDEO_TEMPORAL_SHA256:
                        raise CheckpointIntegrityError(
                            f"Video temporal checkpoint SHA-256 mismatch!\n"
                            f"Expected: {EXPECTED_VIDEO_TEMPORAL_SHA256}\n"
                            f"Actual:   {actual_sha}"
                        )

                # Load checkpoint
                ckpt_data = torch.load(ckpt_path, map_location=device)
                model_sd = ckpt_data.get("model_state_dict")
                if model_sd is None:
                    raise CheckpointArchitectureError(
                        "Video checkpoint does not contain 'model_state_dict'."
                    )

                # Verify expected tensor shapes
                expected_shapes = {
                    "gru.weight_ih_l0": (768, 1280),
                    "gru.weight_hh_l0": (768, 256),
                    "gru.bias_ih_l0": (768,),
                    "gru.bias_hh_l0": (768,),
                    "gru.weight_ih_l1": (768, 256),
                    "gru.weight_hh_l1": (768, 256),
                    "gru.bias_ih_l1": (768,),
                    "gru.bias_hh_l1": (768,),
                    "classifier.1.weight": (3, 256),
                    "classifier.1.bias": (3,),
                }
                for tensor_key, shape_tuple in expected_shapes.items():
                    if tensor_key not in model_sd:
                        raise CheckpointArchitectureError(
                            f"Missing required tensor '{tensor_key}' in video checkpoint."
                        )
                    if tuple(model_sd[tensor_key].shape) != shape_tuple:
                        raise CheckpointArchitectureError(
                            f"Shape mismatch for '{tensor_key}': expected {shape_tuple}, got {model_sd[tensor_key].shape}."
                        )

                # Strict loading into GRU and classification head submodules
                gru_sd = {
                    k.replace("gru.", ""): v
                    for k, v in model_sd.items()
                    if k.startswith("gru.")
                }
                cls_sd = {
                    k.replace("classifier.", ""): v
                    for k, v in model_sd.items()
                    if k.startswith("classifier.")
                }
                model.gru.load_state_dict(gru_sd, strict=True)
                model.classifier.load_state_dict(cls_sd, strict=True)

                # Freeze spatial backbone parameters
                for param in model.spatial_extractor.parameters():
                    param.requires_grad = False
                for param in model.gru.parameters():
                    param.requires_grad = False
                for param in model.classifier.parameters():
                    param.requires_grad = False

                model.is_trained_for_detection = True
            else:
                model.is_trained_for_detection = False

            # Set model in evaluation mode
            model.eval()

            _video_pipeline_instance = VideoInferencePipeline(
                model=model,
                device=device,
                target_num_frames=target_num_frames,
            )
    return _video_pipeline_instance


def reset_pipelines() -> None:
    """Reset the singleton pipeline instances (useful for testing)."""
    global _image_pipeline_instance, _video_pipeline_instance
    with _image_lock:
        _image_pipeline_instance = None
    with _video_lock:
        _video_pipeline_instance = None


