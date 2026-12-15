"""
Reusable Video Inference Pipeline for FalsifyX.

Provides robust, memory-safe inference for the two-stage video deepfake
detection architecture (EfficientNet-B0 spatial extractor + GRU temporal model).

Features:
- Validates video container readability, codec compatibility, and frame streams.
- Implements documented uniform temporal sampling across video duration.
- Streams frames sequentially into PIL RGB and EfficientNet preprocessing transforms
  without buffering uncompressed video in RAM.
- Executes inference in torch.inference_mode() with model.eval().
- Returns structured output with sampled frame counts, feature sequence shapes,
  raw logits, softmax probabilities, and execution duration.
- Explicitly flags untrained GRU and classification heads as experimental.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import os
import time

import cv2
import numpy as np
import torch
from PIL import Image

from configs.class_mapping import (
    CLASS_MAPPING,
    CLASS_NAMES,
    NUM_CLASSES,
    get_class_name,
)
from training.video.video_model import EfficientNetGRUVideoClassifier


class VideoInferenceError(Exception):
    """Base exception for video inference failures."""
    pass


class InvalidVideoInputError(VideoInferenceError, ValueError):
    """Raised when the video path, container, or input format is invalid."""
    pass


class VideoReadError(VideoInferenceError, IOError):
    """Raised when video frames cannot be read or decoded."""
    pass


class VideoInferencePipeline:
    """
    Inference pipeline for three-class video deepfake detection using
    EfficientNet-B0 spatial feature extraction and GRU temporal sequence modeling.
    
    Attributes:
        model (EfficientNetGRUVideoClassifier): The underlying video classifier.
        device (torch.device): Execution device (CPU or CUDA).
        transforms (torchvision.transforms.Compose): Preprocessing transformation pipeline.
        target_num_frames (int): Number of temporal frames sampled per video (default: 16).
    """

    DEFAULT_TARGET_FRAMES = 16

    def __init__(
        self,
        model: Optional[EfficientNetGRUVideoClassifier] = None,
        device: Optional[Union[str, torch.device]] = None,
        target_num_frames: int = DEFAULT_TARGET_FRAMES,
        custom_transforms: Optional[Any] = None,
    ) -> None:
        """
        Initialize the Video Inference Pipeline.
        
        Args:
            model: Optional EfficientNetGRUVideoClassifier instance. If None, instantiates
                   a default EfficientNetGRUVideoClassifier(weights=None) in evaluation mode.
            device: Execution device ('cpu', 'cuda', etc.). Defaults to CPU.
            target_num_frames: Desired sequence length T (default: 16).
            custom_transforms: Optional torchvision transform pipeline. If None, uses
                              EfficientNetGRUVideoClassifier.get_default_transforms().
        """
        if target_num_frames < 1:
            raise ValueError(f"target_num_frames must be at least 1, got {target_num_frames}")
        self.target_num_frames = target_num_frames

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
            self.model = EfficientNetGRUVideoClassifier(
                num_classes=NUM_CLASSES,
                hidden_dim=256,
                num_gru_layers=2,
            )
        elif isinstance(model, EfficientNetGRUVideoClassifier):
            self.model = model
        else:
            raise TypeError(
                f"Expected EfficientNetGRUVideoClassifier instance, got {type(model).__name__}"
            )

        # Move to target device and lock in evaluation mode
        self.model.to(self.device)
        self.model.eval()

        # Set preprocessing transform pipeline
        if custom_transforms is not None:
            self.transforms = custom_transforms
        else:
            self.transforms = EfficientNetGRUVideoClassifier.get_default_transforms()

    def predict(
        self,
        video_input: Union[str, Path],
    ) -> Dict[str, Any]:
        """
        Execute three-class deepfake detection inference on a video file.
        
        Args:
            video_input: File path (str or Path) to the target video.
            
        Returns:
            Dict[str, Any] containing:
                - status: 'success'
                - num_sampled_frames: int (actual frames processed, T)
                - feature_sequence_shape: List[int] ([1, T, 1280])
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
        # Step 1: Validate video path
        path_str = self._validate_video_path(video_input)

        # Step 2: Stream and extract uniformly sampled frames
        # Result shape: [T, 3, 224, 224]
        frame_tensors = self._extract_sampled_frames(path_str)
        actual_num_frames = frame_tensors.shape[0]

        # Step 3: Add batch dimension -> [1, T, 3, 224, 224]
        video_batch = frame_tensors.unsqueeze(0).to(self.device)

        # Step 4: Execute forward pass under inference_mode
        start_time = time.perf_counter()
        with torch.inference_mode():
            # logits: [1, 3]
            logits = self.model(video_batch)
            probabilities = torch.softmax(logits, dim=1)
        duration_ms = (time.perf_counter() - start_time) * 1000.0

        # Step 5: Format structured output
        logits_list = logits[0].detach().cpu().tolist()
        probs_list = probabilities[0].detach().cpu().tolist()
        pred_class_id = int(torch.argmax(probabilities, dim=1).item())
        pred_class_label = get_class_name(pred_class_id)
        confidence = probs_list[pred_class_id]

        is_trained = getattr(self.model, "is_trained_for_detection", False)

        return {
            "status": "success",
            "num_sampled_frames": actual_num_frames,
            "feature_sequence_shape": [1, actual_num_frames, self.model.feature_dim],
            "predicted_class_id": pred_class_id,
            "predicted_class_label": pred_class_label,
            "raw_logits": logits_list,
            "probabilities": probs_list,
            "confidence": round(confidence, 6),
            "inference_duration_ms": round(duration_ms, 3),
            "device": str(self.device),
            "is_model_trained": is_trained,
            "experimental_warning": (
                "CRITICAL NOTICE: The EfficientNet-B0 + GRU video model temporal layers and classification "
                "head have NOT been fine-tuned on video deepfake data. Output logits reflect untrained/random "
                "recurrent weights and MUST NOT be interpreted as verified video detection results."
                if not is_trained else ""
            ),
        }

    def extract_features(
        self,
        video_input: Union[str, Path],
    ) -> Dict[str, Any]:
        """
        Extract the spatial frame features [T, 1280] and final temporal representation [1, 256]
        from a video file without evaluating classification logits.
        
        Args:
            video_input: File path to video.
            
        Returns:
            Dict[str, Any] containing spatial and temporal feature representations and statistics.
        """
        path_str = self._validate_video_path(video_input)
        frame_tensors = self._extract_sampled_frames(path_str)
        actual_num_frames = frame_tensors.shape[0]
        video_batch = frame_tensors.unsqueeze(0).to(self.device)

        start_time = time.perf_counter()
        with torch.inference_mode():
            sequence_features = self.model.extract_sequence_features(video_batch)
            temporal_feature = self.model.extract_temporal_features(video_batch)
        duration_ms = (time.perf_counter() - start_time) * 1000.0

        is_valid = bool(
            torch.isfinite(sequence_features).all().item() and 
            torch.isfinite(temporal_feature).all().item()
        )

        return {
            "status": "success",
            "num_sampled_frames": actual_num_frames,
            "spatial_sequence_shape": list(sequence_features.shape),
            "temporal_feature_shape": list(temporal_feature.shape),
            "spatial_sequence_tensor": sequence_features[0].detach().cpu(),
            "temporal_feature_tensor": temporal_feature.detach().cpu(),
            "temporal_features": temporal_feature[0].detach().cpu().tolist(),
            "extraction_duration_ms": round(duration_ms, 3),
            "numerical_validity": is_valid,
            "device": str(self.device),
        }

    def _validate_video_path(self, video_input: Union[str, Path]) -> str:
        """Validate that video input exists, is a file, and is non-empty."""
        if video_input is None:
            raise InvalidVideoInputError("Video input path cannot be None.")
            
        if not isinstance(video_input, (str, Path)):
            raise InvalidVideoInputError(
                f"Expected str or Path for video_input, got {type(video_input).__name__}"
            )

        path_str = str(video_input)
        if not os.path.exists(path_str):
            raise FileNotFoundError(f"Video file does not exist: {path_str}")
        if not os.path.isfile(path_str):
            raise InvalidVideoInputError(f"Path is not a regular file: {path_str}")
        if os.path.getsize(path_str) == 0:
            raise VideoReadError(f"Video file is empty (0 bytes): {path_str}")

        return path_str

    def _extract_sampled_frames(self, video_path: str) -> torch.Tensor:
        """
        Stream uniformly sampled frames across the video duration using OpenCV.
        
        Sampling Strategy:
        - Query total frame count from container metadata.
        - Select target_num_frames indices evenly spaced from frame 0 to total_frames - 1.
        - Read and convert each frame individually (BGR -> RGB -> PIL -> Preprocessed Tensor).
        - Discard uncompressed frame buffers immediately to maintain low memory footprint.
        
        Returns:
            torch.Tensor: Preprocessed frame sequence tensor of shape [T, 3, 224, 224].
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise VideoReadError(
                f"OpenCV failed to open video container: {video_path}. "
                f"Check codec compatibility or file integrity."
            )

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Determine target indices
            if total_frames > 0:
                num_samples = min(total_frames, self.target_num_frames)
                sampled_indices = np.linspace(0, total_frames - 1, num=num_samples, dtype=int).tolist()
            else:
                # Fallback for streams/containers where CAP_PROP_FRAME_COUNT is unavailable
                sampled_indices = None

            processed_tensors: List[torch.Tensor] = []
            
            if sampled_indices is not None:
                # Direct seek-based reading
                for frame_idx in sampled_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        continue
                    # Convert BGR -> RGB
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # Convert to PIL Image
                    pil_img = Image.fromarray(rgb_frame)
                    # Apply official EfficientNet transforms [3, 224, 224]
                    tensor_frame = self.transforms(pil_img)
                    processed_tensors.append(tensor_frame)
                    del frame, rgb_frame, pil_img
            else:
                # Sequential read fallback
                current_idx = 0
                while len(processed_tensors) < self.target_num_frames:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb_frame)
                    tensor_frame = self.transforms(pil_img)
                    processed_tensors.append(tensor_frame)
                    del frame, rgb_frame, pil_img
                    current_idx += 1

            if len(processed_tensors) == 0:
                raise VideoReadError(
                    f"No valid frames could be decoded from video: {video_path}"
                )

            # Stack into sequence tensor [T, 3, 224, 224]
            return torch.stack(processed_tensors, dim=0)

        finally:
            cap.release()

