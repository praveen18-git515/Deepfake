"""
Calibration Configuration and Validation Module for FalsifyX.

Provides centralized management for post-processing confidence calibration parameters,
specifically temperature scaling for the three-class deepfake detection heads.

Approved Configuration (Phase 21 Production Promotion):
- Image Fine-Tuned ViT-B/16 Candidate (Phase 21 Default): T = 2.5969 (Fitted on validation split, 0 test contamination)
- Image Nonlinear MLP Head (Phase 13A Rollback): T = 1.7981 (Fitted on OmniFake-SET validation split)
- Image Linear Head (Phase 9B Rollback): T = 1.0000 (Strict uncalibrated baseline)
- Video Temporal Head: T = 1.0000 (Strictly uncalibrated)
"""

from typing import Any, Dict, Optional, Union
import math
import os

# Approved canonical calibration temperatures
DEFAULT_IMAGE_MLP_TEMPERATURE: float = 1.7981
DEFAULT_IMAGE_LINEAR_TEMPERATURE: float = 1.0
DEFAULT_IMAGE_CANDIDATE_TEMPERATURE: float = 2.5969
DEFAULT_VIDEO_TEMPERATURE: float = 1.0

# Supported image heads
SUPPORTED_IMAGE_HEADS = ("mlp", "linear", "candidate")


def validate_temperature(temperature: Any) -> float:
    """
    Validate that a temperature value is a finite, strictly positive floating-point number.
    
    Args:
        temperature: Candidate temperature value (must be float or int).
        
    Returns:
        float: Validated temperature value.
        
    Raises:
        TypeError: If temperature is not numeric or is boolean.
        ValueError: If temperature is not finite or is <= 0.
    """
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError(
            f"Temperature must be a finite float or int, got {type(temperature).__name__}: {temperature!r}"
        )

    t_val = float(temperature)

    if math.isnan(t_val) or math.isinf(t_val):
        raise ValueError(f"Temperature must be a finite real number, got: {temperature}")

    if t_val <= 0.0:
        raise ValueError(
            f"Temperature must be strictly positive (T > 0), got: {temperature}. "
            f"Non-positive temperatures invert or divide-by-zero the logit ranking."
        )

    return t_val


def is_calibration_enabled() -> bool:
    """
    Check whether post-processing confidence calibration is globally enabled.
    Can be disabled for instant rollback by setting FALSIFYX_CALIBRATION_ENABLED=false/0/off.
    """
    env_val = os.getenv("FALSIFYX_CALIBRATION_ENABLED", "true").strip().lower()
    return env_val not in ("false", "0", "no", "off", "disable", "disabled")


def get_image_temperature(head_type: str = "mlp") -> float:
    """
    Retrieve the active calibration temperature for the requested image classification head.
    
    Args:
        head_type: Classification head identifier ('mlp' or 'linear').
        
    Returns:
        float: Validated calibration temperature T.
        
    Rules:
        - If calibration is globally disabled via FALSIFYX_CALIBRATION_ENABLED=false, returns 1.0.
        - For 'linear' rollback head, strictly returns 1.0 (uncalibrated rollback protection).
        - For 'mlp' head, checks environment variable FALSIFYX_IMAGE_MLP_TEMPERATURE,
          falling back to approved canonical value DEFAULT_IMAGE_MLP_TEMPERATURE (1.7981).
    """
    if not isinstance(head_type, str):
        raise TypeError(f"head_type must be a str, got {type(head_type).__name__}")

    normalized_head = head_type.strip().lower()
    if normalized_head not in SUPPORTED_IMAGE_HEADS:
        raise ValueError(
            f"Unsupported image head type '{head_type}'. Supported types: {SUPPORTED_IMAGE_HEADS}"
        )

    # Rollback switch check
    if not is_calibration_enabled():
        return 1.0

    # Linear rollback head must remain strictly uncalibrated (T = 1.0)
    if normalized_head == "linear":
        return DEFAULT_IMAGE_LINEAR_TEMPERATURE

    # Experimental candidate head: check environment override or return approved constant
    if normalized_head == "candidate":
        env_temp = os.getenv("FALSIFYX_IMAGE_CANDIDATE_TEMPERATURE")
        if env_temp is not None and env_temp.strip() != "":
            try:
                return validate_temperature(float(env_temp.strip()))
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Invalid FALSIFYX_IMAGE_CANDIDATE_TEMPERATURE environment value '{env_temp}': {e}"
                ) from e
        return DEFAULT_IMAGE_CANDIDATE_TEMPERATURE

    # Active MLP head: check environment override or return approved constant
    env_temp = os.getenv("FALSIFYX_IMAGE_MLP_TEMPERATURE")
    if env_temp is not None and env_temp.strip() != "":
        try:
            return validate_temperature(float(env_temp.strip()))
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"Invalid FALSIFYX_IMAGE_MLP_TEMPERATURE environment value '{env_temp}': {e}"
            ) from e

    return DEFAULT_IMAGE_MLP_TEMPERATURE


def get_video_temperature() -> float:
    """
    Retrieve the active calibration temperature for video deepfake detection.
    Strictly returns 1.0 per Requirement 9B Section 6 rules.
    """
    return DEFAULT_VIDEO_TEMPERATURE


def get_calibration_provenance(
    modality: str,
    head_type: str,
    temperature: float,
) -> Dict[str, Any]:
    """
    Return structured calibration provenance metadata for API and history payloads.
    """
    if head_type == "candidate":
        is_cal = abs(temperature - 1.0) > 1e-5
        method = "temperature_scaling" if is_cal else "uncalibrated"
        label = "Calibrated Confidence" if is_cal else "Candidate model confidence (uncalibrated)"
        return {
            "calibration_method": method,
            "temperature": round(temperature, 4),
            "confidence_label": label,
            "is_calibrated": is_cal,
            "head_type": "candidate",
            "modality": modality,
            "disclaimer": (
                "Confidence is a temperature-scaled model probability based on validation calibration. "
                "It is not a guarantee that the prediction is correct."
                if is_cal else
                "FalsifyX provides machine-learning predictions for research and educational purposes. "
                "Candidate model confidence scores are uncalibrated (Phase 9C-2 experimental fine-tuning)."
            ),
            "model_architecture": "ViT-B/16 + ImageMLPClassifier",
            "candidate_phase": "Phase 9C-2",
            "checkpoint_path": "models/experimental/phase9c2/vit_b16_top2_finetuned_candidate.pth",
            "checkpoint_sha256": "320059261e724bbf22a55ce1cafa9bbc3a20317e1a4d209c175946059910a88d",
            "model_variant": "candidate",
            "calibration_status": "calibrated" if is_cal else "uncalibrated",
        }

    is_cal = abs(temperature - 1.0) > 1e-5
    method = "temperature_scaling" if is_cal else "uncalibrated"
    label = "Calibrated Confidence" if is_cal else "Model confidence (uncalibrated)"
    
    if is_cal:
        disclaimer = (
            "Confidence is a temperature-scaled model probability based on validation calibration. "
            "It is not a guarantee that the prediction is correct."
        )
    else:
        disclaimer = (
            "FalsifyX provides machine-learning predictions for research and educational purposes. "
            "Model confidence scores are uncalibrated, and results may vary across datasets, generators and platforms."
        )

    return {
        "calibration_method": method,
        "temperature": round(temperature, 4),
        "confidence_label": label,
        "is_calibrated": is_cal,
        "head_type": head_type,
        "modality": modality,
        "disclaimer": disclaimer,
    }

