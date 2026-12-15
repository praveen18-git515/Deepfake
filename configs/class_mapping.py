"""
Shared Three-Class Taxonomy Configuration for FalsifyX.

Provides unified class mappings for both image and video deepfake detection models:
- Class 0: Real (Authentic, original images and videos)
- Class 1: AI-generated (Media generated using artificial intelligence)
- Class 2: Manipulated (Authentic media edited, tampered with, spliced, or face-swapped)
"""

from typing import Dict, List, Tuple

# Exact class ID to semantic label mapping
CLASS_MAPPING: Dict[int, str] = {
    0: "Real",
    1: "AI-generated",
    2: "Manipulated",
}

# Ordered list of class labels
CLASS_NAMES: List[str] = [
    CLASS_MAPPING[0],
    CLASS_MAPPING[1],
    CLASS_MAPPING[2],
]

# Total number of output classes for both models
NUM_CLASSES: int = len(CLASS_MAPPING)  # Exactly 3

# Reverse mapping: semantic label to class ID
LABEL_TO_ID: Dict[str, int] = {name: idx for idx, name in CLASS_MAPPING.items()}


def get_class_name(class_id: int) -> str:
    """Return semantic class name for a given class ID."""
    if class_id not in CLASS_MAPPING:
        raise ValueError(
            f"Invalid class ID: {class_id}. Expected one of {list(CLASS_MAPPING.keys())} "
            f"({CLASS_NAMES})"
        )
    return CLASS_MAPPING[class_id]


def get_class_id(class_name: str) -> int:
    """Return integer class ID for a given semantic class name."""
    if class_name not in LABEL_TO_ID:
        raise ValueError(
            f"Invalid class name: '{class_name}'. Expected one of {CLASS_NAMES}"
        )
    return LABEL_TO_ID[class_name]


def validate_three_class_logits_shape(logits_shape: Tuple[int, ...]) -> None:
    """
    Validate that an output tensor has exactly NUM_CLASSES (3) in its last dimension.
    
    Args:
        logits_shape: Shape tuple of the model output tensor.
    """
    if len(logits_shape) != 2:
        raise ValueError(
            f"Expected 2D logits tensor [batch_size, num_classes], got shape {logits_shape}"
        )
    if logits_shape[1] != NUM_CLASSES:
        raise ValueError(
            f"Expected last dimension to be {NUM_CLASSES} (Real, AI-generated, Manipulated), "
            f"got {logits_shape[1]}"
        )

