"""
Detection package for FalsifyX deepfake detection pipelines.
"""

from detection.cross_verification import ImageCrossVerifier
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
from detection.pipeline_manager import (
    get_image_pipeline,
    get_video_pipeline,
    reset_pipelines,
)

__all__ = [
    "ImageCrossVerifier",
    "ImageInferencePipeline",
    "ImageInferenceError",
    "InvalidImageInputError",
    "ImageReadError",
    "VideoInferencePipeline",
    "VideoInferenceError",
    "InvalidVideoInputError",
    "VideoReadError",
    "get_image_pipeline",
    "get_video_pipeline",
    "reset_pipelines",
]

