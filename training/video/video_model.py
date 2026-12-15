"""
EfficientNet-B0 + GRU Three-Class Video Classifier for FalsifyX.

Architectural Specification:
- Stage 1: Spatial Feature Extraction (EfficientNet-B0).
    - Extracts frame-level spatial representations.
    - Feature dimension: 1280 (from EfficientNet-B0 convolutional features + AdaptiveAvgPool2d).
- Stage 2: Temporal Sequence Modeling (GRU).
    - Processes ordered sequence of frame feature vectors.
    - Input dimension: 1280.
    - Hidden dimension: 256.
    - Number of recurrent layers: 2.
    - Layout: batch_first=True.
- Stage 3: Classification Head.
    - Linear(in_features=256, out_features=3).
    - Maps the final temporal hidden state to 3 output logits:
        - Index 0: Real
        - Index 1: AI-generated
        - Index 2: Manipulated
- Input shape: [Batch, Time_steps, 3, Height, Width] (configurable T frames).
- Output: Raw logits with shape [Batch, 3].
- Softmax is NOT applied internally; raw unnormalized logits are returned for
  standard cross-entropy loss computation and numerical stability.
"""

from typing import Dict, Optional, Union
import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

from configs.class_mapping import NUM_CLASSES


class EfficientNetGRUVideoClassifier(nn.Module):
    """
    Two-stage deep learning architecture for video deepfake detection.
    Combines EfficientNet-B0 spatial frame extraction with a multi-layer GRU.
    
    Attributes:
        num_classes (int): Number of target classes (default: 3).
        feature_dim (int): Spatial feature dimension extracted by EfficientNet-B0 (1280).
        hidden_dim (int): Hidden state dimension of the GRU (default: 256).
        num_gru_layers (int): Number of stacked GRU layers (default: 2).
        freeze_backbone (bool): Whether the EfficientNet-B0 feature extractor is frozen.
        is_backbone_pretrained (bool): Whether pretrained backbone weights were loaded.
        is_temporal_pretrained (bool): Whether temporal GRU model is pretrained (always False).
    """

    OFFICIAL_WEIGHTS_ENUM = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    CHECKPOINT_FILENAME = "efficientnet_b0_rwightman-7f5810bc.pth"

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        hidden_dim: int = 256,
        num_gru_layers: int = 2,
        gru_dropout: float = 0.2,
        classifier_dropout: float = 0.2,
        freeze_backbone: bool = False,
        weights: Optional[Union[models.EfficientNet_B0_Weights, str]] = None,
        weights_path: Optional[str] = None,
    ) -> None:
        """
        Initialize the EfficientNet-B0 + GRU video classifier.
        
        Args:
            num_classes: Number of output classes (default: 3).
            hidden_dim: Hidden representation dimension of the GRU (default: 256).
            num_gru_layers: Number of stacked GRU layers (default: 2).
            gru_dropout: Dropout probability applied between GRU layers (only active if num_gru_layers > 1).
            classifier_dropout: Dropout probability applied before the linear classification head.
            freeze_backbone: If True, freezes all parameters in the EfficientNet-B0 spatial
                             extractor (requires_grad=False). Default is False (trainable backbone).
            weights: Optional TorchVision weight enum or string (e.g. EfficientNet_B0_Weights.IMAGENET1K_V1).
                     Requires local cached checkpoint file per Phase 4 zero-download rules.
            weights_path: Optional path to an explicit local .pth checkpoint file.
        """
        super().__init__()
        
        if num_classes < 2:
            raise ValueError(
                f"num_classes must be at least 2, got {num_classes}. "
                f"FalsifyX requires exactly {NUM_CLASSES} classes."
            )
            
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
            
        if num_gru_layers < 1:
            raise ValueError(f"num_gru_layers must be at least 1, got {num_gru_layers}")

        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.num_gru_layers = num_gru_layers
        self.freeze_backbone = freeze_backbone
        self.is_backbone_pretrained = False
        self.is_temporal_pretrained = False  # GRU and classifier head are never ImageNet-pretrained
        
        # Resolve backbone weights
        if weights_path is not None:
            if not os.path.isfile(weights_path):
                raise FileNotFoundError(
                    f"Specified pretrained EfficientNet-B0 weights file not found: {weights_path}"
                )
            effnet = models.efficientnet_b0(weights=None)
            state_dict = torch.load(weights_path, map_location="cpu")
            # Load state dict into effnet
            effnet.load_state_dict(state_dict, strict=False)
            self.is_backbone_pretrained = True
        elif weights is not None:
            expected_cache_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
            expected_cache_file = os.path.join(expected_cache_dir, self.CHECKPOINT_FILENAME)
            
            if os.path.isfile(expected_cache_file):
                effnet = models.efficientnet_b0(weights=weights)
                self.is_backbone_pretrained = True
            else:
                raise FileNotFoundError(
                    f"Pretrained EfficientNet-B0 checkpoint ('{self.CHECKPOINT_FILENAME}') is not cached locally at "
                    f"'{expected_cache_file}'. Automatic downloading without explicit user authorization is blocked "
                    f"per Phase 4 operating rules. To use pretrained weights, provide a cached weights_path or "
                    f"obtain explicit download authorization."
                )
        else:
            effnet = models.efficientnet_b0(weights=None)
            self.is_backbone_pretrained = False
        
        # Determine spatial feature dimension from the installed EfficientNet architecture
        if not hasattr(effnet, "classifier") or len(effnet.classifier) < 2:
            raise AttributeError("Installed EfficientNet-B0 does not have expected classifier structure.")
            
        self.feature_dim = effnet.classifier[1].in_features  # 1280
        
        # Spatial feature extractor: convolutional stages + adaptive average pooling
        self.spatial_extractor = nn.Sequential(
            effnet.features,
            effnet.avgpool,
            nn.Flatten(start_dim=1),
        )
        
        # Optionally freeze the spatial extractor
        if self.freeze_backbone:
            for param in self.spatial_extractor.parameters():
                param.requires_grad = False
                
        # Stage 2: Temporal sequence learning via GRU (freshly initialized, not pretrained)
        self.gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_gru_layers,
            batch_first=True,
            dropout=gru_dropout if self.num_gru_layers > 1 else 0.0,
        )
        
        # Stage 3: Three-class classification head (freshly initialized, not pretrained)
        # Note: Original effnet.classifier (Linear(1280, 1000)) is discarded
        self.classifier = nn.Sequential(
            nn.Dropout(p=classifier_dropout),
            nn.Linear(in_features=self.hidden_dim, out_features=self.num_classes, bias=True),
        )

    @staticmethod
    def get_default_transforms() -> transforms.Compose:
        """
        Return the official TorchVision EfficientNet_B0_Weights.IMAGENET1K_V1 preprocessing transforms.
        
        Pipeline:
        - Resize to 256 using bicubic interpolation
        - CenterCrop to 224x224
        - ToTensor: converts PIL image [0, 255] to float tensor [0.0, 1.0]
        - Normalize using ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]
        """
        return transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def extract_sequence_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the ordered sequence of spatial frame feature vectors from the video.
        
        Args:
            x (torch.Tensor): Video sequence tensor of shape [B, T, 3, H, W].
            
        Returns:
            torch.Tensor: Spatial sequence features of shape [B, T, 1280].
        """
        self._validate_input(x)
        b, t, c, h, w = x.shape
        flat_frames = x.view(b * t, c, h, w)
        spatial_features = self.spatial_extractor(flat_frames)
        return spatial_features.view(b, t, self.feature_dim)

    def extract_temporal_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the 256-dimensional final GRU temporal hidden state prior to the classification head.
        
        Args:
            x (torch.Tensor): Video sequence tensor of shape [B, T, 3, H, W].
            
        Returns:
            torch.Tensor: Temporal representation of shape [B, 256].
        """
        sequence_features = self.extract_sequence_features(x)
        gru_out, _ = self.gru(sequence_features)
        return gru_out[:, -1, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Execute forward pass on a batch of video sequence tensors.
        
        Args:
            x (torch.Tensor): Video sequence tensor of shape [B, T, 3, H, W],
                              where B = batch size, T = number of frames,
                              3 = RGB channels, H = height, W = width.
                              
        Returns:
            torch.Tensor: Unnormalized raw logits of shape [B, num_classes].
        """
        self._validate_input(x)
        
        b, t, c, h, w = x.shape
        
        # Reshape frames into a single flat batch [B * T, C, H, W] to run spatial extractor
        flat_frames = x.view(b * t, c, h, w)
        
        # Extract spatial features: [B * T, feature_dim (1280)]
        spatial_features = self.spatial_extractor(flat_frames)
        
        # Reshape into temporal sequence: [B, T, 1280]
        sequence_features = spatial_features.view(b, t, self.feature_dim)
        
        # Process temporal sequence through GRU
        # gru_out shape: [B, T, hidden_dim]
        gru_out, _ = self.gru(sequence_features)
        
        # Aggregate temporal information: take the output of the final time step
        # final_temporal_state shape: [B, hidden_dim]
        final_temporal_state = gru_out[:, -1, :]
        
        # Compute final classification logits: [B, num_classes]
        logits = self.classifier(final_temporal_state)
        
        return logits

    def _validate_input(self, x: torch.Tensor) -> None:
        """
        Validate video tensor dimensionality, channel count, and sequence length.
        
        Args:
            x: Input video tensor to validate.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(x).__name__}")
            
        if x.ndim != 5:
            raise ValueError(
                f"EfficientNetGRUVideoClassifier expects a 5D tensor [Batch, Time_steps, Channels, Height, Width], "
                f"got {x.ndim}D tensor with shape {list(x.shape)}"
            )
            
        b, t, c, h, w = x.shape
        
        if b <= 0:
            raise ValueError(f"Batch size must be greater than 0, got {b}")
            
        if t <= 0:
            raise ValueError(f"Video sequence length T must be at least 1, got {t}")
            
        if c != 3:
            raise ValueError(f"Expected 3 image channels (RGB), got {c} channels")
            
        if h < 32 or w < 32:
            raise ValueError(
                f"Video spatial resolution must be at least 32x32, got {h}x{w}"
            )

    def set_backbone_trainable(self, trainable: bool) -> None:
        """
        Dynamically toggle the trainable state of the EfficientNet-B0 spatial backbone.
        
        Args:
            trainable (bool): True to enable gradients; False to freeze backbone weights.
        """
        self.freeze_backbone = not trainable
        for param in self.spatial_extractor.parameters():
            param.requires_grad = trainable

    def get_num_parameters(self) -> Dict[str, int]:
        """
        Return the parameter counts for the complete model.
        
        Returns:
            dict: Total, trainable, and frozen parameter counts.
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        
        spatial_total = sum(p.numel() for p in self.spatial_extractor.parameters())
        spatial_trainable = sum(p.numel() for p in self.spatial_extractor.parameters() if p.requires_grad)
        
        gru_total = sum(p.numel() for p in self.gru.parameters())
        classifier_total = sum(p.numel() for p in self.classifier.parameters())
        
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "frozen_parameters": frozen,
            "spatial_extractor_parameters": spatial_total,
            "spatial_extractor_trainable": spatial_trainable,
            "gru_parameters": gru_total,
            "classifier_parameters": classifier_total,
        }

