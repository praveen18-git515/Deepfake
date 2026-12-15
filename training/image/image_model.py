"""
Vision Transformer (ViT-B/16) Three-Class Image Classifier for FalsifyX.

Architectural Specification:
- Backbone: TorchVision Vision Transformer Base Patch 16 (ViT-B/16).
- Input dimensions: [Batch, 3, 224, 224] (RGB images, 224x224 pixels).
- Feature dimension (hidden dimension): 768.
- Classification head: Linear(in_features=768, out_features=3).
- Output: Raw logits with shape [Batch, 3], mapping to:
    - Index 0: Real
    - Index 1: AI-generated
    - Index 2: Manipulated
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


class ImageMLPClassifier(nn.Module):
    """
    Nonlinear MLP classification head for ViT-B/16 768-dimensional features.

    Architectural Specification:
    - Input dimension: 768 (frozen ViT-B/16 CLS token representation).
    - Hidden dimension: 256.
    - Output classes: 3 (Real, AI-generated, Manipulated).
    - Layers:
        1. Linear(in_features=768, out_features=256, bias=True)
        2. LayerNorm(normalized_shape=(256,), eps=1e-05, elementwise_affine=True)
        3. GELU()
        4. Dropout(p=0.30)
        5. Linear(in_features=256, out_features=3, bias=True)
    - Total parameters: 198,147.
    """

    def __init__(
        self,
        in_features: int = 768,
        hidden_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout_p = dropout
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim, bias=True),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute forward pass through MLP head."""
        return self.net(x)


class ViTImageClassifier(nn.Module):
    """
    Vision Transformer (ViT-B/16) image classifier with a 3-class classification head.
    
    Attributes:
        num_classes (int): Number of target classes (default 3: Real, AI-generated, Manipulated).
        in_features (int): Dimensionality of the ViT backbone representation (768).
        vit (nn.Module): Underlying TorchVision ViT-B/16 model.
        is_pretrained (bool): Whether pretrained backbone weights were loaded.
        head_type (str): Classification head type ('linear' or 'mlp').
    """

    OFFICIAL_WEIGHTS_ENUM = models.ViT_B_16_Weights.IMAGENET1K_V1
    CHECKPOINT_FILENAME = "vit_b_16-c867db91.pth"

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.0,
        weights: Optional[Union[models.ViT_B_16_Weights, str]] = None,
        weights_path: Optional[str] = None,
        head_type: str = "linear",
    ) -> None:
        """
        Initialize the ViT-B/16 image classifier.
        
        Args:
            num_classes: Number of output classes (default: 3).
            dropout: Dropout probability applied inside the ViT transformer blocks.
            weights: Optional TorchVision weight enum or string (e.g. ViT_B_16_Weights.IMAGENET1K_V1).
                     Requires local cached checkpoint file per Phase 4 zero-download rules.
            weights_path: Optional path to an explicit local .pth checkpoint file.
            head_type: Classification head architecture type: 'linear' (default, 2,307 params)
                       or 'mlp' (Phase 12C nonlinear MLP, 198,147 params).
        """
        super().__init__()
        
        if num_classes < 2:
            raise ValueError(
                f"num_classes must be at least 2, got {num_classes}. "
                f"FalsifyX requires exactly {NUM_CLASSES} classes."
            )
        
        if not isinstance(head_type, str):
            raise TypeError(f"head_type must be a str, got {type(head_type).__name__}")
        normalized_head_type = head_type.lower().strip()
        if normalized_head_type not in ("linear", "mlp"):
            raise ValueError(
                f"Unsupported head_type: '{head_type}'. Must be one of ['linear', 'mlp']."
            )
        self.head_type = normalized_head_type
        self.num_classes = num_classes
        self.is_pretrained = False

        # Resolve weights configuration
        resolved_weights = None
        if weights_path is not None:
            if not os.path.isfile(weights_path):
                raise FileNotFoundError(
                    f"Specified pretrained ViT-B/16 weights file not found: {weights_path}"
                )
            # Instantiate architecture without weights, then load local state_dict
            self.vit = models.vit_b_16(weights=None, dropout=dropout)
            state_dict = torch.load(weights_path, map_location="cpu")
            # If checkpoint contains full model with ImageNet head, filter out head parameters
            backbone_state_dict = {
                k: v for k, v in state_dict.items()
                if not k.startswith("heads.head.")
            }
            self.vit.load_state_dict(backbone_state_dict, strict=False)
            self.is_pretrained = True
        elif weights is not None:
            # Check if requested weights match IMAGENET1K_V1
            expected_cache_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
            expected_cache_file = os.path.join(expected_cache_dir, self.CHECKPOINT_FILENAME)
            
            if os.path.isfile(expected_cache_file):
                # Checkpoint is cached locally; load using TorchVision
                self.vit = models.vit_b_16(weights=weights, dropout=dropout)
                self.is_pretrained = True
            else:
                # Per Phase 4 zero-download rules, do NOT silently trigger automated web download
                raise FileNotFoundError(
                    f"Pretrained ViT-B/16 checkpoint ('{self.CHECKPOINT_FILENAME}') is not cached locally at "
                    f"'{expected_cache_file}'. Automatic downloading without explicit user authorization is blocked "
                    f"per Phase 4 operating rules. To use pretrained weights, provide a cached weights_path or "
                    f"obtain explicit download authorization."
                )
        else:
            # Clean architecture without pretrained weights
            self.vit = models.vit_b_16(weights=None, dropout=dropout)
            self.is_pretrained = False
        
        # Determine actual input dimension from installed architecture
        if not hasattr(self.vit, "heads") or not hasattr(self.vit.heads, "head"):
            raise AttributeError("Installed ViT-B/16 architecture does not have expected 'heads.head' attribute.")
            
        self.in_features = self.vit.heads.head.in_features  # 768
        
        # Configure classification head based on head_type
        if self.head_type == "linear":
            # Replace original classification head (Linear(768, 1000)) with 3-class Linear layer
            self.vit.heads.head = nn.Linear(
                in_features=self.in_features,
                out_features=self.num_classes,
                bias=True,
            )
        elif self.head_type == "mlp":
            # Replace original classification head with 3-class Nonlinear MLP head (198,147 params)
            self.vit.heads.head = ImageMLPClassifier(
                in_features=self.in_features,
                hidden_dim=256,
                num_classes=self.num_classes,
                dropout=0.30,
            )

    @staticmethod
    def get_default_transforms() -> transforms.Compose:
        """
        Return the official TorchVision ViT_B_16_Weights.IMAGENET1K_V1 preprocessing transforms.
        
        Pipeline:
        - Resize to 256 using bilinear interpolation
        - CenterCrop to 224x224
        - ToTensor: converts PIL image [0, 255] to float tensor [0.0, 1.0]
        - Normalize using ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]
        """
        return transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the 768-dimensional intermediate feature representation (CLS token)
        prior to the final classification head.
        
        Args:
            x (torch.Tensor): Image tensor of shape [B, 3, 224, 224].
            
        Returns:
            torch.Tensor: Feature tensor of shape [B, 768].
        """
        self._validate_input(x)
        x = self.vit._process_input(x)
        n = x.shape[0]
        batch_class_token = self.vit.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = self.vit.encoder(x)
        return x[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Execute forward pass on a batch of image tensors.
        
        Args:
            x (torch.Tensor): Image tensor of shape [B, 3, 224, 224].
            
        Returns:
            torch.Tensor: Unnormalized raw logits of shape [B, num_classes].
        """
        self._validate_input(x)
        return self.vit(x)

    def _validate_input(self, x: torch.Tensor) -> None:
        """
        Validate tensor shape, channel count, and spatial resolution.
        
        Args:
            x: Input tensor to validate.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(x).__name__}")
            
        if x.ndim != 4:
            raise ValueError(
                f"ViT-B/16 expects a 4D tensor [Batch, Channels, Height, Width], "
                f"got {x.ndim}D tensor with shape {list(x.shape)}"
            )
            
        b, c, h, w = x.shape
        
        if b <= 0:
            raise ValueError(f"Batch size must be greater than 0, got {b}")
            
        if c != 3:
            raise ValueError(f"Expected 3 image channels (RGB), got {c} channels")
            
        if h != 224 or w != 224:
            raise ValueError(
                f"ViT-B/16 requires spatial resolution of 224x224, "
                f"got {h}x{w}. Please resize input images prior to forward pass."
            )

    def get_num_parameters(self) -> Dict[str, int]:
        """
        Return the parameter counts for the model.
        
        Returns:
            dict: Total, trainable, and frozen parameter counts.
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "frozen_parameters": frozen,
        }

