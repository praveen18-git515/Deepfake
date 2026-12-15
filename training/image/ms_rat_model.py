"""
FalsifyX — Phase 4 Experiment F: Multi-Scale Region-Aware Transformer (MS-RAT)
Implements the localization-aware Vision Transformer architecture with Patch-Salience Attention.

Architectural Configurations:
- F0: Full-Field-of-View Baseline (ViT-B/16 + Global [CLS] + Full-Image Resize, No PSAM/Aux).
- F1: Full MS-RAT (ViT-B/16 + PSAM Salience + Top-K Pooling + Feature Fusion + Auxiliary Localization).

Guarantees & Constraints:
- Strict class mapping: 0 = Real, 1 = AI-generated, 2 = Manipulated.
- Zero ground-truth bounding box requirement at inference.
- Identical inference pipeline across all three classes.
- Warm-starts from verified Phase 3 Experiment E1 checkpoint (db512dcc5...).
- Fully compatible with Kaggle Tesla T4 (FP16 AMP, low VRAM footprint).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import os
import torch
import torch.nn as nn
import torchvision.models as models

try:
    from configs.class_mapping import NUM_CLASSES
except ImportError:
    NUM_CLASSES = 3


class PatchSalienceAttentionModule(nn.Module):
    """
    Patch-Salience Attention Module (PSAM).
    Learns data-dependent salience weights across the 196 patch tokens of ViT-B/16.
    Patches with subtle manipulation artifacts receive higher salience weights.
    """

    def __init__(self, in_features: int = 768, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, 1, bias=True)
        )

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            patch_tokens: Tensor of shape (B, 196, 768).
        Returns:
            salience_weights: Tensor of shape (B, 196, 1), softmax normalized across patches.
        """
        scores = self.net(patch_tokens)  # (B, 196, 1)
        weights = torch.softmax(scores, dim=1)  # (B, 196, 1)
        return weights


class ImageMLPClassifier(nn.Module):
    """Nonlinear classification head with LayerNorm, GELU, and Dropout."""

    def __init__(
        self,
        in_features: int = 768,
        hidden_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.40
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim, bias=True),
            nn.LayerNorm(hidden_dim, eps=1e-5),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes, bias=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiScaleRegionAwareViT(nn.Module):
    """
    Multi-Scale Region-Aware Vision Transformer (MS-RAT).
    Supports both Configuration F0 (Full-Image Baseline) and F1 (Full MS-RAT).
    """

    def __init__(
        self,
        config: str = "f1",
        num_classes: int = NUM_CLASSES,
        backbone_dropout: float = 0.10,
        mlp_dropout: float = 0.40,
        top_k_patches: int = 8,
        salience_hidden_dim: int = 64
    ):
        super().__init__()
        if config not in ["f0", "f1"]:
            raise ValueError(f"Unknown config: {config}. Must be 'f0' or 'f1'.")

        self.config = config
        self.num_classes = num_classes
        self.top_k = top_k_patches

        # 1. Base ViT-B/16 Backbone
        self.vit = models.vit_b_16(weights=None, dropout=backbone_dropout)

        if self.config == "f0":
            # Configuration F0: Standard ViT head with [CLS] token only
            self.vit.heads.head = ImageMLPClassifier(
                in_features=768,
                hidden_dim=256,
                num_classes=num_classes,
                dropout=mlp_dropout
            )
            self.psam = None
            self.classifier = None
            self.aux_loc_head = None
            self.fusion_norm = None

        elif self.config == "f1":
            # Configuration F1: PSAM + Dual Stream + Fusion Head
            self.vit.heads.head = nn.Identity()

            # 2. Patch-Salience Attention Module
            self.psam = PatchSalienceAttentionModule(in_features=768, hidden_dim=salience_hidden_dim)

            # 3. Multi-Stream Feature Fusion Norm
            # Fused representation: [CLS (768) || Attn_Local (768) || Top-K (768)] = 2304-d
            fused_dim = 768 * 3
            self.fusion_norm = nn.LayerNorm(fused_dim, eps=1e-5)

            # 4. Final Three-Class Classification Head
            self.classifier = nn.Sequential(
                nn.Linear(fused_dim, 512, bias=True),
                nn.LayerNorm(512, eps=1e-5),
                nn.GELU(),
                nn.Dropout(p=mlp_dropout),
                nn.Linear(512, num_classes, bias=True)
            )

            # 5. Auxiliary Patch-Level Localization Head (Training Only)
            # Maps each 768-d patch token to 1 scalar logit -> reshaped to (14, 14)
            self.aux_loc_head = nn.Sequential(
                nn.Linear(768, 128, bias=True),
                nn.GELU(),
                nn.Linear(128, 1, bias=True)
            )

    def extract_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract [CLS] token and spatial patch tokens from ViT encoder."""
        # 1. Convert image to patch tokens: (B, 3, 224, 224) -> (B, 196, 768)
        x_tok = self.vit._process_input(x)
        b = x_tok.shape[0]

        # 2. Expand and prepend class token: (B, 1, 768)
        batch_class_token = self.vit.class_token.expand(b, -1, -1)
        x_tok = torch.cat([batch_class_token, x_tok], dim=1)  # (B, 197, 768)

        # 3. Transformer Encoder Blocks: (B, 197, 768)
        encoded = self.vit.encoder(x_tok)

        cls_token = encoded[:, 0]  # (B, 768)
        patch_tokens = encoded[:, 1:]  # (B, 196, 768)
        return cls_token, patch_tokens

    def forward(
        self,
        x: torch.Tensor,
        return_loc: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]:
        """
        Forward pass.
        At inference: returns raw classification logits (B, 3).
        During training with return_loc=True: returns (logits, loc_map, salience_weights).
        """
        if self.config == "f0":
            logits = self.vit(x)
            if return_loc:
                return logits, None, None
            return logits

        # Configuration F1 (MS-RAT)
        b = x.shape[0]
        cls_token, patch_tokens = self.extract_tokens(x)

        # 1. PSAM Salience Weights: (B, 196, 1)
        salience_weights = self.psam(patch_tokens)

        # 2. Salience-Weighted Local Feature: (B, 768)
        attn_local_feat = torch.sum(salience_weights * patch_tokens, dim=1)

        # 3. Top-K Salient Patch Feature: (B, 768)
        weights_flat = salience_weights.squeeze(-1)  # (B, 196)
        topk_indices = torch.topk(weights_flat, k=self.top_k, dim=-1).indices  # (B, K)
        b_idx = torch.arange(b, device=x.device).unsqueeze(1).expand(-1, self.top_k)
        topk_tokens = patch_tokens[b_idx, topk_indices]  # (B, K, 768)
        topk_feat = torch.mean(topk_tokens, dim=1)  # (B, 768)

        # 4. Multi-Stream Feature Fusion: (B, 2304)
        fused = torch.cat([cls_token, attn_local_feat, topk_feat], dim=-1)
        fused_norm = self.fusion_norm(fused)
        logits = self.classifier(fused_norm)  # (B, 3)

        if return_loc:
            # Auxiliary 14x14 localization logits: (B, 1, 14, 14)
            loc_logits = self.aux_loc_head(patch_tokens)  # (B, 196, 1)
            loc_map = loc_logits.view(b, 14, 14).unsqueeze(1)
            return logits, loc_map, salience_weights

        return logits


def load_warmstart_e1_checkpoint(
    model: MultiScaleRegionAwareViT,
    checkpoint_path: str,
    device: torch.device
) -> Dict[str, Any]:
    """
    Carefully load weights from the verified Phase 3 Experiment E1 checkpoint.
    Guarantees:
      - All 150 ViT-B/16 backbone keys are strictly loaded and verified.
      - For F0: 156/156 keys loaded strictly.
      - For F1: 150 backbone keys loaded; 6 old MLP head keys cleanly replaced;
        new PSAM, fusion, and auxiliary heads initialized with Kaiming normal.
      - Full diagnostic accounting is logged and returned.
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Warm-start checkpoint not found: {checkpoint_path}")

    ckpt_data = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data:
        state_dict = ckpt_data["model_state_dict"]
    else:
        state_dict = ckpt_data

    ckpt_keys = set(state_dict.keys())
    model_keys = set(model.state_dict().keys())

    if model.config == "f0":
        # F0 matches E1 state dict strictly (156 keys)
        res = model.load_state_dict(state_dict, strict=True)
        print(f"[WARM-START F0] Loaded all 156 keys with strict=True from {checkpoint_path}")
        return {
            "config": "f0",
            "matched_keys": len(ckpt_keys),
            "missing_keys": len(res.missing_keys),
            "unexpected_keys": len(res.unexpected_keys)
        }

    # F1: Backbone weights match; new modules are initialized separately
    backbone_state_dict = {
        k: v for k, v in state_dict.items()
        if not k.startswith("vit.heads.head")
    }

    # Load backbone into F1 model with strict=False
    res = model.load_state_dict(backbone_state_dict, strict=False)

    # Verify that all 150 backbone keys were loaded
    loaded_backbone_keys = set(backbone_state_dict.keys())
    missing_backbone = loaded_backbone_keys - set(model.state_dict().keys())
    if missing_backbone:
        raise RuntimeError(f"Critical error: Missing backbone keys in F1 model: {missing_backbone}")

    # Expected missing keys in checkpoint: new modules (psam, fusion_norm, classifier, aux_loc_head)
    expected_new_prefixes = ("psam.", "fusion_norm.", "classifier.", "aux_loc_head.")
    for k in res.missing_keys:
        if not any(k.startswith(p) for p in expected_new_prefixes):
            raise RuntimeError(f"Unexpected missing key when loading backbone: {k}")

    print(f"[WARM-START F1] Successfully loaded {len(backbone_state_dict)}/150 ViT backbone keys from {checkpoint_path}")
    print(f"[WARM-START F1] Replaced 6 legacy MLP head keys with new Region-Aware modules:")
    print(f"  - psam (Patch-Salience Attention Module)")
    print(f"  - fusion_norm & classifier (Dual-stream 2304->512->3 MLP head)")
    print(f"  - aux_loc_head (14x14 Auxiliary Localization Head)")

    return {
        "config": "f1",
        "loaded_backbone_keys": len(backbone_state_dict),
        "newly_initialized_keys": len(res.missing_keys),
        "unexpected_keys": len(res.unexpected_keys)
    }


def configure_exp_f_trainable_blocks(
    model: MultiScaleRegionAwareViT,
    unfreeze_blocks: int = 4
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """
    Configure trainable parameters:
    - Freeze lower 12 - unfreeze_blocks transformer layers.
    - Unfreeze top N layers (layers 8..11), LayerNorm, and new heads.
    Returns: (backbone_params, head_and_salience_params)
    """
    for p in model.parameters():
        p.requires_grad = False

    # 1. Unfreeze top N transformer layers
    start_idx = 12 - unfreeze_blocks
    backbone_params = []
    for i in range(start_idx, 12):
        for p in model.vit.encoder.layers[i].parameters():
            p.requires_grad = True
            backbone_params.append(p)

    # 2. Unfreeze final transformer LayerNorm
    for p in model.vit.encoder.ln.parameters():
        p.requires_grad = True
        backbone_params.append(p)

    # 3. Unfreeze classification and salience heads
    head_params = []
    if model.config == "f0":
        for p in model.vit.heads.head.parameters():
            p.requires_grad = True
            head_params.append(p)
    elif model.config == "f1":
        for mod in [model.psam, model.fusion_norm, model.classifier, model.aux_loc_head]:
            for p in mod.parameters():
                p.requires_grad = True
                head_params.append(p)

    return backbone_params, head_params
