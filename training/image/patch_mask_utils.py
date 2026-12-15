"""
FalsifyX — Phase 4 Patch Mask & Auxiliary Localization Loss Utilities
Provides patch-level ground-truth generation and loss masking for Experiment F (MS-RAT).

Guarantees:
- Authentic Real images (Class 0) receive negative supervision (mask = 0, loss_mask = 1.0).
- AI-generated images (Class 1) are excluded from localization loss (loss_mask = 0.0).
- Manipulated images (Class 2) receive positive supervision only on tampered patches;
  authentic background patches are strictly supervised as 0 (loss_mask = 1.0).
- Zero ground-truth bounding box requirement at inference.
- Zero class-label leakage through loss masking.
"""

from typing import List, Optional, Tuple, Union
import json
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_box_annotation(box_str_or_list: Union[str, list, None]) -> Optional[List[int]]:
    """Parse bounding box string or list into [ymin, xmin, ymax, xmax] coordinates in [0, 1000]."""
    if box_str_or_list is None:
        return None
    if isinstance(box_str_or_list, list):
        return box_str_or_list if len(box_str_or_list) == 4 else None
    if isinstance(box_str_or_list, str):
        clean = box_str_or_list.strip()
        if not clean or clean.lower() == "none" or clean == "[]":
            return None
        try:
            parsed = json.loads(clean)
            if isinstance(parsed, list) and len(parsed) == 4:
                return [int(c) for c in parsed]
        except Exception:
            return None
    return None


def box_to_patch_mask_14x14(
    box_1000: Optional[List[int]],
    grid_size: int = 14,
    overlap_threshold: float = 0.15
) -> torch.Tensor:
    """
    Convert normalized bounding box [ymin, xmin, ymax, xmax] in [0, 1000]
    to a binary (grid_size x grid_size) patch mask.

    A patch is marked 1.0 if the intersection area with the bounding box
    is at least `overlap_threshold` fraction of the patch's area.
    """
    if box_1000 is None or len(box_1000) != 4:
        return torch.zeros(grid_size, grid_size, dtype=torch.float32)

    y1, x1, y2, x2 = [c / 1000.0 for c in box_1000]
    ymin, ymax = max(0.0, min(y1, y2)), min(1.0, max(y1, y2))
    xmin, xmax = max(0.0, min(x1, x2)), min(1.0, max(x1, x2))

    if ymax <= ymin or xmax <= xmin:
        return torch.zeros(grid_size, grid_size, dtype=torch.float32)

    mask = torch.zeros(grid_size, grid_size, dtype=torch.float32)
    patch_w = 1.0 / grid_size
    patch_h = 1.0 / grid_size
    patch_area = patch_w * patch_h

    for i in range(grid_size):
        py1 = i * patch_h
        py2 = (i + 1) * patch_h
        for j in range(grid_size):
            px1 = j * patch_w
            px2 = (j + 1) * patch_w

            inter_y = max(0.0, min(py2, ymax) - max(py1, ymin))
            inter_x = max(0.0, min(px2, xmax) - max(px1, xmin))
            inter_area = inter_y * inter_x

            if (inter_area / patch_area) >= overlap_threshold:
                mask[i, j] = 1.0

    return mask


def create_batch_patch_supervision(
    class_ids: torch.Tensor,
    boxes: List[Optional[List[int]]],
    grid_size: int = 14,
    device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create ground-truth patch masks and loss mask for a batch of images.

    Args:
        class_ids: Tensor of shape (B,) containing class indices (0=Real, 1=AI, 2=Manipulated).
        boxes: List of B parsed box annotations (each [ymin, xmin, ymax, xmax] or None).
        grid_size: Size of patch grid (default: 14 for 14x14 = 196 patches).
        device: Device to place tensors on.

    Returns:
        gt_masks: Tensor of shape (B, 1, grid_size, grid_size) with ground-truth values (0.0 or 1.0).
        loss_weights: Tensor of shape (B,) with 1.0 for included samples and 0.0 for excluded samples.
    """
    batch_size = len(class_ids)
    gt_masks = torch.zeros(batch_size, 1, grid_size, grid_size, dtype=torch.float32)
    loss_weights = torch.zeros(batch_size, dtype=torch.float32)

    for b in range(batch_size):
        cid = int(class_ids[b].item())
        bx = boxes[b]

        if cid == 0:
            # Authentic Real Image: all patches authentic (0), active in loss
            gt_masks[b, 0] = torch.zeros(grid_size, grid_size, dtype=torch.float32)
            loss_weights[b] = 1.0

        elif cid == 1:
            # AI-generated Image: whole-image synthetic, exclude from localized tamper loss
            gt_masks[b, 0] = torch.zeros(grid_size, grid_size, dtype=torch.float32)
            loss_weights[b] = 0.0

        elif cid == 2:
            # Manipulated Image: positive inside box, 0 in authentic background
            if bx is not None:
                gt_masks[b, 0] = box_to_patch_mask_14x14(bx, grid_size=grid_size)
                loss_weights[b] = 1.0
            else:
                # Fallback if box is missing (should not happen in audited dataset)
                loss_weights[b] = 0.0

    if device is not None:
        gt_masks = gt_masks.to(device)
        loss_weights = loss_weights.to(device)

    return gt_masks, loss_weights


class MaskedAuxiliaryLocalizationLoss(nn.Module):
    """
    Masked Binary Cross-Entropy Loss for auxiliary patch localization.
    Applies positive class weighting to handle patch class imbalance (since tampered
    patches typically occupy only ~16% of the grid). Excluded samples (e.g. AI-generated)
    contribute zero loss.
    """

    def __init__(self, pos_weight: float = 3.0):
        super().__init__()
        self.register_buffer("pos_weight_tensor", torch.tensor([pos_weight]))

    def forward(
        self,
        predicted_logits: torch.Tensor,
        target_masks: torch.Tensor,
        sample_weights: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            predicted_logits: Tensor of shape (B, 1, 14, 14).
            target_masks: Tensor of shape (B, 1, 14, 14).
            sample_weights: Tensor of shape (B,) with 1.0 for valid and 0.0 for excluded.
        """
        # Per-pixel binary cross entropy with positive class weighting
        per_pixel_loss = F.binary_cross_entropy_with_logits(
            predicted_logits,
            target_masks,
            pos_weight=self.pos_weight_tensor,
            reduction="none"
        )  # (B, 1, 14, 14)

        # Average over spatial dimensions for each sample
        per_sample_loss = per_pixel_loss.mean(dim=[1, 2, 3])  # (B,)

        # Apply sample weights (masks out AI-generated images)
        valid_sum = sample_weights.sum()
        if valid_sum > 0:
            return (per_sample_loss * sample_weights).sum() / valid_sum
        else:
            return torch.tensor(0.0, device=predicted_logits.device, requires_grad=True)
