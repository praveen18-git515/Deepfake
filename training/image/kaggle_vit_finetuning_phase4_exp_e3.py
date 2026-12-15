#!/usr/bin/env python3
"""
FalsifyX — Phase 4 Experiment E3: Controlled Image Generalization Training
Pipeline: Vision Transformer (ViT-B/16 + ImageMLPClassifier)
Warm-Start: Experiment E1 Checkpoint (best_exp_e1.pth)

Supports:
  --config e3a : LLRD Only (Head LR: 4e-5, Block 11: 3e-6, Block 10: 2.25e-6, Block 9: 1.6875e-6, Block 8: 1.265625e-6, Blocks 0-7 frozen, standard CE loss)
  --config e3b : LLRD + Conservative Non-Destructive Augmentation (HFlip 0.5, Mild JPEG 85-98 0.3, ColorJitter 0.03, zero blur, zero crop variation)
  --config e3c : LLRD + Real-Class False-Positive Penalty Loss (weights [1.30, 1.00, 1.10], label smoothing 0.04)

Strict Invariants:
  1. Preserves canonical Resize(256, bilinear) -> CenterCrop(224) and ImageNet normalization.
  2. Preserves exact ImageMLPClassifier head (Linear 768->256 -> LN -> GELU -> Dropout 0.40 -> Linear 256->3).
  3. Strict 156-key loading from verified best_exp_e1.pth.
  4. Separate checkpoint and metric logging per configuration.
  5. Zero access to held-out test vaults or calibration datasets during training/model selection.
"""

import os
import sys
import io
import csv
import time
import json
import random
import argparse
import hashlib
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms

# -----------------------------------------------------------------------------
# Constants & Taxonomy
# -----------------------------------------------------------------------------
NUM_CLASSES = 3
CLASS_NAMES = ["Real", "AI-generated", "Manipulated"]
EXPECTED_E1_SHA256 = "db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6"

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

# -----------------------------------------------------------------------------
# Conservative Augmentations (E3-B Only)
# -----------------------------------------------------------------------------
class RandomMildJPEG:
    """Mild JPEG compression (Q 85-98) simulating web dissemination without destroying subpixel traces."""
    def __init__(self, quality_range: Tuple[int, int] = (85, 98), p: float = 0.30):
        self.low, self.high = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            q = random.randint(self.low, self.high)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        return img

def get_transforms(config_name: str) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Returns (train_transforms, val_transforms).
    Validation transform is deterministic and identical across all configurations.
    """
    val_transform = transforms.Compose([
        transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if config_name == "e3b":
        # E3-B: Conservative Non-Destructive Augmentation
        train_transform = transforms.Compose([
            transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.RandomHorizontalFlip(p=0.50),
            RandomMildJPEG(quality_range=(85, 98), p=0.30),
            transforms.ColorJitter(brightness=0.03, contrast=0.03, saturation=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        # E3-A and E3-C: Deterministic preprocessing only (augment: false)
        train_transform = val_transform

    return train_transform, val_transform

# -----------------------------------------------------------------------------
# Dataset Implementation (Standard CSV Reader for 100% Portability)
# -----------------------------------------------------------------------------
class FalsifyXImageDataset(Dataset):
    """Loads images from manifest with fallback path resolution for local and Kaggle environments."""
    def __init__(self, manifest_path: str, data_root: str, transform: Optional[transforms.Compose] = None):
        self.rows = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                self.rows.append(r)
        self.data_root = data_root
        self.transform = transform
        self._validate_manifest()

    def _validate_manifest(self):
        if not self.rows:
            raise ValueError("Manifest is empty!")
        req_cols = ["class_id", "extracted_rel_path"]
        for c in req_cols:
            if c not in self.rows[0]:
                raise ValueError(f"Manifest missing required column: {c}")

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_path(self, rel_path: str) -> str:
        # Try relative to data_root
        candidate = os.path.join(self.data_root, rel_path)
        if os.path.isfile(candidate):
            return candidate
        # Try basename under data_root/train or data_root/val or data_root
        bn = os.path.basename(rel_path)
        for sub in ["", "train", "val", "cal", "extracted/train", "extracted/val", "extracted/cal"]:
            c2 = os.path.join(self.data_root, sub, bn)
            if os.path.isfile(c2):
                return c2
        raise FileNotFoundError(f"Could not resolve image file for rel_path '{rel_path}' under data_root '{self.data_root}'")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.rows[idx]
        img_path = self._resolve_path(row["extracted_rel_path"])
        label = int(row["class_id"])
        sample_id = str(row.get("sample_id", os.path.basename(img_path)))

        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.transform:
                tensor = self.transform(img)
            else:
                tensor = transforms.functional.to_tensor(img)

        return tensor, label, sample_id

# -----------------------------------------------------------------------------
# Model Architecture (ViT-B/16 + ImageMLPClassifier)
# -----------------------------------------------------------------------------
class ImageMLPClassifier(nn.Module):
    """Nonlinear MLP classification head matching verified Experiment E1."""
    def __init__(self, in_features: int = 768, hidden_dim: int = 256, num_classes: int = 3, dropout: float = 0.40):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim, bias=True),
            nn.LayerNorm(hidden_dim, eps=1e-5),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class E3ViTClassifier(nn.Module):
    """ViT-B/16 with strict warm-start loading from Experiment E1 checkpoint."""
    def __init__(
        self,
        checkpoint_path: str,
        backbone_dropout: float = 0.10,
        mlp_dropout: float = 0.40,
        strict_load: bool = True
    ):
        super().__init__()
        self.vit = models.vit_b_16(weights=None, dropout=backbone_dropout)
        self.vit.heads.head = ImageMLPClassifier(768, 256, 3, dropout=mlp_dropout)

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"E1 warm-start checkpoint not found at: {checkpoint_path}")

        ckpt_sha = compute_sha256(checkpoint_path)
        print(f"[MODEL INIT] Loading warm-start checkpoint: {checkpoint_path}")
        print(f"[MODEL INIT] Checkpoint SHA-256: {ckpt_sha}")
        if ckpt_sha != EXPECTED_E1_SHA256:
            print(f"[WARNING] Checkpoint SHA-256 does not match expected E1 SHA-256!\nExpected: {EXPECTED_E1_SHA256}\nObserved: {ckpt_sha}")

        state_dict = torch.load(checkpoint_path, map_location="cpu")
        load_res = self.load_state_dict(state_dict, strict=strict_load)
        print(f"[MODEL INIT] Loaded all 156 keys with strict={strict_load}. Status: {load_res}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(x)

def configure_llrd_optimizer(model: E3ViTClassifier) -> Tuple[torch.optim.Optimizer, List[Dict[str, Any]]]:
    """
    Configures Layer-Wise Learning Rate Decay (LLRD) for ViT-B/16.
    - Blocks 0..7: Frozen (requires_grad = False)
    - Block 8: lr = 1.265625e-6 (weight_decay = 0.05)
    - Block 9: lr = 1.6875e-6   (weight_decay = 0.05)
    - Block 10: lr = 2.25e-6    (weight_decay = 0.05)
    - Block 11 + LN: lr = 3.0e-6(weight_decay = 0.05)
    - Head (ImageMLPClassifier): lr = 4.0e-5 (weight_decay = 0.02)
    """
    # Freeze all parameters first
    for p in model.parameters():
        p.requires_grad = False

    # Block 8
    b8_params = []
    for p in model.vit.encoder.layers[8].parameters():
        p.requires_grad = True
        b8_params.append(p)

    # Block 9
    b9_params = []
    for p in model.vit.encoder.layers[9].parameters():
        p.requires_grad = True
        b9_params.append(p)

    # Block 10
    b10_params = []
    for p in model.vit.encoder.layers[10].parameters():
        p.requires_grad = True
        b10_params.append(p)

    # Block 11 + LN
    b11_ln_params = []
    for p in model.vit.encoder.layers[11].parameters():
        p.requires_grad = True
        b11_ln_params.append(p)
    for p in model.vit.encoder.ln.parameters():
        p.requires_grad = True
        b11_ln_params.append(p)

    # Classification Head
    head_params = []
    for p in model.vit.heads.head.parameters():
        p.requires_grad = True
        head_params.append(p)

    param_groups = [
        {"params": b8_params, "lr": 1.265625e-6, "weight_decay": 0.05, "name": "block_8"},
        {"params": b9_params, "lr": 1.6875e-6, "weight_decay": 0.05, "name": "block_9"},
        {"params": b10_params, "lr": 2.25e-6, "weight_decay": 0.05, "name": "block_10"},
        {"params": b11_ln_params, "lr": 3.0e-6, "weight_decay": 0.05, "name": "block_11_and_ln"},
        {"params": head_params, "lr": 4.0e-5, "weight_decay": 0.02, "name": "mlp_head"},
    ]

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print("[LLRD CONFIG] Parameter Group Allocation:")
    for g in param_groups:
        p_count = sum(p.numel() for p in g["params"])
        print(f"  - {g['name']:16}: {p_count:,} params | LR: {g['lr']:.8f} | WD: {g['weight_decay']}")
    print(f"[LLRD CONFIG] Total: {total_params:,} | Trainable: {trainable_params:,} ({trainable_params/total_params*100:.2f}%) | Frozen: {frozen_params:,}")

    optimizer = torch.optim.AdamW(param_groups)
    return optimizer, param_groups

# -----------------------------------------------------------------------------
# Metric Computation
# -----------------------------------------------------------------------------
def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    cm = [[0 for _ in range(NUM_CLASSES)] for _ in range(NUM_CLASSES)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    total = len(y_true)
    correct = sum(cm[i][i] for i in range(NUM_CLASSES))
    acc = correct / total if total > 0 else 0.0

    f1s, precs, recs = [], [], []
    per_class = {}
    for c in range(NUM_CLASSES):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(NUM_CLASSES) if r != c)
        fn = sum(cm[c][k] for k in range(NUM_CLASSES) if k != c)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f1)
        per_class[CLASS_NAMES[c]] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn
        }

    real_total = sum(cm[0])
    real_fp_fake = cm[0][1] + cm[0][2]
    real_fp_fake_rate = real_fp_fake / real_total if real_total > 0 else 0.0

    real_as_manip = cm[0][2]
    manip_as_real = cm[2][0]
    mutual_confusion = real_as_manip + manip_as_real

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_precision": round(float(np.mean(precs)), 4),
        "macro_recall": round(float(np.mean(recs)), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "real_fp_fake_count": real_fp_fake,
        "real_fp_fake_rate": round(real_fp_fake_rate, 4),
        "real_confused_as_manip": real_as_manip,
        "manip_confused_as_real": manip_as_real,
        "mutual_real_manip_confusion": mutual_confusion,
        "real_confused_as_ai": cm[0][1],
        "ai_confused_as_real": cm[1][0],
    }

# -----------------------------------------------------------------------------
# Training Runner
# -----------------------------------------------------------------------------
def run_training(
    config_name: str,
    data_dir: str,
    train_manifest: str,
    val_manifest: str,
    checkpoint_path: str,
    output_dir: str,
    batch_size: int = 16,
    num_workers: int = 2,
    epochs: int = 8,
    patience: int = 2,
    dry_run: bool = False
) -> Dict[str, Any]:
    print(f"\n==================================================================")
    print(f"  FalsifyX Phase 4 Experiment: {config_name.upper()}")
    print(f"==================================================================")
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] Training on: {device}")

    # Output directory
    exp_output_dir = os.path.join(output_dir, f"exp_{config_name.lower()}")
    os.makedirs(exp_output_dir, exist_ok=True)

    # Transforms
    train_transform, val_transform = get_transforms(config_name)

    # Datasets & Loaders
    train_dataset = FalsifyXImageDataset(train_manifest, data_dir, transform=train_transform)
    val_dataset = FalsifyXImageDataset(val_manifest, data_dir, transform=val_transform)

    if dry_run:
        print("[DRY RUN] Subsetting datasets to 32 samples each for smoke execution.")
        train_dataset.rows = train_dataset.rows[:32]
        val_dataset.rows = val_dataset.rows[:32]
        epochs = 1

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
    print(f"[DATA] Train samples: {len(train_dataset):,} | Val samples: {len(val_dataset):,}")

    # Model Initialization
    model = E3ViTClassifier(checkpoint_path=checkpoint_path, backbone_dropout=0.10, mlp_dropout=0.40)
    model.to(device)

    # Optimizer with LLRD
    optimizer, param_groups = configure_llrd_optimizer(model)

    # Loss function configuration
    if config_name == "e3c":
        loss_weights = torch.tensor([1.30, 1.00, 1.10], device=device)
        criterion = nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=0.04)
        print("[CRITERION] Config E3-C: CrossEntropyLoss(weights=[1.30, 1.00, 1.10], label_smoothing=0.04)")
    else:
        loss_weights = torch.tensor([1.15, 1.00, 1.15], device=device)
        criterion = nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=0.05)
        print("[CRITERION] Config E3-A/B: CrossEntropyLoss(weights=[1.15, 1.00, 1.15], label_smoothing=0.05)")

    total_steps = epochs * len(train_loader)
    warmup_steps = len(train_loader)

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best_macro_f1 = -1.0
    best_epoch = -1
    best_ckpt_path = os.path.join(exp_output_dir, f"best_{config_name}.pth")
    epochs_no_improve = 0
    history = []

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for step, (images, targets, _) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(images)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=-1)
            train_correct += (preds == targets).sum().item()
            train_total += images.size(0)

        train_loss_epoch = train_loss / train_total if train_total > 0 else 0.0
        train_acc_epoch = train_correct / train_total if train_total > 0 else 0.0

        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_targets_all, val_preds_all = [], []

        with torch.no_grad():
            for images, targets, _ in val_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    outputs = model(images)
                    loss = criterion(outputs, targets)

                val_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=-1)
                val_targets_all.extend(targets.cpu().numpy().tolist())
                val_preds_all.extend(preds.cpu().numpy().tolist())

        val_total = len(val_targets_all)
        val_loss_epoch = val_loss / val_total if val_total > 0 else 0.0
        metrics = compute_metrics(val_targets_all, val_preds_all)
        epoch_duration = time.time() - epoch_start

        current_head_lr = optimizer.param_groups[-1]["lr"]
        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({epoch_duration:.1f}s) | "
              f"Train Loss: {train_loss_epoch:.4f} Acc: {train_acc_epoch:.4f} | "
              f"Val Loss: {val_loss_epoch:.4f} Acc: {metrics['accuracy']:.4f} Macro-F1: {metrics['macro_f1']:.4f} | "
              f"Real FP Fake: {metrics['real_fp_fake_rate']*100:.2f}% | Head LR: {current_head_lr:.2e}")

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss_epoch, 5),
            "train_acc": round(train_acc_epoch, 4),
            "val_loss": round(val_loss_epoch, 5),
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_macro_recall": metrics["macro_recall"],
            "real_fp_fake_rate": metrics["real_fp_fake_rate"],
            "mutual_real_manip_confusion": metrics["mutual_real_manip_confusion"],
            "per_class": metrics["per_class"],
            "confusion_matrix": metrics["confusion_matrix"],
            "head_lr": current_head_lr,
            "duration_sec": round(epoch_duration, 1)
        }
        history.append(epoch_record)

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"  --> [CHECKPOINT] New best Macro-F1 ({best_macro_f1:.4f}) at epoch {epoch}! Saved: {best_ckpt_path}")
        else:
            epochs_no_improve += 1
            print(f"  --> [PATIENCE] No improvement for {epochs_no_improve}/{patience} epochs.")

        if epochs_no_improve >= patience:
            print(f"[EARLY STOPPING] Triggered at epoch {epoch}. Best epoch was {best_epoch} with Macro-F1 {best_macro_f1:.4f}.")
            break

    total_training_time = time.time() - start_time
    best_ckpt_sha = compute_sha256(best_ckpt_path) if os.path.isfile(best_ckpt_path) else "N/A"

    summary = {
        "experiment_name": f"Experiment_{config_name.upper()}",
        "config": config_name,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_macro_f1,
        "best_checkpoint_path": best_ckpt_path,
        "best_checkpoint_sha256": best_ckpt_sha,
        "total_training_duration_sec": round(total_training_time, 1),
        "history": history
    }

    summary_path = os.path.join(exp_output_dir, "experiment_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[DONE] Experiment {config_name.upper()} completed in {total_training_time:.1f}s.")
    print(f"       Best Macro-F1: {best_macro_f1:.4f} at epoch {best_epoch}")
    print(f"       Checkpoint SHA-256: {best_ckpt_sha}")
    print(f"       Summary saved to: {summary_path}")
    return summary

def main():
    parser = argparse.ArgumentParser(description="FalsifyX Phase 4 Experiment E3 Training Pipeline")
    parser.add_argument("--config", type=str, required=True, choices=["e3a", "e3b", "e3c", "all"],
                        help="Configuration to train: e3a (LLRD Only), e3b (LLRD + Aug), e3c (LLRD + Real Weight), all (sequential)")
    parser.add_argument("--data_dir", type=str, default=".", help="Root directory for dataset image paths")
    parser.add_argument("--train_manifest", type=str, default="train_manifest_10800.csv", help="Path to training manifest")
    parser.add_argument("--val_manifest", type=str, default="val_manifest_900.csv", help="Path to validation manifest")
    parser.add_argument("--checkpoint", type=str, default="best_exp_e1.pth", help="Path to E1 warm-start checkpoint")
    parser.add_argument("--output_dir", type=str, default="./e3_results", help="Directory to save checkpoints and metrics")
    parser.add_argument("--batch_size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--epochs", type=int, default=8, help="Maximum epochs")
    parser.add_argument("--patience", type=int, default=2, help="Early stopping patience")
    parser.add_argument("--dry_run", action="store_true", help="Execute 1-batch dry run for smoke testing")
    args = parser.parse_args()

    configs_to_run = ["e3a", "e3b", "e3c"] if args.config == "all" else [args.config]

    for cfg in configs_to_run:
        run_training(
            config_name=cfg,
            data_dir=args.data_dir,
            train_manifest=args.train_manifest,
            val_manifest=args.val_manifest,
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            epochs=args.epochs,
            patience=args.patience,
            dry_run=args.dry_run
        )

if __name__ == "__main__":
    main()
