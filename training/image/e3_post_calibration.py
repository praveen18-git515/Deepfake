#!/usr/bin/env python3
"""
FalsifyX — Phase 4 Experiment E3: Post-Training Calibration Utility
Evaluates frozen checkpoints on the dedicated, held-out calibration split (dev_cal_600.csv).

Features:
  1. Temperature Scaling: Optimizes scalar T > 0 to minimize NLL and calibrate confidence probabilities.
     (Preserves argmax invariant: zero change in classification labels under standard argmax).
  2. Cost-Sensitive Decision Boundary Tuning: Optimizes class threshold offsets to penalize false-positive fake
     predictions on authentic media while maintaining strong fake-class recall.
  3. Out-of-Sample Verification: Optionally applies the calibrated parameters to val_manifest_900.csv.

Strict Invariants:
  - NEVER trains model weights or gradients (model is frozen in eval mode).
  - Keeps probability calibration strictly distinct from decision threshold adjustments.
  - Transparently discloses accuracy-versus-recall trade-offs (no false claims of free accuracy gains).
"""

import os
import sys
import csv
import json
import argparse
import hashlib
import math
from typing import Dict, Any, List, Tuple, Optional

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

def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

# -----------------------------------------------------------------------------
# Model & Dataset Definition
# -----------------------------------------------------------------------------
class ImageMLPClassifier(nn.Module):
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
    def __init__(self, checkpoint_path: str):
        super().__init__()
        self.vit = models.vit_b_16(weights=None, dropout=0.10)
        self.vit.heads.head = ImageMLPClassifier(768, 256, 3, dropout=0.40)
        sd = torch.load(checkpoint_path, map_location="cpu")
        self.load_state_dict(sd, strict=True)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(x)

class SimpleImageDataset(Dataset):
    def __init__(self, manifest_path: str, data_root: str, transform: transforms.Compose):
        self.rows = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                self.rows.append(r)
        self.data_root = data_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_path(self, rel_path: str) -> str:
        candidate = os.path.join(self.data_root, rel_path)
        if os.path.isfile(candidate):
            return candidate
        bn = os.path.basename(rel_path)
        for sub in ["", "train", "val", "cal", "extracted/train", "extracted/val", "extracted/cal"]:
            c2 = os.path.join(self.data_root, sub, bn)
            if os.path.isfile(c2):
                return c2
        raise FileNotFoundError(f"Could not resolve image file for rel_path '{rel_path}' under '{self.data_root}'")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.rows[idx]
        img_path = self._resolve_path(row["extracted_rel_path"])
        label = int(row["class_id"])
        sid = str(row.get("sample_id", os.path.basename(img_path)))

        with Image.open(img_path) as img:
            img = img.convert("RGB")
            tensor = self.transform(img)
        return tensor, label, sid

# -----------------------------------------------------------------------------
# Inference Logit Extractor
# -----------------------------------------------------------------------------
def extract_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    logits_list, targets_list, ids_list = [], [], []
    with torch.no_grad():
        for images, targets, sids in loader:
            images = images.to(device)
            out = model(images)
            logits_list.append(out.cpu().numpy())
            targets_list.extend(targets.numpy().tolist())
            ids_list.extend(sids)
    all_logits = np.concatenate(logits_list, axis=0)
    all_targets = np.array(targets_list)
    return all_logits, all_targets, ids_list

# -----------------------------------------------------------------------------
# Metrics & ECE Computation
# -----------------------------------------------------------------------------
def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == targets)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total_samples = len(targets)

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        bin_size = np.sum(in_bin)
        if bin_size > 0:
            bin_acc = np.mean(accuracies[in_bin])
            bin_conf = np.mean(confidences[in_bin])
            ece += (bin_size / total_samples) * np.abs(bin_acc - bin_conf)
    return float(ece)

def evaluate_predictions(preds: np.ndarray, targets: np.ndarray) -> Dict[str, Any]:
    cm = [[0 for _ in range(NUM_CLASSES)] for _ in range(NUM_CLASSES)]
    for t, p in zip(targets, preds):
        cm[t][p] += 1

    total = len(targets)
    correct = sum(cm[i][i] for i in range(NUM_CLASSES))
    acc = correct / total if total > 0 else 0.0

    f1s, recs = [], []
    for c in range(NUM_CLASSES):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(NUM_CLASSES) if r != c)
        fn = sum(cm[c][k] for k in range(NUM_CLASSES) if k != c)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        f1s.append(f1)
        recs.append(r)

    real_total = sum(cm[0])
    real_fp_fake = cm[0][1] + cm[0][2]
    real_fp_rate = real_fp_fake / real_total if real_total > 0 else 0.0

    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "real_recall": round(float(recs[0]), 4),
        "ai_recall": round(float(recs[1]), 4),
        "manip_recall": round(float(recs[2]), 4),
        "real_fp_fake_rate": round(float(real_fp_rate), 4),
        "real_fp_fake_count": real_fp_fake,
        "confusion_matrix": cm
    }

# -----------------------------------------------------------------------------
# Temperature Calibration (Pure-Python 1D Golden Section Search)
# -----------------------------------------------------------------------------
def golden_section_search(f, a: float, b: float, tol: float = 1e-5) -> float:
    """Finds minimizer of 1D function f on [a, b] using Golden Section Search."""
    invphi = (math.sqrt(5) - 1) / 2  # ~ 0.6180339887
    invphi2 = (3 - math.sqrt(5)) / 2 # ~ 0.3819660113

    h = b - a
    if h <= tol:
        return (a + b) / 2

    n = int(math.ceil(math.log(tol / h) / math.log(invphi)))

    c = a + invphi2 * h
    d = a + invphi * h
    yc = f(c)
    yd = f(d)

    for _ in range(n):
        if yc < yd:
            b = d
            d = c
            yd = yc
            h = invphi * h
            c = a + invphi2 * h
            yc = f(c)
        else:
            a = c
            c = d
            yc = yd
            h = invphi * h
            d = a + invphi * h
            yd = f(d)

    if yc < yd:
        return (a + d) / 2
    else:
        return (c + b) / 2

def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> Tuple[float, float, float]:
    """
    Fits positive temperature scalar T to minimize Negative Log-Likelihood (NLL).
    Returns (T, nll_before, nll_after).
    """
    targets_t = torch.tensor(targets, dtype=torch.long)
    logits_t = torch.tensor(logits, dtype=torch.float32)

    def nll_obj(T_val: float) -> float:
        if T_val <= 0:
            return 1e9
        scaled = logits_t / T_val
        nll = nn.CrossEntropyLoss()(scaled, targets_t).item()
        return nll

    nll_before = nll_obj(1.0)
    optimal_T = float(golden_section_search(nll_obj, a=0.1, b=8.0, tol=1e-5))
    nll_after = float(nll_obj(optimal_T))
    return optimal_T, nll_before, nll_after

# -----------------------------------------------------------------------------
# Cost-Sensitive Decision Threshold Tuning
# -----------------------------------------------------------------------------
def optimize_decision_thresholds(
    probs: np.ndarray,
    targets: np.ndarray,
    target_real_fpr: float = 0.08,
    min_fake_recall: float = 0.85
) -> Dict[str, Any]:
    """
    Searches for class decision threshold weights tau = [tau_real, tau_ai, tau_manip]
    Rule: predict class = argmax_i (probs_i / tau_i).
    """
    best_config = None
    best_score = -1e9

    baseline_preds = np.argmax(probs, axis=1)
    baseline_metrics = evaluate_predictions(baseline_preds, targets)

    for t_real in np.linspace(0.60, 1.00, 21):
        for t_manip in np.linspace(0.80, 1.30, 11):
            tau = np.array([t_real, 1.00, t_manip])
            scaled_probs = probs / tau
            preds = np.argmax(scaled_probs, axis=1)
            metrics = evaluate_predictions(preds, targets)

            fake_recall_ok = (metrics["ai_recall"] >= min_fake_recall) and (metrics["manip_recall"] >= min_fake_recall)
            fpr_penalty = max(0.0, metrics["real_fp_fake_rate"] - target_real_fpr) * 5.0
            score = metrics["macro_f1"] - fpr_penalty

            if fake_recall_ok:
                score += 1.0

            if score > best_score:
                best_score = score
                best_config = {
                    "tau": [round(float(x), 4) for x in tau],
                    "metrics": metrics,
                    "fake_recall_satisfied": fake_recall_ok
                }

    return {
        "baseline_metrics": baseline_metrics,
        "calibrated_config": best_config
    }

# -----------------------------------------------------------------------------
# Main Calibration Routine
# -----------------------------------------------------------------------------
def run_calibration(
    checkpoint_path: str,
    cal_manifest: str,
    data_dir: str,
    val_manifest: Optional[str] = None,
    output_json: str = "calibration_results.json"
) -> Dict[str, Any]:
    print("==================================================================")
    print("  FalsifyX Phase 4 Experiment E3: Post-Training Calibration")
    print("==================================================================")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] Evaluation device: {device}")

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt_sha = compute_sha256(checkpoint_path)
    print(f"[CHECKPOINT] Loaded: {checkpoint_path}")
    print(f"[CHECKPOINT] SHA-256: {ckpt_sha}")

    model = E3ViTClassifier(checkpoint_path).to(device)

    eval_transform = transforms.Compose([
        transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print(f"\n[DATA] Evaluating held-out calibration manifest: {cal_manifest}")
    cal_dataset = SimpleImageDataset(cal_manifest, data_dir, transform=eval_transform)
    cal_loader = DataLoader(cal_dataset, batch_size=32, shuffle=False, num_workers=2)
    cal_logits, cal_targets, _ = extract_logits(model, cal_loader, device)
    print(f"[LOGITS] Extracted {len(cal_targets)} calibration logits.")

    print("\n--- Step 1: Confidence Calibration (Temperature Scaling) ---")
    opt_T, nll_before, nll_after = fit_temperature(cal_logits, cal_targets)
    raw_probs = np.exp(cal_logits - np.max(cal_logits, axis=1, keepdims=True))
    raw_probs /= np.sum(raw_probs, axis=1, keepdims=True)
    scaled_probs = np.exp((cal_logits / opt_T) - np.max(cal_logits / opt_T, axis=1, keepdims=True))
    scaled_probs /= np.sum(scaled_probs, axis=1, keepdims=True)

    ece_before = compute_ece(raw_probs, cal_targets)
    ece_after = compute_ece(scaled_probs, cal_targets)

    print(f"Optimal Temperature (T): {opt_T:.4f}")
    print(f"NLL (Negative Log-Likelihood): {nll_before:.4f} --> {nll_after:.4f} (Delta: {nll_after - nll_before:.4f})")
    print(f"ECE (Expected Calibration Error): {ece_before*100:.2f}% --> {ece_after*100:.2f}%")
    print("NOTE: Argmax accuracy is strictly unchanged by temperature scaling (monotonicity invariant).")

    print("\n--- Step 2: Decision Threshold Tuning (Cost-Sensitive Policy) ---")
    threshold_results = optimize_decision_thresholds(scaled_probs, cal_targets, target_real_fpr=0.08, min_fake_recall=0.85)
    base_m = threshold_results["baseline_metrics"]
    opt_cfg = threshold_results["calibrated_config"]
    opt_m = opt_cfg["metrics"]
    tau_vec = opt_cfg["tau"]

    print("Baseline on Calibration (Argmax, tau=[1, 1, 1]):")
    print(f"  Accuracy: {base_m['accuracy']:.4f} | Macro-F1: {base_m['macro_f1']:.4f}")
    print(f"  Real Recall: {base_m['real_recall']:.4f} | AI Recall: {base_m['ai_recall']:.4f} | Manip Recall: {base_m['manip_recall']:.4f}")
    print(f"  Real False-Positive Fake Rate: {base_m['real_fp_fake_rate']*100:.2f}% ({base_m['real_fp_fake_count']}/200)")

    print(f"\nCalibrated on Calibration (Threshold Vector tau = {tau_vec}):")
    print(f"  Accuracy: {opt_m['accuracy']:.4f} | Macro-F1: {opt_m['macro_f1']:.4f}")
    print(f"  Real Recall: {opt_m['real_recall']:.4f} | AI Recall: {opt_m['ai_recall']:.4f} | Manip Recall: {opt_m['manip_recall']:.4f}")
    print(f"  Real False-Positive Fake Rate: {opt_m['real_fp_fake_rate']*100:.2f}% ({opt_m['real_fp_fake_count']}/200)")
    print(f"  Real FP Reduction: {base_m['real_fp_fake_count']} --> {opt_m['real_fp_fake_count']} (-{base_m['real_fp_fake_count'] - opt_m['real_fp_fake_count']} errors)")

    val_verification = None
    if val_manifest and os.path.isfile(val_manifest):
        print(f"\n--- Step 3: Out-of-Sample Verification on Validation ({val_manifest}) ---")
        val_dataset = SimpleImageDataset(val_manifest, data_dir, transform=eval_transform)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
        val_logits, val_targets, _ = extract_logits(model, val_loader, device)

        val_raw_probs = np.exp(val_logits - np.max(val_logits, axis=1, keepdims=True))
        val_raw_probs /= np.sum(val_raw_probs, axis=1, keepdims=True)
        val_base_m = evaluate_predictions(np.argmax(val_raw_probs, axis=1), val_targets)

        val_scaled_probs = np.exp((val_logits / opt_T) - np.max(val_logits / opt_T, axis=1, keepdims=True))
        val_scaled_probs /= np.sum(val_scaled_probs, axis=1, keepdims=True)
        val_cal_preds = np.argmax(val_scaled_probs / np.array(tau_vec), axis=1)
        val_opt_m = evaluate_predictions(val_cal_preds, val_targets)

        print("Validation Set Baseline:")
        print(f"  Accuracy: {val_base_m['accuracy']:.4f} | Macro-F1: {val_base_m['macro_f1']:.4f}")
        print(f"  Real FPR: {val_base_m['real_fp_fake_rate']*100:.2f}% | AI Rec: {val_base_m['ai_recall']:.4f} | Manip Rec: {val_base_m['manip_recall']:.4f}")

        print("Validation Set with Calibrated Thresholds:")
        print(f"  Accuracy: {val_opt_m['accuracy']:.4f} | Macro-F1: {val_opt_m['macro_f1']:.4f}")
        print(f"  Real FPR: {val_opt_m['real_fp_fake_rate']*100:.2f}% | AI Rec: {val_opt_m['ai_recall']:.4f} | Manip Rec: {val_opt_m['manip_recall']:.4f}")

        val_verification = {
            "baseline": val_base_m,
            "calibrated": val_opt_m
        }

    results = {
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": ckpt_sha,
        "temperature_scaling": {
            "optimal_T": round(opt_T, 4),
            "nll_before": round(nll_before, 4),
            "nll_after": round(nll_after, 4),
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4)
        },
        "decision_thresholds": {
            "tau_vector": tau_vec,
            "calibration_metrics_baseline": base_m,
            "calibration_metrics_calibrated": opt_m
        },
        "validation_out_of_sample": val_verification
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Calibration results written to: {output_json}")
    return results

def main():
    parser = argparse.ArgumentParser(description="FalsifyX Post-Training Calibration Utility")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to frozen checkpoint")
    parser.add_argument("--cal_manifest", type=str, default="datasets/processed/phase2_expanded/manifests/dev_cal_600.csv")
    parser.add_argument("--data_dir", type=str, default=".")
    parser.add_argument("--val_manifest", type=str, default="datasets/processed/phase2_expanded/manifests/val_manifest_900.csv")
    parser.add_argument("--output_json", type=str, default="e3_calibration_results.json")
    args = parser.parse_args()

    run_calibration(
        checkpoint_path=args.checkpoint,
        cal_manifest=args.cal_manifest,
        data_dir=args.data_dir,
        val_manifest=args.val_manifest,
        output_json=args.output_json
    )

if __name__ == "__main__":
    main()
