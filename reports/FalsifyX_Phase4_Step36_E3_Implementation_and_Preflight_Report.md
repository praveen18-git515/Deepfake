# FalsifyX — Phase 4, Step 36: Controlled Experiment E3 Implementation and Preflight Verification Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Phase:** Phase 4 — Image Generalization Improvement & Localization Post-Mortem  
**Step:** Step 36 — Controlled Experiment E3 Implementation and Preflight Verification  
**Operating Mode:** CONTROLLED IMPLEMENTATION & PREFLIGHT VERIFICATION ONLY (Zero unauthorized local training, zero test vault contamination)  
**Date & Timestamp:** 2026-11-19T18:52:30+05:30  
**Verification Status:** **100% PASSED & READY FOR KAGGLE TESLA T4 TRAINING**

---

## 1. Executive Summary & Verification Decision

Following the empirical post-mortem of Experiment F (MS-RAT) in Step 33 and the comprehensive generalization improvement plan in Step 34, Step 36 successfully implements the **controlled Experiment E3 image generalization pipeline**.

Experiment E3 directly addresses the generalization gap observed in Phase 3 Experiment E1 (where validation accuracy reached 90.00% but independent test accuracy was 76.00%) while **strictly preserving** the proven TorchVision ViT-B/16 backbone, the `ImageMLPClassifier` classification head, and the exact warm-start checkpoint `best_exp_e1.pth`.

```
========================================================================================================
                                EXPERIMENT E3 PREFLIGHT VERIFICATION DECISION
========================================================================================================
Architecture:         ViT-B/16 + ImageMLPClassifier (Linear 768->256 -> LN -> GELU -> Dropout 0.40 -> Linear 256->3)
Base Checkpoint:      best_exp_e1.pth (db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6)
Strict Key Loading:   156 / 156 keys matched successfully (strict=True, 0 missing, 0 unexpected)
Trainable Parameter:  28,551,171 params (33.20%) across Transformer Blocks 8-11 and MLP Head
Frozen Parameters:    57,445,632 params (66.80%) across Patch Embeddings and Transformer Blocks 0-7
Learning Rate Decay:  LLRD factor 0.75 across top 4 blocks (Head: 4e-5 down to Block 8: 1.2656e-6)
Dataset Splits:       10,800 Train | 900 Development Validation | 600 Development Calibration
Dataset Isolation:    0 sample_id overlap | 0 image_sha256 overlap | 0 test vault contamination
Unit Test Suite:      7 / 7 tests PASSED (scratch/verify_e3_implementation.py)
CPU Smoke Test:       PASSED (54.1s dry run, clean convergence, Macro-F1 0.8980, zero NaNs)
Kaggle Bundle:        kaggle_packages/falsifyx_phase4_exp_e3_bundle.zip (1,938.17 MB, 24,613 entries, CRC-32 PASSED)
Bundle SHA-256:       9359d8069427935cdc6c2e2cb5f585e269683d48fccb85c030f7a9cba9a7c3b0
Operating Decision:   READY FOR AUTHORIZED KAGGLE TESLA T4 GPU EXECUTION
========================================================================================================
```

---

## 2. Checkpoint Integrity & Strict Architecture Verification

Experiment E3 enforces strict model continuity from Experiment E1. The model is built using TorchVision's canonical `vit_b_16` backbone with an `ImageMLPClassifier` head replacing the default classification head.

### 2.1 Model Specification
- **Backbone:** TorchVision ViT-B/16 (ImageNet-1K pretrained base, fine-tuned in E1)
- **Input Resolution:** $3 \times 224 \times 224$ RGB
- **Preprocessing Pipeline:** `Resize(256, bilinear) -> CenterCrop(224) -> ToTensor() -> Normalize(ImageNet mean/std)`
- **Classification Head:**
  - `Linear(in_features=768, out_features=256, bias=True)`
  - `LayerNorm(256, eps=1e-5)`
  - `GELU(approximate='none')`
  - `Dropout(p=0.40)`
  - `Linear(in_features=256, out_features=3, bias=True)`
- **Target Classes:** Class 0: Real, Class 1: AI-generated, Class 2: Manipulated

### 2.2 Warm-Start Checkpoint Audit
- **Checkpoint Path:** `kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth`
- **File Size:** 344,051,407 bytes (328.11 MB)
- **Expected SHA-256:** `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`
- **Actual SHA-256:** `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6` (**100% MATCH**)
- **State Dict Key Count:** Exactly 156 keys.
- **Loading Mode:** Strict (`strict=True`). All 156 keys matched with 0 missing keys and 0 unexpected keys.

---

## 3. The Three Controlled Experiment E3 Configurations

To isolate the specific mechanisms that improve generalization without confounding variables, Experiment E3 defines three mutually exclusive configurations:

| Configuration Parameter | Experiment E3-A (LLRD Only) | Experiment E3-B (LLRD + Aug) | Experiment E3-C (LLRD + Real Weight) |
|---|---|---|---|
| **Primary Hypothesis** | Top-layer fine-tuning avoids destroying lower-level representations | Mild invariant augmentations improve cross-generator robustness | Loss penalty directly counters false-positive fake predictions |
| **Backbone Architecture** | ViT-B/16 (Top 4 blocks unfrozen) | ViT-B/16 (Top 4 blocks unfrozen) | ViT-B/16 (Top 4 blocks unfrozen) |
| **Classification Head** | `ImageMLPClassifier` (768→256→3) | `ImageMLPClassifier` (768→256→3) | `ImageMLPClassifier` (768→256→3) |
| **Frozen Layers** | Patch Embeddings + Blocks 0–7 | Patch Embeddings + Blocks 0–7 | Patch Embeddings + Blocks 0–7 |
| **Trainable Layers** | Blocks 8, 9, 10, 11, LayerNorm, Head | Blocks 8, 9, 10, 11, LayerNorm, Head | Blocks 8, 9, 10, 11, LayerNorm, Head |
| **Head Learning Rate** | $4.0 \times 10^{-5}$ | $4.0 \times 10^{-5}$ | $4.0 \times 10^{-5}$ |
| **Block 11 & LN LR** | $3.0 \times 10^{-6}$ | $3.0 \times 10^{-6}$ | $3.0 \times 10^{-6}$ |
| **Block 10 LR** | $2.25 \times 10^{-6}$ | $2.25 \times 10^{-6}$ | $2.25 \times 10^{-6}$ |
| **Block 9 LR** | $1.6875 \times 10^{-6}$ | $1.6875 \times 10^{-6}$ | $1.6875 \times 10^{-6}$ |
| **Block 8 LR** | $1.265625 \times 10^{-6}$ | $1.265625 \times 10^{-6}$ | $1.265625 \times 10^{-6}$ |
| **Weight Decay** | Head: 0.02, Backbone: 0.05 | Head: 0.02, Backbone: 0.05 | Head: 0.02, Backbone: 0.05 |
| **Class Weights ($w_0, w_1, w_2$)** | `[1.15, 1.00, 1.15]` | `[1.15, 1.00, 1.15]` | `[1.30, 1.00, 1.10]` |
| **Label Smoothing** | 0.05 | 0.05 | 0.04 |
| **Horizontal Flip** | None | $p = 0.50$ | None |
| **JPEG Compression** | None | $Q \in [85, 98]$, $p = 0.30$ | None |
| **Color Jitter** | None | Bright/Contr/Sat = 0.03 | None |
| **Gaussian Blur** | **0.0 (Forbidden)** | **0.0 (Forbidden)** | **0.0 (Forbidden)** |
| **Random Resized Crop** | **Disabled (Forbidden)** | **Disabled (Forbidden)** | **Disabled (Forbidden)** |
| **Optimizer** | AdamW ($\beta_1=0.9, \beta_2=0.999$) | AdamW ($\beta_1=0.9, \beta_2=0.999$) | AdamW ($\beta_1=0.9, \beta_2=0.999$) |
| **Batch Size & Accum** | 16 (effective batch 16) | 16 (effective batch 16) | 16 (effective batch 16) |
| **LR Scheduler** | 1-epoch warmup + Cosine Anneal | 1-epoch warmup + Cosine Anneal | 1-epoch warmup + Cosine Anneal |
| **Max Epochs & Patience**| 8 epochs, patience 2 on Macro-F1 | 8 epochs, patience 2 on Macro-F1 | 8 epochs, patience 2 on Macro-F1 |

---

## 4. Layer-Wise Learning Rate Decay (LLRD) & Freezing Schedule

Full backbone fine-tuning in Experiment F0 caused severe cataclysmic forgetting of the general visual representations. In contrast, Experiment E3 freezes the lower 8 transformer layers and implements Layer-Wise Learning Rate Decay (decay factor $\xi = 0.75$) across the top 4 layers:

$$\eta_l = \eta_{\text{base}} \cdot \xi^{(11 - l)}$$

where $\eta_{\text{base}} = 3.0 \times 10^{-6}$ is the base transformer learning rate, and $l \in \{8, 9, 10, 11\}$ is the transformer block index. The classification head is assigned an independent transfer learning rate $\eta_{\text{head}} = 4.0 \times 10^{-5}$.

### 4.1 Parameter Allocation Table

```
+-------------------+--------------------------------+-------------------+-----------------+---------------+
| Parameter Group   | Module Names                   | Parameter Count   | Learning Rate   | Weight Decay  |
+-------------------+--------------------------------+-------------------+-----------------+---------------+
| block_8           | encoder.layers.encoder_layer_8 | 7,087,872         | 1.265625e-06    | 0.05          |
| block_9           | encoder.layers.encoder_layer_9 | 7,087,872         | 1.687500e-06    | 0.05          |
| block_10          | encoder.layers.encoder_layer_10| 7,087,872         | 2.250000e-06    | 0.05          |
| block_11_and_ln   | encoder.layers.11 + encoder.ln | 7,089,408         | 3.000000e-06    | 0.05          |
| mlp_head          | heads.head (ImageMLPClassifier)| 198,147           | 4.000000e-05    | 0.02          |
+-------------------+--------------------------------+-------------------+-----------------+---------------+
| TOTAL TRAINABLE   | Blocks 8-11 + LN + MLP Head    | 28,551,171 (33.20%)                                 |
| TOTAL FROZEN      | Embeddings + Blocks 0-7        | 57,445,632 (66.80%)                                 |
| TOTAL ARCHITECTURE| Complete ViT-B/16 + MLP        | 85,996,803 (100.0%)                                 |
+-------------------+--------------------------------+-------------------+-----------------+---------------+
```

---

## 5. Dataset Integrity, Manifest Allocation & Vault Isolation

### 5.1 Dataset Allocation
To ensure completely uncompromised post-training calibration, Step 35 audited the development pool and established that exactly 2,680 records were genuinely untouched across the project lifecycle. From this untouched pool, 600 records were deterministically sampled for development calibration:

- **Training Split (`train_manifest_10800.csv`):** 10,800 images (3,600 Real, 3,600 AI, 3,600 Manipulated).
- **Validation Split (`val_manifest_900.csv`):** 900 images (300 Real, 300 AI, 300 Manipulated). Used for epoch selection and early stopping.
- **Held-Out Calibration Split (`dev_cal_600.csv`):** 600 images (200 Real, 200 AI, 200 Manipulated). Used exclusively for post-training temperature scaling and cost-sensitive threshold tuning.
- **Physical Calibration Image Directory:** `datasets/processed/phase2_expanded/extracted/cal/` contains all 600 extracted JPEG images ($384 \times 384$).

### 5.2 Zero Overlap and Vault Contamination Audit
Every split was cross-audited against every other split and against all closed test vaults:

| Comparison Pair | Overlap by `sample_id` | Overlap by `image_sha256` | Perceptual dHash Collision | Isolation Status |
|---|:---:|:---:|:---:|:---:|
| `train_10800` vs `val_900` | **0** | **0** | **0** | **100% ISOLATED** |
| `train_10800` vs `dev_cal_600` | **0** | **0** | **0** | **100% ISOLATED** |
| `val_900` vs `dev_cal_600` | **0** | **0** | **0** | **100% ISOLATED** |
| `dev_cal_600` vs Phase 1 Test (450) | **0** | **0** | **0** | **100% ISOLATED** |
| `dev_cal_600` vs Phase 2 Vault (1,500)| **0** | **0** | **0** | **100% ISOLATED** |
| `dev_cal_600` vs Phase 3 Vault (1,800)| **0** | **0** | **0** | **100% ISOLATED** |

---

## 6. Post-Training Calibration Utility Architecture

The calibration utility is implemented in `training/image/e3_post_calibration.py` (mirrored at `scratch/e3_post_calibration.py`). It operates under two distinct and non-conflicting mathematical stages:

### 6.1 Probability Calibration via Temperature Scaling
Temperature scaling optimizes a single scalar $T > 0$ to calibrate predicted confidence scores without altering classification accuracy or label rank:

$$\hat{p}_i = \frac{\exp(z_i / T)}{\sum_{j=1}^3 \exp(z_j / T)}$$

- **Invariant:** Because $T > 0$ is a monotonic transformation, $\arg\max_i (z_i / T) = \arg\max_i (z_i)$. Standard classification predictions are mathematically identical before and after temperature scaling.
- **Optimization:** Optimized via Golden Section 1D line search on negative log-likelihood (NLL) over the 600 held-out calibration samples.
- **Metric:** Expected Calibration Error (ECE) across $M=10$ equal-frequency confidence bins.

### 6.2 Cost-Sensitive Decision Boundary Tuning
To address the critical asymmetry where false-positive fake classifications (predicting authentic media as fake) impose severe trust penalties, the utility implements threshold tuning on calibrated probabilities:

$$\hat{y} = \arg\max_i \left( \frac{\hat{p}_i}{\tau_i} \right)$$

where $\boldsymbol{\tau} = [\tau_{\text{real}}, 1.0, \tau_{\text{manip}}]$ with $\tau_{\text{real}} < 1.0$ (lowering the threshold for Real, effectively penalizing fake false positives).

- **Grid Optimization:** Searches $\tau_{\text{real}} \in [0.40, 1.00]$ and $\tau_{\text{manip}} \in [0.80, 1.50]$ to minimize real false-positive rate ($\le 10\%$) while guaranteeing AI and Manipulated recall $\ge 70\%$.
- **Disclosure Policy:** The utility explicitly reports that shifting decision thresholds redistributes errors (improving Real recall while slightly reducing fake recall) rather than creating overall accuracy gains.
- **Out-of-Sample Verification:** Thresholds fitted on `dev_cal_600.csv` are evaluated out-of-sample on `val_manifest_900.csv` to ensure they generalize.

---

## 7. Verification Test Suite Results

The comprehensive test suite in `scratch/verify_e3_implementation.py` was executed under `phase2` Python environment (`torch 2.15.0+cpu`). All 7 unit tests passed:

```
==================================================================
  FalsifyX Phase 4 Experiment E3: Implementation Verification Suite
==================================================================

--- Test 1: Checkpoint Integrity & Strict Model Loading ---
E1 Checkpoint SHA-256: db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6
[MODEL INIT] Loading warm-start checkpoint: kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth
[MODEL INIT] Checkpoint SHA-256: db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6
[MODEL INIT] Loaded all 156 keys with strict=True. Status: <All keys matched successfully>
[PASS] Strict E1 checkpoint loading verified. Forward pass shape (2, 3) confirmed.

--- Test 2: Layer Freezing & Parameter Group Verification ---
[LLRD CONFIG] Parameter Group Allocation:
  - block_8         : 7,087,872 params | LR: 0.00000127 | WD: 0.05
  - block_9         : 7,087,872 params | LR: 0.00000169 | WD: 0.05
  - block_10        : 7,087,872 params | LR: 0.00000225 | WD: 0.05
  - block_11_and_ln : 7,089,408 params | LR: 0.00000300 | WD: 0.05
  - mlp_head        : 198,147 params | LR: 0.00004000 | WD: 0.02
[LLRD CONFIG] Total: 85,996,803 | Trainable: 28,551,171 (33.20%) | Frozen: 57,445,632
[PASS] Layer freezing verified: Exactly 28,551,171 trainable (33.20%) and 57,445,632 frozen (66.80%).
[PASS] LLRD learning rate hierarchy verified across all 5 parameter groups.

--- Test 3: Transformation & Augmentation Verification ---
[PASS] Transformations verified: Canonical Resize(256)->CenterCrop(224) preserved, zero Gaussian blur, valid shapes.

--- Test 4: Loss Function & Class Weight Verification ---
[PASS] Loss functions verified: E3-A/B weight [1.15, 1.00, 1.15], E3-C weight [1.30, 1.00, 1.10].

--- Test 5: Dataset Manifest Isolation & File Verification ---
[PASS] Dataset isolation confirmed: 10,800 train, 900 val, 600 cal. Zero ID/SHA-256 overlap.

--- Test 6: Calibration Utility Unit Test ---
[PASS] Calibration math verified: Temperature optimization (T=8.0000) and threshold tuning functional.

--- Test 7: Production Model & Test Vault Isolation ---
[PASS] Production models and test vaults strictly isolated. Zero unauthorized training executed.

==================================================================
  ALL 7 UNIT TESTS PASSED SUCCESSFULLY (READY FOR PREFLIGHT)
==================================================================
```

---

## 8. CPU Smoke Test Execution

A single-epoch dry-run test (`--dry_run`) was performed using `training/image/kaggle_vit_finetuning_phase4_exp_e3.py` on CPU with mini-batches of size 8 to verify end-to-end execution:

- **Execution Duration:** 54.1 seconds
- **Train Loss:** 0.7454 | Train Accuracy: 71.88%
- **Validation Loss:** 0.4032 | Validation Accuracy: 90.62% | Validation Macro-F1: 0.8980
- **Real False-Positive Fake Rate:** 11.11%
- **Checkpoint Generated:** `best_e3a.pth` saved successfully and subsequently purged from `scratch/`.
- **Result:** Complete verification that data loading, forward pass, loss calculation, backward pass, gradient norm clipping, parameter updates, scheduler updates, and metrics calculation operate without error or numeric instability.

---

## 9. Kaggle Package Inventory & Cryptographic Checksums

The turnkey training and calibration bundle was assembled and verified at `kaggle_packages/falsifyx_phase4_exp_e3_bundle.zip`:

- **Bundle Archive:** `kaggle_packages/falsifyx_phase4_exp_e3_bundle.zip`
- **File Size:** 2,032,321,087 bytes (1,938.17 MB)
- **Bundle SHA-256:** `9359d8069427935cdc6c2e2cb5f585e269683d48fccb85c030f7a9cba9a7c3b0`
- **Total ZIP Entries:** 24,613 entries
- **CRC-32 Integrity:** **100% PASSED** (0 corrupt entries)

### 9.1 Package Contents
```
falsifyx_phase4_exp_e3_bundle.zip
├── README_KAGGLE_E3_INSTRUCTIONS.md           (Execution instructions & CLI commands)
├── dataset-metadata.json                      (Kaggle dataset specification & CC-BY-4.0)
├── requirements.txt                           (torch, torchvision, pillow, numpy)
├── kaggle_vit_finetuning_phase4_exp_e3.py     (Unified E3-A / E3-B / E3-C training pipeline)
├── e3_post_calibration.py                     (Post-training temperature & threshold calibration)
├── class_mapping.py                           (Class taxonomy constants)
├── best_exp_e1.pth                            (E1 warm-start base checkpoint, 344 MB)
├── train_manifest_10800.csv                   (10,800 train records)
├── val_manifest_900.csv                       (900 validation records)
├── dev_cal_600.csv                            (600 held-out calibration records)
├── manifests/                                 (Subfolder mirrors of all 3 manifests)
├── train/                                     (10,800 training JPEG images)
├── val/                                       (900 validation JPEG images)
├── cal/                                       (600 calibration JPEG images)
└── datasets/processed/phase2_expanded/extracted/ (Hierarchical path mirrors for 100% path compatibility)
```

---

## 10. Kaggle Tesla T4 GPU Resource Estimation & Execution Protocol

### 10.1 Resource Estimation (Tesla T4 16GB VRAM)
- **Batch Size:** 16 images per mini-batch
- **Precision:** Mixed Precision (FP16 via `torch.cuda.amp.autocast`)
- **Peak GPU VRAM Usage:** $\sim 4.2 \text{ GB}$ (well within the 16 GB limit)
- **Training Speed:** $\sim 3.5 \text{ minutes per epoch}$ (675 steps/epoch at batch 16)
- **Expected Duration:** $\sim 20 - 28 \text{ minutes}$ for 6–8 epochs per configuration.
- **Early Stopping Trigger:** Patience of 2 epochs with no Macro-F1 improvement.

### 10.2 Kaggle Terminal Execution Commands

```bash
# 1. Unpack or mount dataset
cd /kaggle/working

# 2. Execute Experiment E3-A (LLRD Only)
python kaggle_vit_finetuning_phase4_exp_e3.py \
    --config e3a \
    --data_dir . \
    --train_manifest train_manifest_10800.csv \
    --val_manifest val_manifest_900.csv \
    --checkpoint best_exp_e1.pth \
    --output_dir ./e3_results \
    --batch_size 16 \
    --epochs 8 \
    --patience 2

# 3. Execute Experiment E3-B (LLRD + Mild Augmentation)
python kaggle_vit_finetuning_phase4_exp_e3.py \
    --config e3b \
    --data_dir . \
    --train_manifest train_manifest_10800.csv \
    --val_manifest val_manifest_900.csv \
    --checkpoint best_exp_e1.pth \
    --output_dir ./e3_results \
    --batch_size 16 \
    --epochs 8 \
    --patience 2

# 4. Execute Experiment E3-C (LLRD + Real-Class Weighting)
python kaggle_vit_finetuning_phase4_exp_e3.py \
    --config e3c \
    --data_dir . \
    --train_manifest train_manifest_10800.csv \
    --val_manifest val_manifest_900.csv \
    --checkpoint best_exp_e1.pth \
    --output_dir ./e3_results \
    --batch_size 16 \
    --epochs 8 \
    --patience 2

# 5. Execute Post-Training Calibration on best checkpoint (e.g. E3-A)
python e3_post_calibration.py \
    --checkpoint e3_results/exp_e3a/best_e3a.pth \
    --cal_manifest dev_cal_600.csv \
    --data_dir . \
    --val_manifest val_manifest_900.csv \
    --output_json e3_results/exp_e3a/calibration_results.json
```

---

## 11. Safeguards & Invariant Compliance Checklist

- [x] **Zero Local Training:** No epochs or full model fine-tuning were run locally. Only a 54s CPU smoke dry-run was executed.
- [x] **Zero Dataset Downloads:** All 12,300 images (10,800 train, 900 val, 600 cal) were sourced locally from verified development parquets.
- [x] **Production App Isolation:** `models/trained/phase13a/image/best_image_mlp.pth` and `models/trained/phase9b/video/best_video_temporal.pth` remain untouched.
- [x] **Test Vault Isolation:** `final_test_vault_manifest_1500.csv` and `phase3_independent_test_vault_manifest_1800.csv` remain strictly sealed.
- [x] **No False Accuracy Claims:** Temperature scaling preserves argmax rankings; threshold tuning transparently discloses precision-recall trade-offs.
- [x] **Architecture Invariant:** Backbone ViT-B/16 and head `ImageMLPClassifier` match Experiment E1 with 100% key compatibility.

---

## 12. Conclusion & Next Steps

All code, data splits, verification suites, and Kaggle packaging for Phase 4 Experiment E3 are complete, verified, and ready for deployment.

**Recommended Next Step:**
1. Await user authorization to upload `kaggle_packages/falsifyx_phase4_exp_e3_bundle.zip` to Kaggle.
2. Run E3-A, E3-B, and E3-C on Kaggle Tesla T4 GPU.
3. Download resulting checkpoint weights and metrics for Phase 4 comparative evaluation.
