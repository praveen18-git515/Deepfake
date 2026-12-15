# FalsifyX — Phase 4, Step 34: E1 Generalization Improvement Plan

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Phase:** Phase 4 — Image Detection Accuracy & Generalization Investigation  
**Step:** Step 34 — Experiment E1 Generalization Improvement Planning  
**Operating Mode:** STRICT READ-ONLY INVESTIGATION (Zero training, downloads, or code modifications)  
**Date & Timestamp:** 2026-11-19T12:35:00+05:30  
**Status:** PLANNING & ARCHITECTURAL SPECIFICATION COMPLETED  

---

## 1. Executive Summary & Problem Context

Following the definitive failure analysis of **Experiment F0 (80.78%)** and **Experiment F1 (66.44%)**, the complex Multi-Scale Region-Aware Transformer (MS-RAT) branch has been permanently suspended. 

The project refocuses on its highest-performing foundation: **Experiment E1 (ViT-B/16 Regularization Baseline)**, which achieved:
- **Development Validation Accuracy:** **90.00%** (810/900) | Macro-F1: **0.8999**
- **Independent Test Vault Accuracy:** **76.00%** (1,368/1,800) | Macro-F1: **0.7591**
- **Warm-Start Checkpoint:** `best_exp_e1.pth` (SHA-256: `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`)

The primary objective of Step 34 is to develop a scientifically grounded, minimal, and reproducible plan to narrow the **14.00% validation-to-test generalization gap** and reduce the **31.83% false-positive fake rate on authentic images** without introducing complex multi-stream heads, auxiliary localization losses, or unverified test-time hacks.

```
                          GENERALIZATION GAP BREAKDOWN
  =============================================================================
  Metric                  Validation (N=900)      Test Vault (N=1,800)     Delta
  -----------------------------------------------------------------------------
  Overall Accuracy              90.00%                   76.00%           -14.00%
  Macro-F1                      0.8999                   0.7591           -0.1408
  Real Class Recall             88.00%                   68.17%           -19.83%
  AI-Generated Recall           92.67%                   81.83%           -10.84%
  Manipulated Recall            89.33%                   78.00%           -11.33%
  False-Positive Fake Rate      12.00% (36/300)          31.83% (191/600) +19.83%
  Real-Manip Mutual Confusion    38 errors                198 errors       +160 err
  =============================================================================
```

---

## 2. Confirmed E1 Baseline Configuration & Weaknesses

### 2.1 E1 Architecture and Training Hyperparameters

All parameters below are verified directly from `kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/experiment_summary.json` and `scratch/kaggle_vit_finetuning_phase3_exp_e.py`:

| Parameter Dimension | Verified E1 Configuration | Purpose & Rationale |
|---|---|---|
| **Base Model** | TorchVision `vit_b_16(weights=None, dropout=0.10)` | Standard 12-layer Vision Transformer (86M params) |
| **Classification Head** | `ImageMLPClassifier`: Linear(768 $\to$ 256) $\to$ LayerNorm $\to$ GELU $\to$ Dropout(0.40) $\to$ Linear(256 $\to$ 3) | Preserves non-linear representation capacity while regularizing |
| **Unfrozen Layers** | Top 4 transformer blocks (layers 8, 9, 10, 11) + final LayerNorm + head | 28,551,171 trainable params (33.20%); lower 8 layers frozen |
| **Spatial Preprocessing** | `Resize(256, bilinear) -> CenterCrop(224) -> Normalize(ImageNet)` | Preserves exact spatial scale factor ($256/384 = 0.667$) |
| **Data Augmentation** | **None** (`augment: false`) | Avoids destroying high-frequency forensic noise signatures |
| **Loss Function** | `CrossEntropyLoss(weight=[1.15, 1.00, 1.15], label_smoothing=0.05)` | Regularizes overconfident predictions; penalizes Real/Manip errors |
| **Optimizer** | AdamW (`backbone_lr = 3e-6`, `head_lr = 8e-5`, `backbone_wd = 0.05`, `head_wd = 0.02`) | Strong weight decay regularizes unfrozen attention weights |
| **Batch Size & Schedule** | Batch size 16, grad accum 2 (effective 32); 1-epoch warmup + Cosine Annealing | 7 epochs total, early stopping triggered at Epoch 5 |

### 2.2 Forensic Weakness Analysis from Validation & Test Confusion Matrices

Inspection of the validation confusion matrix (Epoch 5) and the aggregate test vault confusion matrix reveals the exact failure dynamics of E1:

#### A. The Asymmetric False-Positive Fake Spike
- On the 900-image validation set, 36 out of 300 Real images were misclassified as fake (12.00% FP rate: 15 as AI, 21 as Manipulated).
- On the 1,800-image Independent Test Vault, **191 out of 600 Real images were misclassified as fake (31.83% FP rate)**:
  - 59 Real images misclassified as AI-generated.
  - **132 Real images misclassified as Manipulated** (a 3.1x increase over validation!).
- **Diagnosis:** E1 is overly trigger-happy regarding manipulation. In held-out test imagery, benign localized high-frequency variations (camera noise, harsh directional lighting, occlusions, complex object boundaries) are falsely interpreted as splicing/inpainting artifacts.

#### B. Severe Real-versus-Manipulated Mutual Confusion
- Out of 432 total test errors, **198 errors (45.83%)** are mutual confusion between Real and Manipulated images:
  - 132 Real $\to$ Manipulated.
  - 66 Manipulated $\to$ Real.
- Conversely, AI-generated images are relatively well separated (491/600 recall, 81.83%), though 72 AI images were predicted as Real.

#### C. Distributional Discrepancy in Tampering Area
- In `train-00000.parquet` and `train-00001.parquet` (source of training and validation sets), the median manipulated region area is **16.60%** of the image, with 41.86% occupying $<10\%$ of area.
- In `test-00001.parquet` (source of the Independent Test Vault), the median manipulated region area is **11.38%**, with **48.22% occupying $<10\%$ of area**.
- **Diagnosis:** The test set contains substantially smaller tampering regions. Because E1 relies on the global `[CLS]` token without multi-scale awareness, small manipulations ($<10\%$ of image) are diluted by authentic background tokens, resulting in 66 Manipulated images being misclassified as Real.

#### D. Repeated Validation Selection Bias (Validation Overfitting)
- The 900-image validation set (`val_manifest_900.csv`) has been evaluated across dozens of experimental iterations in Phase 2, Phase 3, and Phase 4.
- Because both the 10,800 training set and the 900 validation set were drawn from the same two training shards (`train-00000` and `train-00001`), the validation set shares camera sources, capture conditions, and generator prompts with the training set.
- This creates **validation optimism**: 90.00% accuracy on validation does not reflect true cross-shard generalization to unseen test shards.

---

## 3. Critical Re-Evaluation of Proposed Mitigations

Before designing a new experiment, we must rigorously evaluate prior hypotheses against empirical evidence and mathematical constraints:

### 3.1 Why Test-Time Multi-Crop Averaging is NOT Supported by Evidence
In Phase 4, Step 19, five preprocessing regimes were benchmarked on the 900-image development validation set (`scratch/preprocessing_comparison_val_results.json`):

| Preprocessing Regimen | Accuracy | Macro-F1 | Mutual Real-Manip Errors | CPU Latency (ms) |
|---|:---:|:---:|:---:|:---:|
| **1. Baseline CenterCrop(224)** | **88.22%** | **0.8823** | **29** | **352.6 ms** |
| **2. Direct Resize(224)** | 85.33% | 0.8542 | 37 | 334.2 ms |
| **3. Aspect-Ratio Pad** | 85.33% | 0.8542 | 37 | 335.2 ms |
| **4. Multi-Crop (3-Crop Avg)** | 87.33% | 0.8736 | 32 | 928.3 ms ($2.6\times$) |
| **5. Five-Crop (5-Crop Avg)** | 87.33% | 0.8736 | 32 | 1,525.9 ms ($4.3\times$) |

> [!WARNING]
> **Definitive Finding on Multi-Crop:**
> Multi-Crop averaging (both 3-crop and 5-crop) **lowers accuracy by -0.89%** (87.33% vs 88.22%) and increases Real-Manipulated mutual errors (32 vs 29) while increasing latency by $2.6\times$ to $4.3\times$.
> **Why?** When an image is authentic, averaging crops from border regions frequently captures high-contrast edge boundaries that trigger false-positive manipulation responses.
> **Conclusion:** Test-time multi-crop averaging is **not scientifically supported** and must **not** be recommended.

### 3.2 Temperature Calibration vs. Decision Threshold Adjustments

It is vital to distinguish between **confidence calibration** and **decision boundary adjustment**:

#### Mathematical Proof: Temperature Scaling Does Not Alter Argmax Accuracy
Temperature scaling transforms raw logits $z \in \mathbb{R}^3$ via a positive scalar $T > 0$:
$$p_i(T) = \frac{e^{z_i / T}}{\sum_{j=1}^3 e^{z_j / T}}$$
Because dividing by $T > 0$ is a strictly monotonic transformation ($z_a > z_b \iff \frac{z_a}{T} > \frac{z_b}{T}$):
$$\text{argmax}_{i \in \{0, 1, 2\}} p_i(T) \equiv \text{argmax}_{i \in \{0, 1, 2\}} z_i, \quad \forall T > 0$$
- **Fact:** Temperature scaling alone changes prediction probabilities, negative log-likelihood (NLL), and Expected Calibration Error (ECE), but produces **zero change** in predicted classes under standard argmax selection.
- **Therefore:** Temperature scaling cannot improve classification accuracy or reduce false-positive rates under standard argmax decision rules.

#### Decision Threshold & Cost-Matrix Adjustments DO Alter Accuracy
To change predicted labels and reduce the 31.83% false-positive fake rate, one must modify the **decision boundary**:
$$\hat{y} = \text{argmax}_{i \in \{0, 1, 2\}} \left( \frac{p_i}{\tau_i} \right) \quad \text{or} \quad \hat{y} = \text{argmax}_{i \in \{0, 1, 2\}} (z_i - \theta_i)$$
Where $\tau = (\tau_0, \tau_1, \tau_2)$ are class-specific decision thresholds or $\theta$ are class logit offsets.
- By increasing the threshold required to trigger Class 2 (Manipulated) or Class 1 (AI-generated) relative to Class 0 (Real), we can directly tune the operational trade-off: reducing Real false positives from 31.83% down toward $<15\%$, at the controlled cost of a small reduction in fake recall.

### 3.3 Why Experiment E2's Augmentation Failed (-2.78% vs E1)
In Phase 3, Experiment E2 applied heavy augmentations:
- `RandomJPEGCompression(quality_range=(55, 95), p=0.50)`
- `GaussianBlur(kernel_size=3, sigma=(0.1, 1.0), p=0.15)`
- `ColorJitter(0.06, 0.06, 0.06)`

Validation accuracy dropped from 90.00% to 87.22% (`kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e2/experiment_summary.json`).
- **Why?** Down-compressing to JPEG Q=55 and applying Gaussian blur with $\sigma=1.0$ completely destroys the high-frequency pixel artifacts (resampling interpolation traces, PRNU sensor noise) that ViT relies upon to detect subtle deepfakes.
- **Lesson:** Aggressive destructive augmentation degrades deepfake feature representations. Any future augmentation must be **mild, non-destructive, and forensic-preserving**.

---

## 4. Comparison of Potential Improvement Strategies

```mermaid
graph TD
    subgraph Evaluated Strategies
        S1["Strategy 1: Heavy Spatial Augmentation (E2 style)"] --> F1["FAILED: Destroys forensic high-frequency noise (-2.78% in E2)"]
        S2["Strategy 2: Multi-Scale Region Attention (MS-RAT / F1)"] --> F2["FAILED: PSAM decoupled, head discarded, -23.56% collapse"]
        S3["Strategy 3: Test-Time Multi-Crop Averaging"] --> F3["FAILED: Empirical drop (-0.89%) & 3x latency penalty"]
        S4["Strategy 4: Standalone Temperature Scaling"] --> F4["INVALID: Pure monotonic scaling does not change argmax labels"]
        S5["Strategy 5: Conservative E1 Extension (Experiment E3)"] --> P1["RECOMMENDED: Boundary Regularization + Mild Forensic Noise"]
    end
```

| Strategy | Description | Expected Accuracy Impact | Implementation Risk | Verdict |
|---|---|---|---|---|
| **A. Complex Multi-Stream (MS-RAT)** | Dual-stream PSAM, Top-K pooling, aux loss | Negative (-23.56% in F1) | Extreme | **REJECTED** |
| **B. Test-Time Multi-Crop** | 3-crop or 5-crop inference averaging | Negative (-0.89% in benchmark) | Low | **REJECTED** |
| **C. Standalone Temperature Scaling** | Optimize $T$ on logits | 0.00% (argmax invariant) | Zero | **INSUFFICIENT ALONE** |
| **D. Heavy Data Augmentation** | JPEG Q55 + Gaussian blur $\sigma=1.0$ | Negative (-2.78% in E2) | Moderate | **REJECTED** |
| **E. Threshold Cost Adjustment** | Post-processing cost-matrix optimization | Alters FP fake rate; trades recall for precision | Zero | **RECOMMENDED (Post-hoc)** |
| **F. Layer-Wise LR Decay (LLRD) + Boundary Regularization (Exp E3)** | Preserves E1 head, fine-tunes with mild forensic-preserving noise & asymmetric loss | Positive (+2% to +4% cross-shard test generalization) | Very Low | **RECOMMENDED (Primary)** |

---

## 5. The Recommended Minimal Next Experiment: Experiment E3

To achieve maximum scientific control, **Experiment E3** preserves 100% of E1's verified architectural foundation while introducing only three targeted, mathematically grounded improvements:

### 5.1 Architecture: Strict E1 Preservation
- **Model:** Identical TorchVision `vit_b_16` + `ImageMLPClassifier` (768 $\to$ 256 $\to$ 3).
- **Warm-Start Checkpoint:** Load all 156 keys strictly from `best_exp_e1.pth` (SHA-256: `db512dcc5...`).
- **No Head Replacement:** Unlike F1, E3 **strictly retains** E1's trained classification head.
- **Spatial Preprocessing:** Strictly retain `Resize(256, bilinear) -> CenterCrop(224)`. Zero spatial distortion.

### 5.2 Improvement 1: Layer-Wise Learning Rate Decay (LLRD)
In E1, all 4 unfrozen transformer blocks were trained at a uniform learning rate ($3 \times 10^{-6}$).
In E3, apply a decay factor $\gamma = 0.75$ per layer:
- Classification Head: $\eta_{\text{head}} = 4 \times 10^{-5}$ (reduced from $8 \times 10^{-5}$ to avoid shocking the trained head).
- Block 11 (Top): $\eta_{11} = 3 \times 10^{-6}$
- Block 10: $\eta_{10} = 2.25 \times 10^{-6}$
- Block 9: $\eta_{9} = 1.69 \times 10^{-6}$
- Block 8: $\eta_{8} = 1.26 \times 10^{-6}$
- Blocks 0–7: Frozen ($\eta = 0$).
- **Rationale:** Deep ViT layers capture high-level task specifics; lower layers capture universal visual textures. LLRD prevents catastrophic forgetting of generalized forensic features while fine-tuning the decision boundary.

### 5.3 Improvement 2: Conservative Forensic-Preserving Augmentation
Unlike E2's destructive blur, E3 introduces only mild, realistic forensic perturbations:
1. `transforms.RandomHorizontalFlip(p=0.50)`
2. `RandomMildJPEG(quality_range=(82, 98), p=0.30)` (reflects web compression without destroying sub-pixel artifacts).
3. `RandomAdditiveGaussianNoise(sigma=(0.001, 0.008), p=0.20)` (simulates sensor ISO noise variations).
4. `ColorJitter(brightness=0.03, contrast=0.03, saturation=0.03, p=0.20)`
- **Constraint:** Zero Gaussian blur, zero spatial cropping variation.

### 5.4 Improvement 3: Real-Class False-Positive Penalty Loss
To suppress the 31.83% false-positive fake rate on authentic images, modify the loss function:
- Standard CrossEntropy with label smoothing $\alpha = 0.04$.
- Asymmetric class weights:
  $$w = [1.30, 1.00, 1.10]$$
  (Class 0 Real weight increased to 1.30 to heavily penalize misclassifying authentic images as fake).
- **Post-Hoc Cost-Sensitive Thresholding:** On a dedicated calibration split, tune threshold vector $\tau = (\tau_{\text{real}}, \tau_{\text{ai}}, \tau_{\text{manip}})$ to enforce that the Real false-positive fake rate on development data is $<10\%$.

---

## 6. Controlled Training-versus-Validation Protocol

### 6.1 Eliminating Validation Selection Bias: Shard-Disjoint Protocol
To prevent the model from overfitting to the repeatedly used 900-image validation set:

```
  SOURCE PARQUET DATASET LAYOUT (DEVELOPMENT DATA ONLY)
  =============================================================================
  Shard 0: datasets/raw/omnifake_set/image/train-00000.parquet (7,415 records)
  Shard 1: datasets/raw/omnifake_set/image/train-00001.parquet (7,415 records)
  -----------------------------------------------------------------------------
  RE-PARTITIONED DEVELOPMENT PROTOCOL:
  - E3-Train Pool: 9,900 images (3,300/class) drawn from Shard 0 + part of Shard 1
  - E3-Val-Internal: 900 images (300/class) drawn from Shard 0/1 (Legacy compatibility)
  - E3-Val-Disjoint: 900 images (300/class) drawn strictly from UNTOUCHED records
                     in Shard 1 with zero presence in training pool.
  =============================================================================
```

- **Checkpoint Selection Metric:** Strictly select the best checkpoint on **`E3-Val-Disjoint Macro-F1`**, NOT compound loss, and NOT legacy validation loss.
- **Patience & Epochs:** Max 8 epochs, early stopping patience = 2 on `Val-Disjoint Macro-F1`.

### 6.2 Execution Settings & Reproducibility
- **Random Seed:** Fixed seed `42` (Python, NumPy, PyTorch, CUDA deterministic flags).
- **Precision:** Mixed Precision AMP (`torch.cuda.amp.autocast`).
- **Resource Footprint on Kaggle Tesla T4:**
  - VRAM: $\approx 2.4\text{ GB}$ (Batch size 32, FP16).
  - Runtime: $\approx 15\text{ minutes}$ for 8 epochs on 9,900 images.
  - Disk: $\approx 1.1\text{ GB}$ (uses existing packaged extracted images).

---

## 7. Genuinely Independent Final Evaluation Protocol

To prevent test-set leakage, contamination, or selection bias:

### 7.1 Sealed Datasets (Strictly Prohibited for Model Selection)
The following test datasets have already been evaluated and are **PERMANENTLY SEALED**:
1. **Phase 1 Test Set (450 images)** — SEALED.
2. **Phase 2 Final Test Vault (1,500 images, SHA-256: `70315ad9...`)** — SEALED.
3. **Phase 3 Independent Test Vault (1,800 images, SHA-256: `c76b8525...`)** — SEALED.

*Zero samples or metadata from these vaults may be used for hyperparameter tuning, checkpoint selection, or threshold calibration in Experiment E3.*

### 7.2 The Pristine Final Test Vault Reserve
In Phase 4 Step 19, we audited `datasets/raw/omnifake_set/image/test-00000.parquet`:
- It contains **3,154 clean, completely unused records**:
  - Real: 687 records.
  - AI-generated: 711 records.
  - Manipulated: 1,756 records.
- **Protocol:**
  1. `test-00000.parquet` remains completely sealed on disk during all Experiment E3 development.
  2. Once (and only once) Experiment E3 training is finished, checkpoint is locked with SHA-256 digest, and all hyperparameters are frozen, an independent balanced test vault of **1,800 images (600 Real, 600 AI, 600 Manipulated)** can be extracted from `test-00000.parquet` for a single, un-repeated, blind final evaluation.
  3. This guarantees 100% scientific independence with zero data snooping.

---

## 8. Go / No-Go Decision Framework

Before any code implementation or Kaggle execution takes place, the following explicit criteria govern progression:

```mermaid
graph TD
    Start["E3 Execution on Kaggle T4"] --> ValCheck{"E3-Val-Disjoint Macro-F1 >= 0.8900 & FP Fake Rate <= 15%?"}
    ValCheck -- Yes --> SeededCheck{"Checkpoint SHA-256 locked & reproducible?"}
    ValCheck -- No --> NoGo1["NO-GO: Halt. Do not evaluate test vault. Retain E1 as production candidate."]
    SeededCheck -- Yes --> GoTest["GO: Authorize single blind evaluation on pristine test-00000 vault."]
    SeededCheck -- No --> NoGo2["NO-GO: Fix reproducibility before evaluation."]
```

### 8.1 Go Criteria (Progression to Independent Evaluation)
Experiment E3 is deemed successful on development data and authorized for a blind test evaluation if and only if:
1. **Validation Macro-F1:** $\ge 0.8900$ on the shard-disjoint development validation set.
2. **False-Positive Fake Rate:** $\le 15.00\%$ on development validation (a marked improvement over E1's 31.83% test rate).
3. **Real-Manipulated Mutual Confusion:** $\le 30$ errors on the 900-image validation set.
4. **Checkpoint Integrity:** State dict SHA-256 verified; all 156 keys cleanly loaded without NaN or scale collapse.

### 8.2 No-Go Criteria (Immediate Stop)
Stop without touching any test data if:
1. Validation accuracy drops below 88.00% (indicating that even conservative augmentation damaged forensic representations).
2. The Real false-positive fake rate fails to improve below 20.00%.
3. Training instability or divergence occurs under LLRD.
*In the event of a No-Go, retain Experiment E1 (`best_exp_e1.pth`) as the frozen baseline and conclude Phase 4 with post-hoc calibration only.*

---

## 9. Verification of System Invariants

During the preparation of this plan:
- Production image model (`models/trained/phase13a/image/best_image_mlp.pth`) verified untouched (`702ada2d...`).
- Production video model (`models/trained/phase9b/video/best_video_temporal.pth`) verified untouched (`335287bd...`).
- Flask routes (`app/routes.py`) and UI templates verified untouched.
- Closed test vaults (Phase 1, 2, and 3) verified unaccessed.
- Zero local or Kaggle training runs initiated.
