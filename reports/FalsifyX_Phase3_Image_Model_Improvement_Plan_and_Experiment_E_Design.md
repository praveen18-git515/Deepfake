# FalsifyX — Phase 3: Image Model Improvement Plan and Experiment E Design

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Milestone:** Phase 3 Technical Investigation & Experiment E Implementation Plan  
**Target Architecture:** Vision Transformer Base Patch 16 (`ViT-B/16`) + Nonlinear `ImageMLPClassifier`  
**Target Hardware:** Kaggle Tesla T4 GPU (16 GB VRAM)  
**Date:** November 18, 2026  
**Status:** TECHNICAL AUDIT COMPLETED — IMPLEMENTATION PLAN READY FOR REVIEW  

---

## 1. Executive Summary & Problem Diagnosis

In Phase 2, training the `ViT-B/16` model on 10,800 balanced images (Experiment B) yielded strong in-domain validation performance (**89.89% Macro-F1**, 89.89% accuracy on 900 validation images), but single-pass held-out evaluation on the sealed 1,500-image Final Test Vault (`test-00001.parquet`) demonstrated a significant generalization gap:
- **Held-Out Test Accuracy:** **76.67%** (1,150 / 1,500 correct; 95% CI: [74.53%, 78.81%]).
- **Macro-F1 Score:** **0.7674**.
- **Critical Failure Mode 1 (False Positive Accusations):** **27.00% of authentic Real images (135 out of 500)** were incorrectly classified as fraudulent (37 as AI-generated, 98 as Manipulated).
- **Critical Failure Mode 2 (Mutual Real $\leftrightarrow$ Manipulated Confusion):** **166 mutual errors** between Real and Manipulated classes (98 Real predicted as Manipulated; 68 Manipulated predicted as Real).
- **Target Gap:** Shortfall of **-13.33 percentage points** against the project target of 90.00%.

The goal of Phase 3 is to design and implement **Experiment E**, a principled, regularized, and source-aware training strategy to bridge this generalization gap, suppress false positive accusations on authentic media, and resolve mutual Real $\leftrightarrow$ Manipulated confusion.

---

## 2. Technical Investigation: Root Causes of Overfitting

Analysis of the training telemetry from `kaggle_experiment_results/FalsifyX_Phase2_ExpB/experiment_summary.json` and the ablation runs (Experiments C and D) reveals five structural causes of overfitting:

```
Training & Validation Dynamics (Phase 2 Exp B Telemetry):
Epoch 1: Train Acc = 88.71% | Train Loss = 0.4593 | Val Loss = 0.3580 | Val F1 = 0.8925
Epoch 2: Train Acc = 92.19% | Train Loss = 0.2347 | Val Loss = 0.3507 | Val F1 = 0.8915
Epoch 3: Train Acc = 95.14% | Train Loss = 0.1452 | Val Loss = 0.3550 | Val F1 = 0.8989 [Peak Val F1]
Epoch 4: Train Acc = 96.87% | Train Loss = 0.0902 | Val Loss = 0.4236 | Val F1 = 0.8914 [Val Loss Divergence]
Epoch 5: Train Acc = 97.93% | Train Loss = 0.0596 | Val Loss = 0.4458 | Val F1 = 0.8969
Epoch 6: Train Acc = 98.74% | Train Loss = 0.0397 | Val Loss = 0.4601 | Val F1 = 0.8959 [Severe Memorization]
```

### 2.1 Cause 1: Zero Internal Transformer Dropout
In the current implementation (`training/image/image_model.py` and `scratch/kaggle_vit_finetuning_phase2.py`), the ViT backbone is instantiated with default TorchVision weights and `dropout=0.0`:
```python
self.vit = models.vit_b_16(weights=None, dropout=0.0)
```
Only the 2-layer MLP head contains dropout (`p=0.30`). When unfreezing the top 4 transformer blocks (layers 8, 9, 10, 11) plus LayerNorm, **28,353,024 backbone parameters** have zero stochastic regularization. The self-attention projection layers and feed-forward networks easily memorize microscopic training set textures.

### 2.2 Cause 2: Insufficient Weight Decay and Rapid Memorization
The AdamW optimizer used in Phase 2 applied `weight_decay=0.01` to the backbone and `weight_decay=0.001` to the MLP head. For fine-tuning a 28.5M-parameter subnetwork on 10,800 images, standard ViT regularization literature prescribes significantly stronger weight decay ($0.05$ to $0.10$) to penalize large weight norms that latch onto generator-specific high-frequency artifacts.

### 2.3 Cause 3: Deterministic Preprocessing and Zero Regularizing Augmentation
In Experiment B, `augment=False` was applied. The images were preprocessed strictly with:
$$\text{Resize}(256) \longrightarrow \text{CenterCrop}(224) \longrightarrow \text{ToTensor}() \longrightarrow \text{Normalize}()$$
Because every training sample was presented at the exact same crop position and scale across all 6 epochs, the model memorized pixel positions and background compositions rather than generalized forgery boundaries.

### 2.4 Cause 4: Overconfident Cross-Entropy Optimization (Lack of Label Smoothing)
Standard hard one-hot CrossEntropyLoss forces logits toward $\pm \infty$, driving training softmax probabilities to $>99.5\%$. When evaluated on unseen test distributions with natural compression or sensor noise, the model produces overconfident, erroneous predictions rather than calibrated uncertainties.

### 2.5 Cause 5: In-Domain Validation vs. Out-of-Domain Held-Out Shift
The Phase 2 validation set (900 images) was sampled randomly from `train-00000.parquet` and `train-00001.parquet`. Because training and validation images shared underlying web crawl sources, camera distributions, and generator prompt batches, validation metrics hovered near ~89.89% while held-out test data dropped to 76.67%.

---

## 3. Localization & Bounding Box Feasibility Investigation

Requirement 5 and 6 mandate inspecting the format, reliability, and feasibility of localized manipulation information.

### 3.1 Empirical Bounding Box Audit of OmniFake-SET Parquets

We executed an inspection of all 14,830 training-source records across `train-00000.parquet` and `train-00001.parquet`:

| Shard Identifier | Label | Row Count | Bounding Box Presence | Box Coordinate Format | Median Area (% of Image) | Mean Area (% of Image) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `train-00000.parquet` | `REAL` | 2,189 | **0 / 2,189 (100% None)** | — | — | — |
| `train-00000.parquet` | `FULL_SYNTHETIC` | 2,165 | **0 / 2,165 (100% None)** | — | — | — |
| `train-00000.parquet` | `TAMPERED` | 3,016 | **3,016 / 3,016 (100% Present)** | `[ymin, xmin, ymax, xmax]` in $[0, 1000]$ | **16.56%** | 30.20% |
| `train-00001.parquet` | `REAL` | 2,215 | **0 / 2,215 (100% None)** | — | — | — |
| `train-00001.parquet` | `FULL_SYNTHETIC` | 2,205 | **0 / 2,205 (100% None)** | — | — | — |
| `train-00001.parquet` | `TAMPERED` | 3,040 | **3,040 / 3,040 (100% Present)** | `[ymin, xmin, ymax, xmax]` in $[0, 1000]$ | **16.48%** | 30.12% |

### 3.2 The Fundamental Asymmetry: Tampered Area vs. Authentic Background

The quantitative distribution of tampered regions reveals a critical structural fact:
- **Median Tampered Area:** **16.56%** of total image area.
- **Small Localized Edits ($< 10\%$ area):** **42.18% of all tampered images** (1,272 / 3,016).
- **Subtle Edits ($< 5\%$ area):** **33.92% of all tampered images** (1,023 / 3,016).
- **Large Edits ($> 50\%$ area):** **25.13% of all tampered images** (758 / 3,016).

> [!CAUTION]
> **Forensic Hazard: The Danger of Naïve Patch Slicing**  
> In a typical manipulated image, **over 83% of the pixels are 100% authentic**. In one-third of tampered images, **over 95% of pixels are authentic**.  
> If an engineer naïvely divides a manipulated image into patches (e.g. $16 \times 16$ or $56 \times 56$ crops) and assigns the whole-image label `"Manipulated"` to every patch, the network is explicitly trained to associate authentic background textures (walls, trees, skin, skies) with manipulation. When deployed on authentic Real images, the network detects those same natural textures and falsely predicts `"Manipulated"`. This directly explains the **166 mutual errors** observed in the Phase 2 audit.

### 3.3 CenterCrop Spatial Clipping
We analyzed the intersection between the `Resize(256) -> CenterCrop(224)` window and all 3,016 tampered boxes:
- **Completely Inside Window:** 1,308 boxes (**43.37%**).
- **Partially Clipped by Border:** 1,707 boxes (**56.60%**).
- **Severely Clipped ($>50\%$ area lost):** 34 boxes (**1.13%**).
- **Completely Outside (100% lost):** 1 box (**0.03%**).

While CenterCrop rarely eliminates the manipulation completely, partial clipping truncates the boundary seam where the forensic manipulation artifacts reside.

---

## 4. Source-Aware Validation Strategy

To prevent the misleading validation optimism seen in Phase 2 (~89.89% val vs 76.67% test), Phase 3 introduces **Source-Aware Validation** constructed strictly from training-source Parquet shards without touching any test data.

### 4.1 Methodology
1. **Source Disjoint Partitioning:**
   - Shard 0 (`train-00000.parquet`, 7,370 records) and Shard 1 (`train-00001.parquet`, 7,460 records) represent distinct batches from the OmniFake-SET crawl.
   - Using perceptual hashing (`dHash` and `pHash`), we cluster images into connected semantic groups.
2. **Cluster-Preserving Split:**
   - Ensure that no perceptual cluster spanning Hamming distance $\le 4$ is split across the training and validation manifests.
   - For validation, sample 900 balanced images (300 Real, 300 AI, 300 Manipulated) from a dedicated subset of clusters within `train-00001.parquet`, while training exclusively on the remaining clusters across both shards.
3. **Benefit:**
   Validation loss and Macro-F1 will reflect generalization across unseen scenes and generator prompts, providing an accurate early indicator of test performance during Kaggle training.

---

## 5. Independent Test Vault Reservation & Zero Contamination

To adhere strictly to forensic protocol and prevent test leakage, future candidates must be evaluated on genuinely untouched data.

### 5.1 Status of Evaluation Datasets

| Dataset Split | Source Parquet | Total Records | Historical Status | Phase 3 Status |
| :--- | :--- | :---: | :--- | :--- |
| **Canonical Test** | `test-00000.parquet` | 450 | Evaluated in Phase 1 (Baseline: 71.78%) | **STRICTLY SEALED — NEVER USED** |
| **Extended Benchmark** | `test-00000.parquet` | 3,000 | Evaluated in Phase 1 (Baseline: 73.33%) | **STRICTLY SEALED — NEVER USED** |
| **Phase 2 Final Test Vault** | `test-00001.parquet` | 1,500 | Evaluated in Step 83 (Result: 76.67%) | **STRICTLY SEALED — NEVER USED** |
| **Remaining Untouched Pool** | `test-00001.parquet` | **2,994** | **NEVER EVALUATED — 100% UNTOUCHED** | **RESERVED FOR INDEPENDENT EVALUATION** |

### 5.2 Breakdown of Remaining Untouched Records in `test-00001.parquet`:
- **Real:** 880 untouched records.
- **Tampered (Manipulated):** 649 untouched records.
- **Full Synthetic (AI-generated):** 1,465 untouched records.
- **Total Untouched Pool:** **2,994 records**.

### 5.3 Phase 3 Independent Test Vault Reservation:
From this untouched pool of 2,994 records, we can pre-reserve a balanced **1,800-image Phase 3 Independent Test Vault**:
- **Class 0 (Real):** 600 records.
- **Class 1 (AI-generated):** 600 records.
- **Class 2 (Manipulated):** 600 records.
- **Sealing Rule:** This manifest will be generated and hashed (`SHA-256`), but **never accessed or evaluated** during Experiment E design, training, hyperparameter tuning, or validation. It will be unsealed only for final independent candidate auditing.

---

## 6. Specification of Experiment E (Regularized & Balanced Fine-Tuning)

Experiment E is specifically designed to eliminate the 5 root causes of overfitting while retaining the verified 3-class classification structure and Kaggle T4 compatibility.

### 6.1 Architectural & Regularization Changes

```mermaid
flowchart TD
    subgraph Input ["Image Input (224x224x3)"]
        A["Input Batch"]
    end

    subgraph Backbone ["Vision Transformer (ViT-B/16)"]
        B1["Layers 0..7: Frozen Backbone (Eval Mode)"]
        B2["Layers 8..11: Unfrozen Blocks + Dropout=0.10"]
        LN["Encoder LayerNorm: Unfrozen"]
        CLS["768-d CLS Token"]
    end

    subgraph Head ["Nonlinear MLP Classifier"]
        L1["Linear (768 -> 256)"]
        LN2["LayerNorm (256)"]
        ACT["GELU Activation"]
        DO["Dropout (p = 0.40)"]
        L2["Linear (256 -> 3)"]
    end

    subgraph Loss ["Loss & Regularization"]
        CE["CrossEntropyLoss (Label Smoothing = 0.05)"]
        OPT["AdamW (WD: Backbone=0.05, Head=0.02)"]
    end

    A --> B1 --> B2 --> LN --> CLS
    CLS --> L1 --> LN2 --> ACT --> DO --> L2
    L2 --> CE
    OPT -.-> B2
    OPT -.-> LN
    OPT -.-> Head
```

1. **Internal Backbone Dropout:**
   Enable `dropout=0.10` inside the ViT transformer blocks to prevent self-attention heads from memorizing fixed feature combinations:
   ```python
   self.vit = models.vit_b_16(weights=None, dropout=0.10)
   ```
2. **Enhanced MLP Head Dropout:**
   Increase dropout probability in `ImageMLPClassifier` from $0.30$ to $0.40$.
3. **Aggressive Weight Decay in AdamW:**
   Increase weight decay on unfrozen backbone layers from $0.01$ to **$0.05$**, and on the MLP head from $0.001$ to **$0.02$**.
4. **Differential Learning Rate Moderation:**
   - Backbone (layers 8..11 + LN): $\eta_{\text{backbone}} = 3.0 \times 10^{-6}$ (moderated from $5.0 \times 10^{-6}$ to slow down feature disruption).
   - Head (MLP): $\eta_{\text{head}} = 8.0 \times 10^{-5}$ (moderated from $1.0 \times 10^{-4}$).
   - Warmup: 1 epoch linear warmup, followed by Cosine Annealing decay down to $\eta_{\min} = 1.0 \times 10^{-7}$.
5. **Label Smoothing Regularization:**
   Apply `label_smoothing=0.05` in `nn.CrossEntropyLoss`. This prevents overconfident gradient signals ($p \to 1.0$), moderating the model's certainty on ambiguous boundaries and directly reducing false alarms on authentic images.
6. **Class-Balancing Loss Weights:**
   To penalize the observed 27% false alarm rate on authentic media without sacrificing manipulation recall, apply a balanced cost matrix:
   $$w = [w_{\text{Real}} = 1.15,\; w_{\text{AI}} = 1.00,\; w_{\text{Manip}} = 1.15]$$

### 6.2 Forensic & Spatial Data Augmentation Pipeline

To prevent spatial memorization and JPEG artifact over-reliance without destroying manipulation boundaries:
```python
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08),
    RandomJPEGCompression(quality_range=(45, 95), p=0.50),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.20),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

- **RandomResizedCrop (scale 0.85–1.0):** Preserves $\ge 85\%$ of the image area while shifting crop boundaries dynamically, ensuring the model sees different context windows around localized edits across epochs.
- **ColorJitter:** Prevents the network from associating slight white balance shifts or contrast tints with AI generators.
- **RandomJPEGCompression ($Q=45..95$):** Exposes the network to varied compression blocking artifacts so it does not overfit to specific quantization matrices.
- **GaussianBlur ($p=0.20$):** Softens microscopic high-frequency artifacts, discouraging the model from relying on camera-sensor noise quirks.

### 6.3 Validation-Loss Early Stopping

In Phase 2, training continued for 6 epochs even though validation loss diverged after Epoch 3. For Experiment E:
- **Primary Metric:** Validation Loss alongside Macro-F1.
- **Stopping Rule:** If validation loss fails to improve for **2 consecutive epochs** (`patience=2`), terminate training immediately and restore the checkpoint with the lowest validation loss that maintains high Macro-F1.
- **Maximum Epochs:** 10 epochs.

---

## 7. Kaggle T4 Hardware Compatibility & Memory Profiling

Experiment E is fully compatible with a single Kaggle Tesla T4 GPU instance:

| Parameter / Resource | Phase 2 Exp B (Measured) | Phase 3 Exp E (Projected) | Kaggle T4 Hardware Limit | Safety Margin |
| :--- | :---: | :---: | :---: | :---: |
| **GPU Model** | NVIDIA Tesla T4 | NVIDIA Tesla T4 | 1x NVIDIA Tesla T4 | Compatible |
| **Dedicated VRAM** | 16,160 MB | 16,160 MB | 16,160 MB | 100% |
| **Peak VRAM Allocated** | **1,150.7 MB (1.15 GB)** | **~1,450 MB (1.45 GB)** | 16,160 MB | **>14.7 GB (91%) Free** |
| **Batch Size (Per Step)** | 16 images | 16 images | — | Verified stable |
| **Gradient Accumulation** | 2 steps | 2 steps | — | Effective batch: 32 |
| **Mixed Precision** | `torch.cuda.amp` (FP16) | `torch.cuda.amp` (FP16) | Native Tensor Cores | Optimized |
| **DataLoader Workers** | 2 workers | 2 workers | 2–4 CPU vCPUs | No CPU bottleneck |
| **Epoch Duration** | ~70.2 seconds | ~75–80 seconds | — | ~12–15 min total run |
| **Checkpoint Size** | 328 MB (`.pth`) | 328 MB (`.pth`) | 20 GB Disk | Ample disk space |

---

## 8. Step-by-Step Implementation Roadmap

```mermaid
flowchart TD
    S1["Step 1: Manifest Auditing & Source-Aware Splitting<br/>(Cluster-aware train_10800 & val_900 from train parquets)"]
    S2["Step 2: Pre-Reserve Independent Test Vault<br/>(1,800 images from test-00001 untouched pool, sealed & hashed)"]
    S3["Step 3: Construct Experiment E Training Script<br/>(scratch/kaggle_vit_finetuning_phase3_exp_e.py)"]
    S4["Step 4: Package Kaggle T4 Bundle & Verify SHA-256<br/>(kaggle_packages/falsifyx_phase3_exp_e_bundle.zip)"]
    S5["Step 5: User Kaggle T4 Execution & Output Ingestion<br/>(Train on Kaggle, download checkpoint and telemetry)"]
    S6["Step 6: Source-Aware Diagnostic Verification<br/>(Audit val loss, F1, and Real-to-Manip confusion)"]
    S7["Step 7: Independent Evaluation Audit<br/>(Single-pass evaluation on sealed 1,800-image vault)"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
```

### Stage 1: Manifest Preparation & Source-Aware Validation Setup
- Verify that `train_manifest_10800.csv` and `val_manifest_900.csv` maintain strict perceptual cluster isolation.
- Generate and seal the **Phase 3 Independent Test Vault Manifest** (1,800 images: 600 Real, 600 AI, 600 Manipulated) from the 2,994 untouched records in `test-00001.parquet`.
- Compute and record SHA-256 digests for all manifests.

### Stage 2: Script Implementation (`scratch/kaggle_vit_finetuning_phase3_exp_e.py`)
- Implement `EnhancedViTClassifier` with configurable `backbone_dropout=0.10` and `mlp_dropout=0.40`.
- Implement `RandomResizedCrop(224, scale=(0.85, 1.0))` and Gaussian Blur transforms.
- Implement `nn.CrossEntropyLoss(weight=[1.15, 1.0, 1.15], label_smoothing=0.05)`.
- Configure AdamW with `backbone_lr=3e-6`, `backbone_wd=0.05`, `head_lr=8e-5`, `head_wd=0.02`.
- Enforce validation-loss early stopping (`patience=2`).

### Stage 3: Bundle Packaging & Checksum Verification
- Package training images, validation images, manifests, candidate warm-start checkpoint, and the Phase 3 training script into `kaggle_packages/falsifyx_phase3_exp_e_bundle.zip`.
- Verify bundle integrity and compute SHA-256.

### Stage 4: Execution on Kaggle T4
- User runs the standalone training script on Kaggle with GPU acceleration enabled.
- Collect `best_exp_e.pth`, `latest_checkpoint.pth`, and `experiment_summary.json`.

### Stage 5: Post-Training Diagnostic & Independent Vault Audit
- Ingest results into local workspace.
- Check whether training accuracy was controlled ($< 94\%$) and validation loss stayed flat or improved.
- If diagnostic criteria pass, execute single-pass evaluation on the sealed 1,800-image Phase 3 Independent Test Vault.

---

## 9. Baseline Comparison & Target Metrics

| Evaluation Benchmark | Phase 13A Production MLP | Phase 1 Exp B Candidate | Phase 2 Exp B Candidate | Phase 3 Exp E (Projected Target) |
| :--- | :---: | :---: | :---: | :---: |
| **Training Images** | 3,000 | 3,000 | 10,800 | **10,800** |
| **Unfrozen Blocks** | Linear Head only | Top 4 + MLP | Top 4 + MLP | **Top 4 + MLP** |
| **Backbone Dropout** | 0.0 | 0.0 | 0.0 | **0.10** |
| **MLP Head Dropout** | 0.30 | 0.30 | 0.30 | **0.40** |
| **Weight Decay (Backbone)** | 0.01 | 0.01 | 0.01 | **0.05** |
| **Data Augmentation** | None | None | None | **RRC + JPEG + Blur + Jitter** |
| **Label Smoothing** | 0.0 | 0.0 | 0.0 | **0.05** |
| **Validation Loss Minima** | 0.521 | 0.334 | 0.3507 (diverged to 0.460) | **$\le 0.320$ (non-diverging)** |
| **Validation Accuracy** | 76.22% | 88.22% | 89.89% | **$\ge 88.00\%$ (Source-Aware)** |
| **Test Benchmark Set** | Canonical Test (N=450) | Canonical Test (N=450) | Final Test Vault (N=1,500) | **Independent Vault (N=1,800)** |
| **Held-Out Test Accuracy** | 71.78% | 71.78% | 76.67% | **Targeting $\ge 82.00\%$ toward $90\%$** |
| **False-Positive Fake Rate** | 30.67% | 29.33% | 27.00% | **Targeting $\le 15.00\%$** |
| **Real $\leftrightarrow$ Manip Errors**| 48 / 450 (10.7%) | 42 / 450 (9.3%) | 166 / 1500 (11.1%) | **Targeting $< 6.0\%$** |

> [!NOTE]
> Progress toward 90% accuracy is an empirical investigation. True forensic generalization is constrained by domain shift and localized pixel ratios. Target metrics above are research benchmarks to guide optimization, not guaranteed claims. All final metrics will be determined exclusively by measured post-evaluation data.
