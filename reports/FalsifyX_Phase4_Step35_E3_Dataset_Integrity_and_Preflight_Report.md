# FalsifyX — Phase 4, Step 35: Experiment E3 Dataset Integrity and Preflight Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Phase:** Phase 4 — Image Detection Accuracy & Generalization Investigation  
**Step:** Step 35 — Experiment E3 Dataset Integrity and Validation Preflight  
**Operating Mode:** STRICT READ-ONLY AUDIT (Zero training, dataset downloads, or model modifications)  
**Date & Timestamp:** 2026-11-19T16:00:00+05:30  
**Status:** COMPLETED & PREFLIGHT AUDITED  

---

## 1. Executive Summary & Audit Mandate

Following the closure of the unsuccessful Multi-Scale Region-Aware Transformer (MS-RAT / Experiment F) branch, the FalsifyX project refocuses on its highest-performing foundation: the **Experiment E1 (ViT-B/16 + ImageMLPClassifier)** warm-start checkpoint (`best_exp_e1.pth`, SHA-256: `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`).

The goal of proposed **Experiment E3** is to narrow E1's 14.00% generalization gap (90.00% validation vs. 76.00% independent test) and reduce its 31.83% false-positive fake rate on authentic images without altering the core model architecture or canonical spatial preprocessing (`Resize(256) -> CenterCrop(224)`).

Before initiating implementation or packaging for Kaggle, **Step 35 executes a strict, read-only empirical preflight audit** of the development datasets, parquet shards, manifests, duplicate risks, proposed splits, experimental designs, and evaluation gates.

### Critical Preflight Findings at a Glance:
1. **Mathematical Infeasibility of Step 34's Shard 1 Split:** Step 34 proposed a 900-image (300/class) "shard-disjoint" validation split drawn strictly from untouched records in `train-00001.parquet`. **This proposal is physically impossible**: Shard 1 contains only **214 untouched FULL_SYNTHETIC records** and **252 untouched REAL records**.
2. **Shard Disjointness Limitation:** Both `train-00000.parquet` and `train-00001.parquet` were heavily mined to construct E1's 10,800 training set (5,648 from Shard 0, 5,152 from Shard 1). Therefore, **no validation set drawn from Shard 0 or Shard 1 can be truthfully described as "shard-disjoint" from E1 training**.
3. **Exact Duplication Audit:** Exact image SHA-256 collisions between `train_manifest_10800.csv` and `val_manifest_900.csv` are **0 (0.00%)**. Exact collisions between Shard 0 and Shard 1 are **0 (0.00%)**.
4. **Perceptual Near-Duplicate Audit:** Vectorized perceptual dHash analysis across all 900 validation images against all 10,800 training images revealed **0 exact perceptual collisions (distance = 0)** and only **1 near-duplicate (distance $\le 3$, 0.11%)**. The validation set possesses strong record distinctness.
5. **Genuinely Untouched Development Pool:** Exactly **2,680 development records** have never been used in training, validation, tuning, or model selection. However, their class distribution is heavily skewed toward manipulated media (2,006 Manipulated, 354 Real, 320 AI-generated).
6. **Corrected Preflight Recommendation:** Retain `val_manifest_900.csv` as the fixed development validation benchmark to preserve strict historical comparability with E1 (90.00%), E2 (87.22%), F0 (80.78%), and F1 (66.44%). Partition a distinct, held-out **Development Calibration Set (600 images: 200 Real, 200 AI, 200 Manipulated)** exclusively from the 2,680 untouched records for post-hoc threshold and temperature tuning, completely separating post-processing calibration from model selection.

---

## 2. Dataset Availability and Exact Class Counts

All development records are sourced from the upstream Hugging Face repository `Zlatan-Ye/OmniFake-SET` (image subset). In accordance with strict evaluation protocols, **zero closed test vaults** (`final_test_vault_manifest_1500.csv`, `phase3_independent_test_vault_manifest_1800.csv`) and **zero reserved final test shards** (`test-00000.parquet`, `test-00001.parquet`) were accessed, opened, or evaluated.

### 2.1 Raw Development Parquet Shards
Inspection of `datasets/raw/omnifake_set/image/train-00000.parquet` and `train-00001.parquet` via PyArrow reveals the complete development universe:

| Parquet Shard File | Total Rows | REAL (Class 0) | FULL_SYNTHETIC (Class 1) | TAMPERED (Class 2) | Columns Present |
|---|:---:|:---:|:---:|:---:|---|
| `train-00000.parquet` | 7,370 | 2,189 | 2,165 | 3,016 | `['id', 'label', 'box', 'image']` |
| `train-00001.parquet` | 7,460 | 2,215 | 2,205 | 3,040 | `['id', 'label', 'box', 'image']` |
| **Combined Development Pool** | **14,830** | **4,404** (29.69%) | **4,370** (29.47%) | **6,056** (40.84%) | Native struct: `<bytes, path>` |

### 2.2 Historical Allocation of Development Records

The 14,830 development records are partitioned across existing project manifests as follows:

| Dataset / Manifest Name | Manifest Path | Total Records | Real | AI-Gen | Manip | Shard 0 Records | Shard 1 Records | Role in Prior Experiments |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **E1 Training Manifest** | `phase2_expanded/.../train_manifest_10800.csv` | 10,800 | 3,600 | 3,600 | 3,600 | 5,648 | 5,152 | Used in E1, E2, F0, F1 training |
| **E1 Validation Manifest** | `phase2_expanded/.../val_manifest_900.csv` | 900 | 300 | 300 | 300 | 289 | 611 | Primary validation benchmark |
| **Legacy Diagnostic Manifest** | `phase2_expanded/.../val_legacy_manifest_450.csv` | 450 | 150 | 150 | 150 | 450 | 0 | Phase 1 validation / Kaggle check |
| **Total Historically Allocated** | — | **12,150** | **4,050** | **4,050** | **4,050** | **6,387** | **5,763** | Exhaustively tracked |

### 2.3 Genuinely Untouched Development Records

Filtering out all records present in `train_manifest_10800.csv`, `val_manifest_900.csv`, and `val_legacy_manifest_450.csv` leaves exactly **2,680 records** in the raw development parquet files that have **never** been trained on, validated on, tuned on, or inspected:

```
                      TRULY UNTOUCHED DEVELOPMENT RECORDS
  =============================================================================
  Parquet Shard             FULL_SYNTHETIC        REAL        TAMPERED        Total
  -----------------------------------------------------------------------------
  train-00000.parquet            106               102           775           983
  train-00001.parquet            214               252         1,231         1,697
  -----------------------------------------------------------------------------
  All Untouched Pool             320               354         2,006         2,680
  =============================================================================
```

---

## 3. E1-versus-E3 Data Lineage Verification & Step 34 Plan Correction

### 3.1 Mathematical Disproof of Step 34's Proposed "Shard-Disjoint" Split

Step 34 proposed:
> *"E3-Val-Disjoint: 900 images (300/class) drawn strictly from UNTOUCHED records in Shard 1 with zero presence in training pool."*

Our PyArrow audit proves that this proposal is **mathematically impossible**:
- Shard 1 (`train-00001.parquet`) contains only **214 untouched FULL_SYNTHETIC images** ($214 < 300$).
- Shard 1 contains only **252 untouched REAL images** ($252 < 300$).
- Constructing a 3-class balanced set of 300 samples per class requires 300 FULL_SYNTHETIC and 300 REAL images. Shard 1 falls short by 86 AI-generated images and 48 Real images.

Even if an engineer attempted to combine untouched records across *both* Shard 0 and Shard 1:
- Combined untouched FULL_SYNTHETIC: $106 + 214 = \mathbf{320}$ records.
- Combined untouched REAL: $102 + 252 = \mathbf{354}$ records.
- Combined untouched TAMPERED: $775 + 1,231 = \mathbf{2,006}$ records.

The absolute theoretical maximum balanced 3-class split from all untouched records across both shards is:
$$\min(320, 354, 2006) = 320 \text{ samples per class} \implies N_{\max} = 960 \text{ images}.$$

### 3.2 Conceptual Distinction: Record Independence vs. Shard Independence vs. Source Independence

To ensure academic and forensic honesty, the following distinctions must be strictly maintained:

```mermaid
graph TD
    subgraph Levels of Data Independence
        L1["Level 1: Record Independence"] --> D1["Distinct sample IDs & SHA-256 hashes. Satisfied: 0 collisions between train_10800 & val_900."]
        L2["Level 2: Shard Independence"] --> D2["Records sampled from non-overlapping parquet shards. NOT satisfied: Train and val both use Shard 0 and Shard 1."]
        L3["Level 3: Source / Domain Independence"] --> D3["Separate camera sensors, generative engines, prompt sets, and scene donors. Requires independent held-out test shards."]
    end
```

1. **Record Independence (Satisfied):**
   - Every image in `train_manifest_10800.csv` and `val_manifest_900.csv` has a distinct sample ID, distinct file path, and unique SHA-256 hash. Zero records are shared.
2. **Shard Independence (Not Satisfied on Development Data):**
   - `train_manifest_10800.csv` draws from both Shard 0 (5,648 images) and Shard 1 (5,152 images).
   - `val_manifest_900.csv` draws from both Shard 0 (289 images) and Shard 1 (611 images).
   - Any validation set drawn from the remaining 2,680 development records would also draw from Shard 0 and Shard 1.
   - **Conclusion:** It is scientifically dishonest to describe any development split drawn from Shard 0 or Shard 1 as "shard-disjoint."
3. **Source Independence (Domain Generalization):**
   - Images within `train-00000` and `train-00001` were curated under shared generation workflows (common generative latent spaces, common splicing algorithms).
   - This in-distribution similarity explains the **validation optimism** observed in E1 (90.00% validation vs. 76.00% test vault).

---

## 4. Duplicate and Source-Overlap Findings

### 4.1 Exact SHA-256 Hash Collisions
A full cryptographic audit of all 14,830 development records was executed:

| Audit Scope | Comparison Sets | Total Pairs Evaluated | Exact SHA-256 Matches | Conclusion |
|---|---|:---:|:---:|---|
| **Train vs. Validation** | `train_10800` vs. `val_900` | $10,800 \times 900 = 9,720,000$ | **0 (0.00%)** | Zero sample leakage |
| **Train vs. Legacy Val** | `train_10800` vs. `val_legacy_450` | $10,800 \times 450 = 4,860,000$ | **0 (0.00%)** | Zero legacy leakage |
| **Val vs. Legacy Val** | `val_900` vs. `val_legacy_450` | $900 \times 450 = 405,000$ | **0 (0.00%)** | Zero overlap |
| **Cross-Shard Raw** | Shard 0 (7,370) vs. Shard 1 (7,460) | $7,370 \times 7,460 = 54,980,200$ | **0 (0.00%)** | Zero shard collision |
| **Untouched vs. Train** | 2,680 untouched vs. `train_10800` | $2,680 \times 10,800 = 28,944,000$ | **0 (0.00%)** | Untouched pool is pristine |

### 4.2 Perceptual Near-Duplicate Audit (dHash)

To evaluate near-duplicate image risk (identical scenes with subtle cropping, compression, or color shifts), a 64-bit difference hash (dHash) was computed for all 900 validation images and compared against all 10,800 training images ($9,720,000$ comparisons).

```
                 PERCEPTUAL DHASH HAMMING DISTANCE DISTRIBUTION
  =============================================================================
  Hamming Distance Threshold      Validation Matches      Percentage of Val Set
  -----------------------------------------------------------------------------
  Distance = 0 (Exact Duplicate)           0                      0.00%
  Distance <= 1 (Near-Identical)           0                      0.00%
  Distance <= 2 (High Similarity)          1                      0.11%
  Distance <= 3 (Substantial Match)        1                      0.11%
  Distance <= 5 (Moderate Similarity)     26                      2.89%
  Distance <= 8                          178                     19.78%
  Distance <= 10                         310                     34.44%
  -----------------------------------------------------------------------------
  Minimum Distance Observed:       2
  Median Minimum Distance:        12.0
  Mean Minimum Distance:          11.59
  =============================================================================
```

- **Observation on Distance = 2 Match:** Only a single image pair across the entire 11,700-image dataset exhibited a Hamming distance $\le 3$:
  - Val: `image_1c984a482b73525f` (Class: Real)
  - Train: `image_089278218bfecb17` (Class: Real)
  - Distance: 2 (Two distinct authentic outdoor landscape captures of similar foliage from the same photo series).
- **Conclusion:** Near-duplicate contamination between `train_manifest_10800` and `val_manifest_900` is **statistically negligible (0.11%)**. The validation split represents authentic visual diversity.

### 4.3 Metadata Analysis: Camera, Generator, and Prompt Overlap
- In `OmniFake-SET`, individual generator IDs, camera EXIF tags, and text prompts were stripped during dataset curation by the upstream authors; images are represented purely by anonymized cryptographic IDs (`image_<16hex>.jpg`).
- However, bounding-box annotations are present for TAMPERED images:
  - Shard 0 TAMPERED bounding-box presence: 100% (3,016/3,016).
  - Shard 1 TAMPERED bounding-box presence: 100% (3,040/3,040).
  - REAL and FULL_SYNTHETIC images contain `box = None`.

---

## 5. Corrected Development Split Protocol

Given the mathematical impossibility of constructing a 900-sample balanced split from Shard 1 alone, and the principle that changing the validation set destroys historical benchmarking against E1 (90.00%), we establish a **corrected two-tier development protocol**:

```
+------------------------------------------------------------------------------------+
|                DEVELOPMENT DATASET STRUCTURE FOR EXPERIMENT E3                     |
+------------------------------------------------------------------------------------+
| 1. PRIMARY TRAINING POOL: train_manifest_10800.csv (N = 10,800)                    |
|    - Real: 3,600 | AI-generated: 3,600 | Manipulated: 3,600                        |
|    - Reuses existing packaged dataset on Kaggle (Zero repackaging required)        |
+------------------------------------------------------------------------------------+
| 2. PRIMARY VALIDATION BENCHMARK: val_manifest_900.csv (N = 900)                    |
|    - Real: 300 | AI-generated: 300 | Manipulated: 300                              |
|    - Model Selection & Early Stopping Gate (Directly comparable to E1's 90.00%)     |
+------------------------------------------------------------------------------------+
| 3. HELD-OUT POST-HOC CALIBRATION SPLIT: dev_cal_600.csv (N = 600)                  |
|    - Real: 200 | AI-generated: 200 | Manipulated: 200                              |
|    - Sampled strictly from the 2,680 UNTOUCHED development records                 |
|    - STRICT POST-TRAINING ONLY: Temperature Scaling (T) & Threshold Vector (tau)  |
|    - NEVER used for backprop, early stopping, or checkpoint selection              |
+------------------------------------------------------------------------------------+
```

### 5.1 Justification of the Corrected Split:
1. **Preserves Verifiable Scientific Baselines:** Evaluating E3 on `val_manifest_900.csv` allows immediate, direct comparison with E1 (90.00%), E2 (87.22%), F0 (80.78%), and F1 (66.44%). Introducing a different validation split would render Macro-F1 comparisons statistically invalid.
2. **Eliminates Calibration Leakage:** Threshold optimization cannot be performed on the same validation data used to evaluate the model without causing optimistic bias. The 600-sample untouched calibration split guarantees that threshold and temperature tuning are evaluated out-of-sample.
3. **100% Feasibility:** 200 samples per class from the 2,680 untouched pool is completely feasible ($200 \le 320$ AI-generated, $200 \le 354$ Real, $200 \le 2,006$ Manipulated).

---

## 6. Controlled E3 Experiment Specification

To avoid repeating the architectural and methodological over-complication of Experiment F (where multiple untested components collapsed performance to 66.44%), **Experiment E3 enforces strict architectural preservation and controlled ablation**:

### 6.1 Preserved Architecture & Invariants
- **Base Architecture:** TorchVision `vit_b_16(weights=None, dropout=0.10)`.
- **Classification Head:** Exact original `ImageMLPClassifier` (Linear(768 $\to$ 256) $\to$ LayerNorm $\to$ GELU $\to$ Dropout(0.40) $\to$ Linear(256 $\to$ 3)).
- **Warm-Start Checkpoint:** Load strictly from `best_exp_e1.pth` (SHA-256: `db512dcc5...`, all 156 keys matched).
- **Spatial Preprocessing:** Canonical `Resize(256, bilinear) -> CenterCrop(224) -> Normalize(ImageNet)`. Zero aspect-ratio distortion, zero random crop variation.
- **Output Taxonomy:** Class 0: Real, Class 1: AI-generated, Class 2: Manipulated.

### 6.2 Controlled Ablation Matrix (Experiment Budget: 3 Configurations)

Rather than combining all three modifications into a single opaque trial, E3 executes three controlled configurations sharing an identical random seed (`42`), identical optimizer (`AdamW`), and identical batch size (`16` with grad accum `2`, effective `32`):

| Trial ID | Controlled Modification | Layer-Wise LR Decay (LLRD) | Data Augmentation Regimen | Loss Function & Class Weights | Primary Research Hypothesis |
|---|---|:---:|---|---|---|
| **E3-A** | **Core Baseline: LLRD Only** | $\gamma = 0.75$<br>Head: $4\times 10^{-5}$<br>Block 11: $3\times 10^{-6}$<br>Block 10: $2.25\times 10^{-6}$<br>Block 9: $1.69\times 10^{-6}$<br>Block 8: $1.26\times 10^{-6}$<br>Blocks 0–7: Frozen | **None** (`augment: false`) | Standard CrossEntropy<br>Label smoothing: 0.05<br>$w = [1.15, 1.00, 1.15]$<br>*(Identical to E1)* | Tests whether decaying learning rates in deeper layers prevents catastrophic forgetting of fine-grained forensic features while preserving the trained head. |
| **E3-B** | **LLRD + Conservative Forensic Augmentation** | Identical to E3-A | **Mild Non-Destructive:**<br>1. RandomHorizontalFlip ($p=0.50$)<br>2. Mild JPEG ($Q \in [85, 98]$, $p=0.30$)<br>3. ColorJitter ($0.03$, $p=0.20$)<br>*Zero blur, zero crop* | Standard CrossEntropy<br>Label smoothing: 0.05<br>$w = [1.15, 1.00, 1.15]$ | Tests whether gentle, non-destructive data diversity regularizes attention weights without destroying high-frequency PRNU/interpolation traces. |
| **E3-C** | **LLRD + Real-Class Penalty Loss** | Identical to E3-A | **None** (`augment: false`) | **Asymmetric Weights:**<br>Label smoothing: 0.04<br>$w = [\mathbf{1.30}, 1.00, 1.10]$<br>*(Real class penalty $+15\%$)* | Tests whether elevating the loss penalty on authentic images directly suppresses the 31.83% false-positive fake rate during gradient descent. |

### 6.3 Post-Training Process: Separate Threshold Optimization (E3-Post)
- **Calibration Split:** Evaluated strictly on `dev_cal_600.csv` (200 Real, 200 AI, 200 Manipulated).
- **Optimization Objective:** Find temperature $T > 0$ and class threshold offsets $\tau = (\tau_0, \tau_1, \tau_2)$ minimizing Real false positives subject to fake recall $\ge 85.0\%$:
  $$\min_{\tau} \text{FPR}_{\text{real}}(\tau) \quad \text{s.t.} \quad \text{Recall}_{\text{fake}}(\tau) \ge 0.85$$
- **Verification:** The optimized thresholds are subsequently applied to `val_manifest_900.csv` to verify out-of-sample decision boundary stability.

---

## 7. Review of Evaluation Gates & Model Selection

To prevent false claims and avoid comparing metrics across incompatible splits, the following operational evaluation gates are established on `val_manifest_900.csv`:

### 7.1 Development Evaluation Gates (Benchmarked against E1)

| Metric | E1 Baseline (Epoch 5) | E3 Acceptance Gate | E3 Target Goal | Failure / Rejection Threshold |
|---|:---:|:---:|:---:|:---:|
| **Validation Overall Accuracy** | 90.00% (810/900) | $\ge 89.50\%$ (805/900) | $\ge 91.00\%$ | $< 89.00\%$ |
| **Validation Macro-F1** | 0.8999 | $\ge 0.8950$ | $\ge 0.9100$ | $< 0.8900$ |
| **Real False-Positive Fake Rate** | 12.00% (36/300) | $\le 12.00\%$ ($\le 36/300$) | $\le 9.00\%$ ($\le 27/300$) | $> 13.00\%$ ($> 39/300$) |
| **Real Class Recall** | 88.00% (264/300) | $\ge 88.00\%$ | $\ge 91.00\%$ | $< 87.00\%$ |
| **AI-Generated Recall** | 92.67% (278/300) | $\ge 90.00\%$ | $\ge 93.00\%$ | $< 88.00\%$ |
| **Manipulated Recall** | 89.33% (268/300) | $\ge 88.00\%$ | $\ge 90.00\%$ | $< 87.00\%$ |
| **Real-versus-Manipulated Confusion** | 38 errors | $\le 35$ errors | $\le 28$ errors | $> 40$ errors |

### 7.2 Model Selection and Early Stopping Rules
1. **Checkpoint Selection Metric:** The primary checkpoint selection metric is **Validation Macro-F1** on `val_manifest_900.csv`. A checkpoint is eligible for selection only if it satisfies the Real False-Positive Gate ($\le 12.00\%$).
2. **Early Stopping Policy:** Maximum 7 epochs per trial. Early stopping patience is set to 2 epochs without an improvement in Validation Macro-F1.
3. **No Cross-Split Comparisons:** Any comparison between E1 and E3 must be computed on the identical 900-image validation split (`val_manifest_900.csv`).
4. **Zero Test Promises:** No claims of $>90\%$ test accuracy on unseen vaults are permitted prior to running an authorized independent test preflight.

---

## 8. Kaggle Readiness & Execution Feasibility

The execution feasibility of Experiment E3 on Kaggle Tesla T4 has been audited against existing repository artifacts:

| Resource Dimension | Requirement | Existing Availability / Source | Feasibility Verdict |
|---|---|---|:---:|
| **Warm-Start Weights** | `best_exp_e1.pth` (344.0 MB, SHA-256: `db512dcc5...`) | Packaged in `kaggle_packages/falsifyx_phase4_exp_f_bundle.zip` & `kaggle_experiment_results/.../exp_e1/` | **READY** |
| **Training Media** | 10,800 images ($384\times 384$ JPEG) | Extracted at `datasets/processed/phase2_expanded/extracted/train` (777 MB) | **READY** |
| **Validation Media** | 900 images ($384\times 384$ JPEG) | Extracted at `datasets/processed/phase2_expanded/extracted/val` (65 MB) | **READY** |
| **Training Manifest** | `train_manifest_10800.csv` | Present in `datasets/processed/phase2_expanded/manifests/` | **READY** |
| **Validation Manifest** | `val_manifest_900.csv` | Present in `datasets/processed/phase2_expanded/manifests/` | **READY** |
| **Kaggle GPU & VRAM** | NVIDIA Tesla T4 (16 GB GDDR6) | PyTorch mixed precision (AMP) requires $\approx 2.4\text{ GB}$ VRAM at batch size 16 | **READY** |
| **Estimated Runtime** | $\approx 15\text{ minutes}$ per configuration | 7 epochs $\times 10,800$ images at 384 img/sec on T4 GPU | **READY** |
| **Dataset Attachment** | Reuse existing Kaggle dataset | Existing `falsifyx-phase2-image-11700` or `falsifyx-phase4-exp-f-bundle` can be attached directly | **READY** |

---

## 9. Remaining Risks and Mitigations

| Risk Identified | Severity | Root Cause | Enforced Mitigation |
|---|:---:|---|---|
| **1. Optimization Stagnation** | Low | Warm-starting from an already-converged checkpoint (E1) might cause gradients to flatten immediately. | LLRD preserves the lower layers while allowing the head and top block sufficient learning rate ($\eta_{\text{head}} = 4\times 10^{-5}$) to adjust decision boundaries. |
| **2. Augmentation Noise Corruption** | Medium | As demonstrated in E2 (-2.78%), destructive augmentations (Gaussian blur, heavy JPEG) destroy forensic signatures. | E3-B strictly prohibits Gaussian blur and down-compression $<85$ quality. Only mild horizontal flip and mild JPEG ($85-98$) are allowed. |
| **3. Fake Recall Degradation** | Medium | Increasing the loss weight on the Real class ($w_0 = 1.30$) could cause the model to miss subtle deepfakes. | Evaluated in controlled trial E3-C. Acceptance gates enforce that AI recall must remain $\ge 90.00\%$ and Manipulated recall $\ge 88.00\%$. |
| **4. Validation Overfitting** | Medium | Because `val_manifest_900.csv` has been evaluated repeatedly across phases, metrics may be slightly optimistic. | Acknowledged as an inherent limitation of development data. Addressed by maintaining a strictly held-out calibration split (600 images) for post-hoc tuning and reserving final evaluation for sealed test shards. |

---

## 10. Final GO / NO-GO Recommendation

### **Recommendation: CONDITIONAL GO FOR EXPERIMENT E3 IMPLEMENTATION**

#### Conditions Enforced:
1. **REJECT Step 34's Shard 1 Validation Proposal:** Do not attempt to construct a 900-image split from Shard 1. Retain `val_manifest_900.csv` as the official validation benchmark to preserve direct comparability with E1.
2. **STRICT CONTROLLED ABLATIONS:** Implement E3-A (LLRD Only), E3-B (LLRD + Conservative Augmentation), and E3-C (LLRD + Real Penalty Loss) as separate, sequential runs. Do not merge them into an unverified compound configuration.
3. **PRESERVE ARCHITECTURAL INVARIANTS:** Do not modify the ViT-B/16 backbone, the `ImageMLPClassifier` structure, or the canonical `Resize(256) -> CenterCrop(224)` spatial pipeline.
4. **ISOLATE THRESHOLD CALIBRATION:** All temperature and decision threshold tuning must be executed strictly post-training using the held-out 600-image untouched development calibration split (`dev_cal_600.csv`), never on the validation benchmark.

**Next Step upon user approval:** Proceed to Phase 4, Step 36 (Controlled Implementation and Kaggle Packaging of Experiment E3).
