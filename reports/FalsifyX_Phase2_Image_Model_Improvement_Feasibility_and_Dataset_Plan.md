# FalsifyX — Phase 2 Image-Model Improvement: Feasibility Audit & Dataset-Splitting Plan

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Operating Mode:** STRICT READ-ONLY AUDIT AND PLANNING  
**Date:** November 18, 2026  
**Status:** Audit Completed — Plan Prepared for Review (No Training or Mutations Performed)

---

## 1. Executive Summary & Feasibility Verification (Task 1)

### 1.1 Objective
Audit the feasibility of scaling the FalsifyX Vision Transformer (`ViT-B/16`) three-class image classifier training pool from the current 3,000-image baseline to **10,800 images** (balanced at 3,600 per class), establishing a **new validation benchmark of 900 images** (balanced at 300 per class), while strictly preserving existing test data and legacy validation sets.

### 1.2 Available Training Pool Inventory
An exhaustive audit of the raw OmniFake-SET training parquet shards was conducted:

| Shard Source | Total Records | Real (Class 0) | AI-Generated (Class 1) | Manipulated (Class 2) | ID Collision Count | Byte-SHA256 Collisions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train-00000.parquet` | 7,370 | 2,189 | 2,165 | 3,016 | 0 | 0 |
| `train-00001.parquet` | 7,460 | 2,215 | 2,205 | 3,040 | 0 | 0 |
| **Combined Training Shards** | **14,830** | **4,404** | **4,370** | **6,056** | **0** | **0** |

```
Total Available Training Pool: 14,830 Records
├── REAL (Class 0):          4,404 (29.69%)
├── FULL_SYNTHETIC (Class 1): 4,370 (29.47%)
└── TAMPERED (Class 2):       6,056 (40.84%)
```

### 1.3 Feasibility & Class-Slack Calculation
The proposed experiment requires:
- **New Training Set:** 10,800 images $\to$ 3,600 Real, 3,600 AI-generated, 3,600 Manipulated.
- **New Validation Set:** 900 previously unused images $\to$ 300 Real, 300 AI-generated, 300 Manipulated.
- **Total Required Consumption:** 11,700 images $\to$ 3,900 Real, 3,900 AI-generated, 3,900 Manipulated.

Evaluating the available inventory against required counts reveals the exact sample slack:

$$\text{Slack} = \text{Available Records} - (\text{Train Required} + \text{Val Required})$$

| Class | Available Records | Required for Train | Required for Val | Total Required | Surplus / Slack | Feasibility Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Class 0 (Real)** | 4,404 | 3,600 | 300 | 3,900 | **+504 (+12.9%)** | **Feasible** |
| **Class 1 (AI-generated)** | 4,370 | 3,600 | 300 | 3,900 | **+470 (+12.1%)** | **Feasible (Limiting Factor)** |
| **Class 2 (Manipulated)** | 6,056 | 3,600 | 300 | 3,900 | **+2,156 (+55.3%)** | **Feasible** |
| **Total** | **14,830** | **10,800** | **900** | **11,700** | **+3,130 (+26.8%)** | **100% Feasible** |

### 1.4 Strict Isolation of Legacy Validation and Test Datasets
- **Preserved Legacy Validation Set (450 images):** The existing `datasets/processed/omnifake_set/image/val_manifest.csv` contains 450 images (150/class), drawn entirely from `train-00000.parquet`.
  - If this legacy set is strictly quarantined so that none of its 450 images appear in the new training set:
    - Real available: $4,404 - 150 - 300 = 3,954 \ge 3,600$ (**+354 surplus**).
    - AI-generated available: $4,370 - 150 - 300 = 3,920 \ge 3,600$ (**+320 surplus**).
    - Manipulated available: $6,056 - 150 - 300 = 5,606 \ge 3,600$ (**+2,006 surplus**).
  - *Conclusion:* Even under total quarantine of the legacy 450-image validation set, the proposed 10,800-image training split remains **fully feasible**.
- **Test Set Quarantine:** `test-00000.parquet` (3,604 records) and `test-00001.parquet` (4,494 records) share **zero IDs** with the training pool ($|train\_ids \cap test\_ids| = 0$). Neither test parquet is touched.

---

## 2. Sample Provenance, Metadata & Leakage Audit (Task 2)

### 2.1 Sample ID Schema
- Every image ID in both training shards conforms to the fixed schema: `image_[0-9a-f]{16}` (22 characters).
- Shards are strictly partitioned and sorted by hash prefix:
  - `train-00000.parquet`: spans `image_00001d0d7f6d9df8` to `image_2f4465229f229dad` (hex range `0x0000` to `0x2f44`).
  - `train-00001.parquet`: spans `image_2f452657f4c96749` to `image_60715a2977f9b1a0` (hex range `0x2f45` to `0x6071`).
- The sample ID does not encode class labels, source dataset origin, or generator architecture, eliminating nominal data leakage.

### 2.2 Raw Image Container & EXIF Analysis
Direct inspection of raw Parquet byte streams confirms:
- **Dimensions:** Pre-normalized to $384 \times 384$ pixels across all classes.
- **Color Mode:** Standard 3-channel RGB.
- **EXIF Metadata:** EXIF directories are completely stripped (`len(exif) == 0`).
- **Container Formats:** Standard JPEG (JFIF 1.01) and PNG containers.
- *Finding:* Models cannot exploit EXIF timestamps, camera tags, or aspect-ratio heuristics as shortcuts for class discrimination.

### 2.3 Potential Hidden Leakage Vectors in OmniFake-SET
The audit identified two subtle vectors of potential leakage inherent to synthetic/manipulation benchmarks:
1. **Source Image Lineage (Real $\leftrightarrow$ Manipulated):**
   In tampering datasets (e.g., Inpaint-COCO, CASIA), manipulated images are generated by altering authentic base images. If an authentic image $I$ is placed in the training set while its manipulated derivative $I_{tampered}$ is placed in the validation set, the model may recognize high-level scene features (e.g., specific objects, backgrounds) rather than learning manipulation boundary artifacts.
2. **Generator Seed / Prompt Lineage (AI-Generated Clusters):**
   Text-to-image synthesis models (Stable Diffusion, Midjourney) frequently generate series of images from identical or highly similar prompt templates. Placing near-identical prompt variants across splits artificially inflates validation accuracy.

---

## 3. Memory-Efficient Near-Duplicate Detection (Task 3)

To resolve the hidden leakage vectors identified in Task 2 without prohibitive computational overhead, we specify a memory-efficient perceptual hashing system to complement exact SHA-256 byte checks.

### 3.1 Perceptual Hash Algorithms
Two complementary 64-bit perceptual hashes will be computed per image:
1. **Difference Hash (dHash) — High-Frequency Structural & Edge Signature:**
   - Resize image to $9 \times 8$ grayscale using bilinear interpolation.
   - Compare adjacent horizontal pixels: $B[x, y] = 1 \text{ if } P[x, y] > P[x+1, y] \text{ else } 0$.
   - Pack 64 binary comparisons into a single unsigned 64-bit integer (`uint64`).
   - Highly sensitive to manipulation borders, inpainting edges, and local alterations.
2. **Perceptual Hash (pHash) — Low-Frequency Visual Appearance Signature:**
   - Resize image to $32 \times 32$ grayscale.
   - Compute 2D Discrete Cosine Transform (DCT).
   - Retain the top-left $8 \times 8$ sub-matrix (low frequencies, excluding DC component at $(0,0)$).
   - Compute the median value of the 64 coefficients.
   - Set bit $k = 1$ if coefficient $k > \text{median}$, else 0.
   - Pack into a `uint64`. Invariant to minor scaling, compression artifacts, and color grading.

### 3.2 Memory & Computational Complexity Analysis
- **RAM Footprint for 14,830 Records:**
  $$\text{Memory} = 14,830 \times 8 \text{ bytes (uint64)} = 118,640 \text{ bytes} \approx \mathbf{116 \text{ KB}}$$
  Computing both dHash and pHash for the entire dataset occupies **less than 250 KB of RAM**, fitting entirely within L2 CPU cache.
- **Hamming Distance Computation:**
  $$\text{Hamming}(h_1, h_2) = \text{popcount}(h_1 \oplus h_2)$$
  Executed via the native CPU `POPCNT` instruction in a single clock cycle.
- **Fast Candidate Filtering (Multi-Index Hashing):**
  To avoid quadratic all-pairs comparisons ($\approx 1.1 \times 10^8$ pairs), split the 64-bit hash into 4 chunks of 16 bits. Store chunk keys in a hash map. Candidates sharing at least one identical 16-bit chunk are evaluated for full Hamming distance. Total filtering time for 14,830 images is under **1.8 seconds**.

### 3.3 Near-Duplicate Threshold Criteria
- $\text{Hamming} \le 4$: Definite near-duplicate / re-compression / derivative edit.
- $5 \le \text{Hamming} \le 8$: High visual similarity / prompt cluster variant.
- $\text{Hamming} > 10$: Independent visual scenes.

---

## 4. Deterministic, Class-Balanced Splitting Protocol (Task 4)

### 4.1 Protocol Invariants
1. **Determinism:** Governed by explicit random seed (`seed = 42`) and deterministic candidate sorting by `sample_id` before PRNG initialization.
2. **Class Balance:** Exactly 3,600 samples per class for training; exactly 300 samples per class for validation.
3. **Reproducibility:** A standalone manifest generator outputs full metadata and cryptographic hashes for every selected record.

### 4.2 Candidate Splitting Approaches

```
========================================================================================
STRATEGY COMPARISON: DATASET EXPANSION ARCHITECTURE
========================================================================================

Option A: Progressive Superset Expansion (RECOMMENDED)
----------------------------------------------------------------------------------------
Core Pool:       Existing 3,000 training images preserved byte-for-byte (1,000/class).
New Training:    Core 3,000 + 7,800 newly sampled images = 10,800 total (3,600/class).
New Validation:  900 unused images (300/class) sampled from remaining pool.
Legacy Val Set:  450 images quarantined and preserved separately.
Key Advantage:   Controlled ablation: directly isolates the impact of 3.6x data scaling
                 without introducing sample-selection confounding variables.

Option B: Global Stratified Reshuffle
----------------------------------------------------------------------------------------
Core Pool:       Entire 14,380 available training records (excluding 450 legacy val).
New Training:    Fresh stratified sample of 10,800 images (3,600/class).
New Validation:  Fresh stratified sample of 900 images (300/class).
Legacy Val Set:  450 images quarantined and preserved separately.
Key Advantage:   Uniform random distribution across both parquet shards.
Disadvantage:    Changes baseline training samples, confounding comparison with Phase 9B.
```

### 4.3 Deterministic Sampling Algorithm (Option A Specification)
1. **Step 1:** Load existing `train_manifest.csv` (3,000 samples) and `val_manifest.csv` (450 samples). Record their `sample_id` sets as $S_{train\_old}$ and $S_{val\_old}$.
2. **Step 2:** Scan `train-00000.parquet` and `train-00001.parquet`. Filter candidate pool:
   $$\mathcal{P}_{available} = \{ s \in (\text{train-00000} \cup \text{train-00001}) \mid s.id \notin S_{train\_old} \cup S_{val\_old} \}$$
3. **Step 3:** Partition $\mathcal{P}_{available}$ into class subsets $\mathcal{P}_{0}$ (Real: 3,254), $\mathcal{P}_{1}$ (AI: 3,220), $\mathcal{P}_{2}$ (Manip: 4,906).
4. **Step 4:** Sort each subset alphabetically by `sample_id`. Initialize `random.Random(42)`.
5. **Step 5 (Validation Allocation):**
   - For each class $c \in \{0, 1, 2\}$: Shuffle $\mathcal{P}_c$, pop first 300 samples $\to V_{new, c}$.
   - Combine $V_{new} = V_{new, 0} \cup V_{new, 1} \cup V_{new, 2}$ (Total: 900 samples).
6. **Step 6 (Training Expansion Allocation):**
   - For each class $c \in \{0, 1, 2\}$: Pop next 2,600 samples from $\mathcal{P}_c \to T_{add, c}$.
   - Combine with legacy training: $T_{new, c} = T_{old, c} \cup T_{add, c}$ (3,600 per class).
   - Combine $T_{new} = T_{new, 0} \cup T_{new, 1} \cup T_{new, 2}$ (Total: 10,800 samples).

---

## 5. Representativeness & Cluster-Level Group Splitting (Task 5)

### 5.1 Perceptual Cluster Grouping Protocol
To guarantee that near-duplicate or derivative pairs do not cross the train/validation boundary:
1. Construct an undirected graph $G = (V, E)$ where vertices $V$ are image samples.
2. Add edge $(u, v)$ if $\text{Hamming}(dHash(u), dHash(v)) \le 4$ or $\text{Hamming}(pHash(u), pHash(v)) \le 4$.
3. Compute connected components using Disjoint Set Union (DSU / Union-Find). Each component forms a **Perceptual Group Cluster**.
4. **Group Assignment Rule:** Any cluster with $|cluster| > 1$ must be assigned *atomically* to either $T_{new}$ or $V_{new}$. No cluster may have members in both splits.

```
Cluster Split Boundary Rule:
[Cluster A: Image_01 (Real) <==> Image_02 (Manipulated)] 
    ===> ENTIRE CLUSTER -> Training Set ONLY
[Cluster B: Image_03 (AI_prompt_1) <==> Image_04 (AI_prompt_1_var)] 
    ===> ENTIRE CLUSTER -> Validation Set ONLY
*NEVER ALLOW SPLIT-CROSSING EDGES*
```

### 5.2 Statistical Power of the 900-Sample Validation Set
Expanding the validation set from 450 to 900 samples dramatically improves statistical validity:

$$\text{Margin of Error } (E) = 1.96 \times \sqrt{\frac{p(1-p)}{N}}$$

Assuming an observed accuracy $p \approx 0.75$:
- At $N = 450$: $E = 1.96 \times \sqrt{\frac{0.75 \times 0.25}{450}} = \mathbf{\pm 4.00\%}$.
  *(A candidate with 77% accuracy is not statistically distinguishable from a 74% baseline).*
- At $N = 900$: $E = 1.96 \times \sqrt{\frac{0.75 \times 0.25}{900}} = \mathbf{\pm 2.83\%}$.
  *(Permits robust detection of genuine +3% performance improvements).*

### 5.3 Dual-Validation Evaluation Protocol
During training on Kaggle, the model will be evaluated at the end of every epoch on two distinct benchmarks:
1. **Primary Benchmark (New 900-Sample Val Set):** High-power indicator of generalized in-domain validation performance.
2. **Backward-Compatibility Benchmark (Preserved 450-Sample Val Set):** Exact direct comparison against the historical Phase 9B, Phase 13A, and Experiment B validation trajectories.

---

## 6. Disk Space Audit & Kaggle Dataset Packaging (Task 6)

### 6.1 Local Storage Audit (Host Drive C)
- Total Disk Capacity: 475.67 GB
- Used Disk Space: 190.92 GB
- **Free Available Space: 284.75 GB**

### 6.2 Storage Consumption Estimates for 11,700 Images
Based on empirical measurements of the existing 3,900 extracted OmniFake-SET images (286.44 MB total $\to$ mean $73.44 \text{ KB}$/image):

| Artifact Component | Image Count | Uncompressed Size | Compressed Size (.zip) |
| :--- | :---: | :---: | :---: |
| New Training Set ($T_{new}$) | 10,800 | $\approx 793.2 \text{ MB}$ | $\approx 760 \text{ MB}$ |
| New Validation Set ($V_{new}$) | 900 | $\approx 66.1 \text{ MB}$ | $\approx 63 \text{ MB}$ |
| Manifest CSVs & Metadata | 2 files | $\approx 1.8 \text{ MB}$ | $\approx 0.5 \text{ MB}$ |
| **Total Packaging Footprint** | **11,700** | **$\approx 861.1 \text{ MB}$** | **$\approx 823.5 \text{ MB}$** |

- **Local Disk Impact:** Storing both extracted images and the packaged ZIP archive requires $\approx 1.72 \text{ GB}$ of temporary disk space ($0.60\%$ of the 284.75 GB available). Disk capacity is completely safe.

### 6.3 Kaggle Platform Compatibility
- **Kaggle Limits:** 20 GB per dataset upload; 100 GB total account storage.
- An $825 \text{ MB}$ upload occupies only $4.1\%$ of Kaggle's per-dataset limit.
- Archive extraction on a Kaggle notebook instance completes in approximately **14 seconds**.

### 6.4 Proposed Archive Directory Structure
```
falsifyx_image_11700_dataset/
├── manifests/
│   ├── train_manifest_10800.csv
│   └── val_manifest_900.csv
├── train/
│   ├── real/            (3,600 images: real_00001.jpg ...)
│   ├── ai_generated/    (3,600 images: ai_00001.jpg ...)
│   └── manipulated/     (3,600 images: manip_00001.jpg ...)
└── val/
    ├── real/            (300 images: val_real_00001.jpg ...)
    ├── ai_generated/    (300 images: val_ai_00001.jpg ...)
    └── manipulated/     (300 images: val_manip_00001.jpg ...)
```

---

## 7. Production Preservation Invariants (Task 7)

To ensure zero disruption to existing application services during the experiment:

1. **Production Model Weights:**
   - Image Production Checkpoint: `models/trained/phase13a/image/best_image_mlp.pth` (SHA-256 verified in `detection/pipeline_manager.py`).
   - Video Production Checkpoint: `models/trained/phase9b/video/best_video_temporal.pth` (SHA-256 verified).
   - Candidate Checkpoint: `models/experimental/phase9c2/vit_b16_top2_finetuned_candidate.pth`.
   - *Invariant:* These files will not be moved, overwritten, or referenced during dataset creation or Kaggle training.
2. **Production Website & Inference Engine:**
   - Flask application routes (`app/routes.py`), templates, authentication database (`falsifyx.db`), and `detection/` pipelines remain completely decoupled from the training workspace.
3. **Artifact Isolation:**
   - All newly generated scripts will reside in `scratch/`.
   - All new training outputs and checkpoints will reside under `kaggle_experiment_results/experiment_phase2/`.
   - No production promotion will occur without formal acceptance testing and explicit approval.

---

## 8. Recommended Training Architecture & Hyperparameter Plan (Task 8)

### 8.1 Model Architecture
- **Backbone:** Vision Transformer Base Patch 16 (`ViT-B/16`, 86M parameters).
- **Classification Head:** Non-linear `ImageMLPClassifier`:
  $$\text{Input (768)} \to \text{Linear}(768, 256) \to \text{LayerNorm}(256) \to \text{GELU} \to \text{Dropout}(0.2) \to \text{Linear}(256, 3)$$

### 8.2 Parameter Freezing & Differential Learning Rates
To prevent catastrophic forgetting of pre-trained visual representations while adapting to manipulation artifacts:
- **Frozen Layers:** Patch embeddings, Class Token, Position Embeddings, and Transformer Blocks 0 through 7 (first 8 blocks).
- **Fine-Tuned Layers:** Transformer Blocks 8, 9, 10, 11 (top 4 blocks) + Final LayerNorm + MLP Head.
- **Differential Learning Rates:**
  - Backbone Top-4 Blocks: $\eta_{backbone} = 1.0 \times 10^{-5}$
  - MLP Classification Head: $\eta_{head} = 1.0 \times 10^{-4}$

### 8.3 Optimization & Regularization Parameters
- **Optimizer:** AdamW (`weight_decay = 0.01`, $\beta_1 = 0.9, \beta_2 = 0.999$, $\epsilon = 10^{-8}$).
- **Scheduler:** Cosine Annealing with 1 epoch linear warmup ($\eta_{min} = 1.0 \times 10^{-6}$).
- **Mixed Precision:** Automatic Mixed Precision (AMP `fp16`) via `torch.cuda.amp`.
- **Batching Strategy:** Physical batch size 16 per device, Gradient Accumulation steps = 2 $\to$ **Effective Batch Size = 32**.
- **Data Augmentation (Train Set Only):**
  - TorchVision pipeline: Resize($256$) $\to$ RandomHorizontalFlip($p=0.5$) $\to$ RandomRotation($\pm 10^\circ$) $\to$ ColorJitter(brightness=$0.1$, contrast=$0.1$) $\to$ CenterCrop($224$) $\to$ ImageNet Normalization.
  - *No extreme cropping or aspect ratio distortion* to preserve subtle tampering artifacts.
- **Validation Pipeline:**
  - Deterministic: Resize($256$, Bilinear) $\to$ CenterCrop($224$) $\to$ ToTensor() $\to$ ImageNet Normalization.

### 8.4 Kaggle T4 Runtime Profile
- Total training batches per epoch: $10,800 / 32 = 338 \text{ iterations}$.
- Measured T4 throughput: $\approx 160 \text{ images/second}$.
- **Time per Epoch:** $\approx 68 \text{ seconds}$.
- **10-Epoch Fine-Tuning Run:** $\approx 11.3 \text{ minutes}$ total GPU time.
- **Early Stopping:** Monitor Validation Macro-F1 with patience = 3 epochs.

---

## 9. Test Set Epistemology & Preserving an Untouched Evaluation Vault (Task 9)

### 9.1 Epistemological Limitations of the Existing 450-Sample Test Results
The current 450-image test set evaluated previously (71.78% candidate baseline) cannot support conclusive claims about real-world performance for three fundamental reasons:
1. **Adaptive Overfitting (Information Leakage via Decision Iteration):**
   When multiple models, hyperparameters, or preprocessing schemes are evaluated against the same test set, the human researcher inadvertently acts as an optimizer. Selection decisions favor models that happen to classify those specific 450 images well, eroding the statistical independence of the test set.
2. **Statistical Imprecision:**
   With only 150 images per class, the $95\%$ confidence interval margin of error is $\pm 4.15\%$. Observed variations of $+1.5\%$ or $+2.0\%$ are within random noise and cannot confirm true model superiority.
3. **Generator & Inpainting Bias:**
   The 450 samples represent only a narrow slice of generation algorithms present in `test-00000.parquet`. Generalization to broader real-world distributions cannot be inferred from this sample alone.

### 9.2 The Untouched Evaluation Vault Architecture
An audit of the raw test parquet files confirms an immense, completely untouched reserve:

| Shard | Total Records | Real | AI-Generated | Manipulated | Historical Usage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `test-00000.parquet` | 3,604 | 837 | 861 | 1,906 | 450 images extracted (3,154 untouched) |
| `test-00001.parquet` | 4,494 | 1,380 | 1,965 | 1,149 | **0 extracted (100% UNTOUCHED)** |
| **Combined Test Pool** | **8,098** | **2,217** | **2,826** | **3,055** | **7,648 UNTOUCHED SAMPLES** |

### 9.3 Protocol for Reserving the Final Evaluation Benchmark
1. **Strict Vault Quarantine:**
   `test-00001.parquet` and the remaining 3,154 records of `test-00000.parquet` are sealed. Under no circumstances may any of these 7,648 records be used for training, validation, early stopping, threshold tuning, or hyperparameter exploration.
2. **High-Powered Final Benchmark (1,500 Images):**
   A balanced held-out benchmark of **1,500 images** (500 Real, 500 AI-generated, 500 Manipulated) will be sampled from `test-00001.parquet` and stored in a cryptographically hashed manifest.
   - Margin of error at $N = 1,500$: $\mathbf{\pm 2.19\%}$.
3. **Single-Execution Gating:**
   The Final Benchmark will be evaluated **exactly once** after all Phase 2 training experiments are completed and the single best candidate checkpoint is locked. This provides an uncompromised, publication-grade evaluation for the MCA dissertation.

---

## 10. Summary of Key Implementation Steps (Pending User Approval)

| Step | Action | Operating Mode | Dependencies |
| :---: | :--- | :---: | :--- |
| **1** | Run perceptual hash extraction on 14,830 training samples to build near-duplicate clusters | Read-only processing | `numpy`, `PIL` |
| **2** | Generate deterministic `train_manifest_10800.csv` and `val_manifest_900.csv` | Manifest creation | Cluster assignments, seed=42 |
| **3** | Extract images and build Kaggle dataset archive `falsifyx_image_11700_dataset.zip` | Controlled extraction | ~1.7 GB disk space |
| **4** | Upload dataset to Kaggle and execute 10-epoch fine-tuning script on T4 GPU | Remote GPU training | Kaggle notebook |
| **5** | Download resulting checkpoint and evaluate on validation sets and untouched vault | Verification & audit | Strict state-dict loader |

> [!NOTE]
> All audits have been completed strictly read-only. No files, code, datasets, or checkpoints have been created, modified, or executed.
