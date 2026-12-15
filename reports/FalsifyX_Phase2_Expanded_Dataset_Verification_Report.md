# FalsifyX — Phase 2 Expanded Dataset Verification Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Phase:** Phase 2 Expanded Dataset Preparation & Verification  
**Date:** November 18, 2026  
**Status:** COMPLETE & VERIFIED — Ready for Kaggle GPU Training

---

## 1. Executive Summary

In accordance with approved Option A (Progressive Superset Expansion), the expanded image dataset for the FalsifyX Vision Transformer (`ViT-B/16`) three-class classifier has been created, extracted, cryptographically verified, and packaged for remote Kaggle GPU execution.

All mandatory safeguards have been satisfied:
- **Baseline Training Data Preserved:** All 3,000 existing training images (1,000/class) are retained byte-for-byte.
- **Controlled Capacity Expansion:** Exactly 7,800 fresh images (2,600/class) were added to reach **10,800 total training images** (3,600/class).
- **Independent High-Power Validation Set:** A separate **900-image validation dataset** (300/class) was sampled from previously unused training shards.
- **Legacy Validation Isolation:** The historical **450-image validation set** is completely quarantined outside the new training and validation datasets.
- **Perceptual Near-Duplicate Clustering:** 14,830 training-source images and 4,494 test-source images were evaluated using Difference Hashing (dHash) and Discrete Cosine Transform Perceptual Hashing (pHash). Multi-image clusters (Hamming distance $\le 4$) were assigned atomically with zero boundary crossing.
- **Untouched Final Test Vault:** A pristine **1,500-image Final Test Vault** (500/class) was reserved from `test-00001.parquet`. All 125 candidate near-duplicates with the development pool were filtered out, ensuring **zero perceptual overlap**. This vault is sealed and has **not been evaluated**.
- **Kaggle Deployment Package:** `kaggle_packages/falsifyx_phase2_image_11700.zip` (777.48 MB) has been generated and validated with zero zip defects.

---

## 2. Final Dataset Counts & Class Balance

Every dataset split satisfies strict class balance:

| Split Identifier | Directory / Artifact Location | Class 0 (Real) | Class 1 (AI-Generated) | Class 2 (Manipulated) | Total Samples | Purpose / Usage |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **New Training ($T_{new}$)** | `datasets/processed/phase2_expanded/extracted/train/` | 3,600 | 3,600 | 3,600 | **10,800** | Fine-tuning ViT-B/16 on Kaggle GPU |
| **New Validation ($V_{new}$)** | `datasets/processed/phase2_expanded/extracted/val/` | 300 | 300 | 300 | **900** | Primary early stopping & checkpoint selection |
| **Legacy Validation ($V_{legacy}$)** | Preserved at `val_legacy_manifest_450.csv` | 150 | 150 | 150 | **450** | Backward-comparability tracking against Phase 9B |
| **Final Test Vault ($Vault_{final}$)** | `datasets/processed/phase2_expanded/extracted/final_test_vault/` | 500 | 500 | 500 | **1,500** | Sealed held-out final MCA benchmark (**Unevaluated**) |

```
Dataset Ingestion Tree:
Total Processed Images: 13,200
├── Training Pool (11,700 images from train-00000 & train-00001):
│   ├── Training Expansion:   10,800 images (3,600 Real, 3,600 AI-gen, 3,600 Manipulated)
│   │   ├── Retained Baseline: 3,000 images (1,000 / class)
│   │   └── Newly Extracted:   7,800 images (2,600 / class)
│   └── New Validation:          900 images (300 Real, 300 AI-gen, 300 Manipulated)
├── Legacy Validation:           450 images (Preserved completely disjoint from train/val)
└── Final Test Vault:          1,500 images (500 Real, 500 AI-gen, 500 Manipulated from test-00001)
```

---

## 3. Exact and Near-Duplicate Audit Results

### 3.1 Training Shard Screening (14,830 Records)
An exhaustive scan of `train-00000.parquet` (7,370 rows) and `train-00001.parquet` (7,460 rows) was performed:
- **Exact SHA-256 Collisions:** **0 collisions** across all 14,830 records.
- **Candidate Multi-Index Pairs Evaluated:** 260,024 pairs.
- **Confirmed Near-Duplicate Pairs (Hamming distance $\le 4$ on dHash or pHash):** 493 pairs.
- **Connected Component Clusters Formed:** 14,417 clusters (14,220 singletons, 197 multi-element clusters).
- **Cluster Class Topology:**
  - Pure Single-Class Clusters: 121 clusters.
  - Mixed-Class Clusters: 76 clusters.
  - **Real $\leftrightarrow$ Manipulated Inter-Class Clusters:** 23 clusters.

### 3.2 Group-Aware Allocation Integrity
To eliminate data leakage caused by tampering derivatives or near-identical prompts:
- Every multi-element cluster was assigned **atomically** to either training or validation.
- Clusters tainted by baseline training samples (2,952 clusters, covering 3,216 images) were strictly locked into the training pool.
- Clusters tainted by legacy validation samples (446 clusters, covering 615 images) were quarantined outside the new splits.
- The clean cluster pool for new splits contained **11,023 clusters** (3,233 Real, 3,143 AI-generated, 4,779 Manipulated), providing ample margin to draw the 900-image validation set and 7,800-image training expansion with zero boundary violations.

---

## 4. Disjointness and Overlap Verification

Mathematical verification confirmed **absolute zero sample-ID and source-row overlap** across every boundary:

| Intersection Evaluated | Overlap Count | Verification Verdict |
| :--- | :---: | :---: |
| **New Training $\cap$ New Validation** | **0** | **100% Disjoint** |
| **New Training $\cap$ Legacy Validation (450)** | **0** | **100% Disjoint** |
| **New Validation $\cap$ Legacy Validation (450)** | **0** | **100% Disjoint** |
| **New Training $\cap$ Final Test Vault (1,500)** | **0** | **100% Disjoint** |
| **New Validation $\cap$ Final Test Vault (1,500)** | **0** | **100% Disjoint** |
| **Legacy Validation $\cap$ Final Test Vault (1,500)** | **0** | **100% Disjoint** |
| **Training Perceptual Clusters $\cap$ Val Clusters** | **0** | **100% Isolated** |

---

## 5. Final Test Vault Eligibility & Isolation Verification

### 5.1 Eligibility of `test-00001.parquet`
- Raw records in `test-00001.parquet`: **4,494 records** (1,380 Real, 1,965 AI-generated, 1,149 Manipulated).
- All three classes comfortably exceed the 500-sample quota.

### 5.2 Perceptual Cross-Split Contamination Audit
During perceptual hash screening of `test-00001.parquet` against the 11,700 development images, an essential discovery was made:
- **Contaminated Test Images Found:** **125 records** in `test-00001.parquet` were near-duplicates (Hamming distance $\le 4$) of images present in the training pool (e.g., identical or near-identical prompt generations and real/manipulated base crops).
- **Corrective Action Applied:** All 125 contaminated candidates were **permanently excluded** from the test vault selection pool.
- **Clean Available Candidate Pool:**
  - Clean Real: 1,366 eligible (need 500) $\to$ **+866 surplus**.
  - Clean AI-generated: 1,898 eligible (need 500) $\to$ **+1,398 surplus**.
  - Clean Manipulated: 1,105 eligible (need 500) $\to$ **+605 surplus**.
- **Final Test Vault Selection:** Exactly 500 samples per class were deterministically drawn from the verified clean pool using random seed 42.
- **Confirmed Near-Duplicate Matches with Development Set:** **0 matches**.

> [!IMPORTANT]
> The Final Test Vault is held in strict quarantine. In accordance with machine learning integrity principles, **no forward passes, model evaluations, or metric calculations have been run on this vault**. It remains sealed for final project acceptance.

---

## 6. Manifest File Integrity & Cryptographic Hashes

All manifests have been generated with complete provenance metadata (`sample_id`, `class_id`, `class_name`, `source_parquet`, `source_row_index`, `byte_size`, `image_sha256`, `sampling_seed`).

| Manifest Filename | Sample Count | File Size | SHA-256 Digest |
| :--- | :---: | :---: | :--- |
| [`train_manifest_10800.csv`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/datasets/processed/phase2_expanded/manifests/train_manifest_10800.csv) | 10,800 | 1,857,489 B | `a3134d9bdc1ca2fe45796013be0d2c32aee8e9371d054a99d21171599c511298` |
| [`val_manifest_900.csv`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/datasets/processed/phase2_expanded/manifests/val_manifest_900.csv) | 900 | 154,676 B | `c8aabd7bbddf049b9e75596b74d4c929eb9738f8066e814232807aae9812359e` |
| [`val_legacy_manifest_450.csv`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/datasets/processed/phase2_expanded/manifests/val_legacy_manifest_450.csv) | 450 | 85,342 B | `1db1e8c112ed5d488aaa2cf16a3aa666afd64c9870764c2eec592a41518d447d` |
| [`final_test_vault_manifest_1500.csv`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/datasets/processed/phase2_expanded/manifests/final_test_vault_manifest_1500.csv) | 1,500 | 258,477 B | `70315ad9f0985338fe0eb3b54a9e96c14017fe701e775e4634667e809f940ecf` |
| [`manifest_hashes.json`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/datasets/processed/phase2_expanded/manifests/manifest_hashes.json) | 4 entries | 382 B | `15e5a95cb314d3a011030eef7f858fa727092e0be306cfc2c4cb7f79f8263162` |

---

## 7. Kaggle Package Verification & Readiness

The Kaggle deployment package has been built, tested, and confirmed ready for upload:

- **Package Path:** [`kaggle_packages/falsifyx_phase2_image_11700.zip`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/kaggle_packages/falsifyx_phase2_image_11700.zip)
- **Archive Size:** 815,248,669 bytes (**777.48 MB**)
- **SHA-256 Digest:** `f1ff8cf8d1ba706f4cc25637bc0e465229b699a2d574b7069cf67a403bfe04ec`
- **Total Archived Entries:** 11,706 files:
  - `train/` directory: 10,800 images (3,600/class)
  - `val/` directory: 900 images (300/class)
  - `train_manifest_10800.csv`: Training manifest
  - `val_manifest_900.csv`: Validation manifest
  - `kaggle_vit_finetuning_phase2.py`: Self-contained Kaggle T4 GPU fine-tuning script
  - `dataset-metadata.json`: Kaggle API configuration metadata
- **Archive Integrity Test (`zipfile.testzip()`):** `None` (Zero corrupted CRC32 records).
- **Package Readiness:** **100% READY FOR KAGGLE GPU RUNS**.

---

## 8. Preserved Invariants & Non-Interference Guarantee

The implementation was strictly constrained to dataset expansion and packaging:
1. **Production Models:** Production checkpoints in `models/trained/phase13a/image/best_image_mlp.pth` and `models/trained/phase9b/video/best_video_temporal.pth` remain completely unchanged and untampered.
2. **Website & Application:** Flask routes (`app/routes.py`), templates, authentication database (`falsifyx.db`), and JavaScript/CSS assets were not modified.
3. **Inference Pipelines:** Video detection (`detection/video_inference.py`) and image inference (`detection/image_inference.py`) pipelines remain in their production configuration.
4. **Historical Manifests:** Original manifests in `datasets/processed/omnifake_set/image/` are preserved unmodified.

---

## 9. Next Steps for Kaggle GPU Training

With the 11,700-image dataset and manifests verified:
1. Upload `kaggle_packages/falsifyx_phase2_image_11700.zip` to Kaggle as a new Dataset (via web UI or `kaggle datasets create`).
2. Attach the dataset to a Kaggle Notebook with 1x NVIDIA T4 GPU accelerator.
3. Run `kaggle_vit_finetuning_phase2.py` with differential learning rates ($10^{-5}$ backbone, $10^{-4}$ head) and effective batch size 32 for 10 epochs (~11 minutes runtime).
4. Download the resulting candidate checkpoint and evaluate it against the 900-image validation set and the preserved legacy 450-image validation set.
5. If acceptance criteria pass, perform a single-pass unblinded evaluation on the sealed 1,500-image Final Test Vault.
