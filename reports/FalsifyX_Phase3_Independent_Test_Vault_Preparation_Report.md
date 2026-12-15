# FalsifyX — Phase 3, Step 1: Independent Test Vault Preparation Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Milestone:** Phase 3, Step 1 — Independent Test Vault Preparation & Sealing  
**Operating Mode:** STRICT DATA PREPARATION AND PRE-RESERVATION ONLY  
**Evaluation Status:** ZERO INFERENCE EXECUTED — CRYPTOGRAPHICALLY SEALED  
**Date:** November 18, 2026  
**Status:** STEP 1 COMPLETED — READY FOR USER REVIEW  

---

## 1. Executive Summary

To prevent test-set reuse and evaluation contamination following the completion of Phase 2 (where the 1,500-image Final Test Vault was evaluated at 76.67% accuracy), a new, completely sample-disjoint **Phase 3 Independent Test Vault** of **1,800 balanced images (600 per class)** has been extracted, audited, and cryptographically sealed.

The vault was constructed exclusively from previously unused records in `datasets/raw/omnifake_set/image/test-00001.parquet`. All candidate images underwent cross-manifest sample-ID verification, exact SHA-256 byte collision audits, and vectorized perceptual near-duplicate screening (`dHash` and `pHash` Hamming distance $\le 4$) against 16,780 historical development and test images.

> [!IMPORTANT]
> **ZERO INFERENCE GUARANTEE & SEALING DECLARATION**  
> In accordance with strict forensic evaluation protocol:
> 1. **No model inference, accuracy measurement, or probability inspection has been performed on this vault.**
> 2. The vault is excluded from all training packages, validation splits, and hyperparameter tuning pipelines.
> 3. The dataset and manifest are stored in an isolated, versioned directory (`datasets/processed/phase3_independent_vault/`) and sealed with SHA-256 digests until final candidate audit.

---

## 2. Unused Source Record Verification

We verified the source metadata of `datasets/raw/omnifake_set/image/test-00001.parquet` (total records: 4,494):

| Source Parquet Shard | Class ID | Class Label | Raw Label | Total Rows in Shard | Phase 2 Vault (Used) | Unused Candidate Rows | Target Required |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `test-00001.parquet` | 0 | Real | `REAL` | 1,380 | 500 | **880** | 600 |
| `test-00001.parquet` | 1 | AI-generated | `FULL_SYNTHETIC` | 1,965 | 500 | **1,465** | 600 |
| `test-00001.parquet` | 2 | Manipulated | `TAMPERED` | 1,149 | 500 | **649** | 600 |
| **Total** | — | — | — | **4,494** | **1,500** | **2,994** | **1,800** |

All 2,994 unused records were verified as row-disjoint and ID-disjoint from the 1,500 images sampled in Phase 2.

---

## 3. Cross-Manifest Disjointness & Exact Duplicate Audit

All 2,994 candidate records were screened against all 7 historical manifests across development and previous testing:

```
Historical Manifest Audit Scope:
├── Baseline Train (Phase 1):             3,000 records
├── Baseline Validation (Phase 1):          450 records
├── Canonical Test (Phase 1):               450 records
├── Expanded Train (Phase 2):            10,800 records
├── New Validation (Phase 2):               900 records
├── Legacy Validation Preserved (Phase 2):  450 records
└── Final Test Vault (Phase 2):           1,500 records
    └── Total Unique Sample IDs Audited: 14,100 records
```

### 3.1 Audit Findings:
1. **Sample ID Collisions:** **0 collisions** across all 14,100 historical IDs.
2. **Exact SHA-256 Byte Collisions:** **0 collisions** against all 13,200 unique image SHA-256 digests in existing manifests.
3. **Internal Candidate SHA-256 Collisions:** **0 internal collisions** across the 2,994 candidates.

---

## 4. Perceptual Hash Near-Duplicate Screening

To protect the evaluation against near-identical images (e.g. slight compression differences, minor crops, or burst-shot frames), candidate images were screened against a consolidated reference pool of **16,780 images**:
- **Development Pool:** 14,830 images from `train-00000.parquet` and `train-00001.parquet`.
- **Phase 2 Final Test Vault:** 1,500 images.
- **Phase 1 Canonical Test Split:** 450 images.

### 4.1 Methodology & Decision Rule
For every image, two complementary perceptual hashes were computed:
1. **dHash (Gradient Difference Hash, 64-bit):** Captures horizontal intensity gradients across an $8 \times 8$ downsampled grid.
2. **pHash (Discrete Cosine Transform Hash, 64-bit):** Captures low-frequency DCT spectral structure across a $32 \times 32$ luminance projection.

**Exclusion Criterion:** A candidate was flagged and excluded if **both** $\text{Hamming}(\text{dHash}) \le 4$ and $\text{Hamming}(\text{pHash}) \le 4$ against any reference image.

### 4.2 Duplicate Screening Results
Vectorized NumPy bitwise popcount screening across $2,994 \times 16,780 \approx 50.2 \times 10^6$ pairwise comparisons was executed in **1.34 seconds**:

| Class ID | Class Label | Candidate Rows | Flagged Near-Duplicates | Eligible Rows Remaining | Target Threshold | Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | **Real** | 880 | 1 | **879** | 600 | **FEASIBLE (+279 surplus)** |
| **1** | **AI-generated** | 1,465 | 4 | **1,461** | 600 | **FEASIBLE (+861 surplus)** |
| **2** | **Manipulated** | 649 | 12 | **637** | 600 | **FEASIBLE (+37 surplus)** |
| **—** | **Total** | **2,994** | **17** | **2,977** | **1,800** | **FEASIBLE (+1,177 surplus)** |

Because the eligible pool of Manipulated images (**637 eligible**) exceeded the mandatory 600-sample threshold, the integrity constraint was fully satisfied without relaxing screening thresholds.

---

## 5. Deterministic Sampling & Manifest Specification

The final 1,800-image vault was deterministically sampled using a fixed pseudo-random seed:

### 5.1 Sampling Protocol
1. For each class, eligible candidate records were sorted alphanumerically by `sample_id` to guarantee platform and filesystem independence.
2. An isolated `random.Random(SEED=20261120)` instance shuffled each class list.
3. The first 600 records of each class were selected:
   - **Class 0 (Real):** 600 images
   - **Class 1 (AI-generated):** 600 images
   - **Class 2 (Manipulated):** 600 images
4. The final records were sorted by `(class_id, sample_id)`.

### 5.2 Disk Extraction & Cryptographic Sealing
All 1,800 image files were extracted directly from `test-00001.parquet` into the versioned directory:
- **Image Directory:** `datasets/processed/phase3_independent_vault/extracted/`
- **Total Files on Disk:** Exactly 1,800 files verified.
- **Manifest Location:** `datasets/processed/phase3_independent_vault/manifests/phase3_independent_test_vault_manifest_1800.csv`
- **Manifest SHA-256:** `c76b8525ca28771e1dfac5a7cfccdbaea4b298002a6f1054360d9c8e32b5ac44`
- **Hash Summary JSON:** `datasets/processed/phase3_independent_vault/manifests/manifest_hashes.json`

```
Phase 3 Independent Test Vault Structure:
datasets/processed/phase3_independent_vault/
├── manifests/
│   ├── phase3_independent_test_vault_manifest_1800.csv  [SHA-256: c76b8525ca...]
│   └── manifest_hashes.json                             [Audit record]
└── extracted/
    ├── image_00004d9f90d66b75.jpg
    ├── image_0000b28e9c95e4ab.jpg
    └── ... (1,800 image files verified)
```

---

## 6. Dataset Isolation Limitations & Methodological Transparency

To maintain academic rigor and transparency in the MCA project dissertation, the following methodological boundaries are explicitly documented:

1. **Sample-Disjointness vs. Distribution Independence:**
   - The Phase 3 Independent Test Vault is **100% sample-disjoint** from all previously evaluated images (zero ID overlap, zero SHA-256 collision, and near-duplicate filtered).
   - However, because it originates from `test-00001.parquet` (the same source shard as the Phase 2 1,500 Final Test Vault), it shares the same overarching web-crawl domain distribution, photographer demographics, and generator prompt batches as the Phase 2 test set.
   - It represents a **sample-held-out test split**, not a completely separate third-party benchmark distribution.
2. **Perceptual Hash Screening Limitations:**
   - Perceptual hashing (`dHash` / `pHash`) successfully eliminates near-duplicates, recompressed duplicates, and minor spatial shifts.
   - It does **not** guarantee the complete removal of all images originating from the same photographer session, scene series, or synthetic generator prompt family if the composition or subjects differ significantly.

---

## 7. Packaging & Pipeline Quarantine Safeguards

To prevent inadvertent test leakage during Phase 3 development:
1. **Excluded from Kaggle Bundles:** `datasets/processed/phase3_independent_vault/` will be strictly excluded from all `kaggle_packages/*.zip` archives.
2. **Excluded from Training Code:** No path in `scratch/kaggle_vit_finetuning_phase3_exp_e.py` or training manifests references this directory.
3. **Sealed Status:** The manifest will remain unread by model evaluation scripts until Experiment E training has finished and a formal candidate audit is authorized.

---

## 8. Summary of Vault Verification Record

| Parameter | Value | Verification Status |
| :--- | :--- | :---: |
| **Source Parquet Shard** | `datasets/raw/omnifake_set/image/test-00001.parquet` | Verified |
| **Total Rows in Shard** | 4,494 records | Verified |
| **Prior Used Records** | 1,500 records (`final_test_vault_manifest_1500.csv`) | Verified |
| **Unused Candidate Records** | 2,994 records (Real: 880, AI: 1465, Manip: 649) | Verified |
| **Exact SHA-256 Collisions** | 0 collisions against all historical manifests | Verified |
| **Near-Duplicates Flagged & Excluded** | 17 candidates (Real: 1, AI: 4, Manip: 12) | Verified |
| **Eligible Pool Remaining** | 2,977 candidates (Real: 879, AI: 1461, Manip: 637) | Verified |
| **Final Reserved Samples** | **1,800 images (Real: 600, AI: 600, Manipulated: 600)** | **100% Balanced** |
| **Sampling Random Seed** | `20261120` | Deterministic |
| **Extracted Images on Disk** | 1,800 files in `datasets/processed/phase3_independent_vault/extracted/` | Verified on disk |
| **Manifest File Path** | `datasets/processed/phase3_independent_vault/manifests/phase3_independent_test_vault_manifest_1800.csv` | Verified |
| **Manifest SHA-256 Digest** | `c76b8525ca28771e1dfac5a7cfccdbaea4b298002a6f1054360d9c8e32b5ac44` | Verified |
| **Evaluation / Inference State** | **ZERO INFERENCE RUN — COMPLETELY UNTOUCHED & SEALED** | **SEALED** |
| **Phase 3 Step 1 Status** | **COMPLETED & READY FOR REVIEW** | **READY** |
