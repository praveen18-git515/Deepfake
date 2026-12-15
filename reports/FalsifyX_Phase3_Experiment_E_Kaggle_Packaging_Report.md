# FalsifyX — Phase 3, Step 3: Experiment E Kaggle Packaging & Preflight Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Milestone:** Phase 3, Step 3 — Experiment E Kaggle Bundle Packaging & Preflight Audit  
**Operating Mode:** CONTROLLED PACKAGING AND PREFLIGHT VERIFICATION ONLY  
**Training Status:** ZERO TRAINING RUN LOCALLY — READY FOR KAGGLE UPLOAD  
**Date:** November 18, 2026  
**Status:** PACKAGING COMPLETE & 100% VERIFIED  

---

## 1. Executive Summary

This report establishes the final preflight verification and packaging record for **Experiment E** (`exp_e1` and `exp_e2`) targeting the Kaggle Tesla T4 GPU platform.

The complete training package has been compiled and cryptographically sealed into:
$$\text{kaggle\_packages/falsifyx\_phase3\_exp\_e\_bundle.zip}$$
- **Archive Size:** **1,082.74 MB** (1,135,330,121 bytes).
- **Archive SHA-256:** `cd49b2fed5c1ee3e03ceaf59f9b80fa7b71b5d71b94663a89005fc31bd14de13`.
- **Archive Integrity:** 100% Passed (CRC-32 verified across all 11,710 packaged entries; zero corrupted bytes).
- **Packaged Checkpoint:** `best_exp_b.pth` (SHA-256: `3cb096fc4cdce148555e022d40ef447cd5c5d9a61651d83e7101996f06985a67`, 100% match).
- **Test Vault Quarantine:** 100% Verified (0 Phase 3 test vault images, 0 Phase 2 test vault images, 0 canonical test images, and 0 credentials packaged).

---

## 2. Preprocessing Corrections & Bounding-Box Retention Audit

Task 1 required reviewing the preprocessing implementation and correcting claims regarding bounding-box preservation under deterministic center-cropping.

### 2.1 Correction of Bounding-Box Preservation Claims
> [!IMPORTANT]
> **CORRECTION OF CLAIM:**  
> A previous preliminary draft stated that deterministic center-crop guaranteed "100% preservation of manipulated regions." This statement is corrected based on direct empirical audit across all **3,600 training Manipulated images**:
> - Center-cropping does **not** preserve 100% of all bounding boxes. While the median area retained is **93.49%**, the 16-pixel border touched and partially clipped **56.86%** of manipulated bounding boxes.
> - Furthermore, exactly **1 image** (`image_6068e292ecb4a071`, box: `[5, 952, 93, 999]`) is located in the extreme corner and is completely excluded by the center crop window.

### 2.2 Empirical Audit on 3,600 Training Manipulated Samples
We audited the intersection between the `Resize(256) -> CenterCrop(224)` window ($[62.5, 937.5]$ in normalized $[0, 1000]$ space) and the ground-truth manipulation bounding boxes for all 3,600 training Manipulated samples:

| Bounding Box Retention Category | Criteria (Area Preserved) | Sample Count (N=3,600) | Percentage | Forensic Impact |
| :--- | :--- | :---: | :---: | :--- |
| **Fully Preserved** | $100\%$ inside crop window | **1,552** | **43.11%** | Full tampering region and perimeter context visible |
| **Partially Clipped (Moderate)**| $50.0\% \le \text{Area} < 100\%$ | **2,012** | **55.89%** | Majority of tampering preserved; minor edge truncation |
| **Partially Clipped (Severe)** | $0.0\% < \text{Area} < 50.0\%$ | **35** | **0.97%** | Significant boundary loss; model sees small fraction |
| **Completely Excluded** | $0.0\%$ inside crop window | **1** | **0.03%** | Tampering completely cropped (`image_6068e292ecb4a071`) |
| **Missing Annotations** | No box in Parquet | **0** | **0.00%** | All 3,600 samples have valid bounding boxes |
| **Summary Statistics** | **Mean Area Preserved: 91.04%** | **Median Area Preserved: 93.49%** | — | — |

### 2.3 Objective Assessment of Augmentations (E2)
- Non-spatial augmentations (JPEG recompression, Gaussian blur, `ColorJitter`) do **not** guarantee the retention of microscopic forensic artifacts; in fact, severe JPEG compression or blur intentionally suppresses high-frequency artifacts.
- However, their purpose in Experiment E2 is **regularization**: they prevent the model from overfitting to camera sensor noise or specific JPEG block alignments, forcing the network to attend to structural semantic and boundary inconsistencies.

---

## 3. Training Script & Checkpoint Loading Verification

The standalone training script [`scratch/kaggle_vit_finetuning_phase3_exp_e.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/scratch/kaggle_vit_finetuning_phase3_exp_e.py) was audited against all Task 2 specifications:

```mermaid
flowchart TD
    subgraph Architecture ["ViT-B/16 + ImageMLPClassifier"]
        BB["Backbone (Layers 8..11) + LN<br/>Dropout = 0.10 (38 Dropout layers)<br/>28,353,024 Trainable Params"]
        HEAD["ImageMLPClassifier (768 -> 256 -> 3)<br/>Dropout = 0.40<br/>198,147 Trainable Params"]
    end

    subgraph Preprocessing ["Dual-Mode Preprocessing"]
        E1["E1: augment=False (Deterministic Resize+CenterCrop)"]
        E2["E2: augment=True (Safe Non-Spatial Augmentation)"]
    end

    subgraph Optimization ["Regularized Training Schedule"]
        OPT["AdamW (Backbone WD=0.05, Head WD=0.02)"]
        SCH["Warmup (1 epoch) + Cosine Annealing (eta_min=1e-7)"]
        LOSS["CrossEntropyLoss (Label Smoothing=0.05, Weights=[1.15, 1.0, 1.15])"]
        ES["Early Stopping on Validation Loss (Patience = 2)"]
    end

    Preprocessing --> Architecture
    Architecture --> LOSS
    OPT -.-> Architecture
    SCH -.-> OPT
    LOSS --> ES
```

### 3.1 Strict Checkpoint Loading & Fallback Prevention
- In [`scratch/kaggle_vit_finetuning_phase3_exp_e.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/scratch/kaggle_vit_finetuning_phase3_exp_e.py#L192-L215), the checkpoint initialization was updated to raise an explicit `FileNotFoundError` if `--candidate_checkpoint` is missing or invalid.
- Silent fallback to random initialization is **strictly blocked**.
- All 156 keys were verified to load with `strict=True` into the regularized `EnhancedViTClassifier`.

### 3.2 Dual Experiment Modes
- **`--experiment exp_e1`:** Runs the pure Regularization Control Baseline (`augment=False`).
- **`--experiment exp_e2`:** Runs Regularization + Safe Non-Spatial Augmentation (`augment=True`).
- Separate output directories are automatically created: `output_dir/exp_e1/` and `output_dir/exp_e2/`.

---

## 4. Kaggle Bundle Packaging Audit

The ZIP package was constructed using [`scratch/package_and_verify_exp_e.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/scratch/package_and_verify_exp_e.py) and audited against all Task 4 requirements:

### 4.1 Bundle Inventory

| Package Entry | Type / Category | Item Count | Uncompressed Size | Cryptographic SHA-256 Digest |
| :--- | :--- | :---: | :---: | :--- |
| `train/` | Training Images (RGB JPEG/PNG) | **10,800** | ~775 MB | Verified 0 missing against manifest |
| `val/` | Validation Images (RGB JPEG/PNG) | **900** | ~65 MB | Verified 0 missing against manifest |
| `train_manifest_10800.csv` | Primary Training Manifest | 10,800 rows | 2,626,611 bytes | `a3134d9bdc1ca2fe45796013be0d2c32aee8e9371d054a99d21171599c511298` |
| `val_manifest_900.csv` | Primary Validation Manifest | 900 rows | 213,936 bytes | `c8aabd7bbddf049b9e75596b74d4c929eb9738f8066e814232807aae9812359e` |
| `val_legacy_manifest_450.csv` | Preserved Diagnostic Manifest | 450 rows | 85,449 bytes | `1db1e8c112ed5d488aaa2cf16a3aa666afd64c9870764c2eec592a41518d447d` |
| `manifests/*` | Duplicate Subdirectory Copies | 3 files | 2,925,996 bytes | Identical hashes to root manifests |
| `best_exp_b.pth` | Warm-Start Checkpoint | 1 file | 344,051,245 bytes | `3cb096fc4cdce148555e022d40ef447cd5c5d9a61651d83e7101996f06985a67` |
| `kaggle_vit_finetuning_phase3_exp_e.py`| Standalone Training Script | 1 file | 31,467 bytes | Verified executable |
| `dataset-metadata.json` | Kaggle Dataset Metadata | 1 file | 388 bytes | CC0-1.0 license header |
| `README_KAGGLE_INSTRUCTIONS.md` | Notebook Instructions | 1 file | 1,842 bytes | Step-by-step CLI commands |
| **Total Archive** | **ZIP File** | **11,710** | **~1.18 GB uncomp.** | **`cd49b2fed5c1ee3e03ceaf59f9b80fa7b71b5d71b94663a89005fc31bd14de13`** |

### 4.2 Test Vault Exclusion Verification
The archive was scanned using an automated name and pattern filter:
- Phase 3 1,800-image Independent Test Vault: **0 files included (100% EXCLUDED)**.
- Phase 2 1,500-image Final Test Vault: **0 files included (100% EXCLUDED)**.
- Phase 1 450-image Canonical Test Split: **0 files included (100% EXCLUDED)**.
- Sensitive credentials, API keys, and environment files: **0 files found (100% CLEAN)**.

---

## 5. Kaggle Execution Guide & Commands

Once uploaded to Kaggle as a dataset (e.g. `falsifyx-phase3-exp-e-bundle`), the user can run either experiment via a Kaggle notebook with GPU accelerator enabled (1x NVIDIA Tesla T4):

### 5.1 Experiment E1 (Regularization Control Baseline)
```bash
python kaggle_vit_finetuning_phase3_exp_e.py \
    --experiment exp_e1 \
    --train_manifest train_manifest_10800.csv \
    --val_manifest val_manifest_900.csv \
    --legacy_val_manifest val_legacy_manifest_450.csv \
    --candidate_checkpoint best_exp_b.pth \
    --output_dir /kaggle/working/FalsifyX_Phase3_ExpE \
    --epochs 10 \
    --patience 2 \
    --batch_size 16 \
    --grad_accum 2 \
    --backbone_lr 3e-6 \
    --head_lr 8e-5 \
    --backbone_wd 0.05 \
    --head_wd 0.02 \
    --label_smoothing 0.05 \
    --backbone_dropout 0.10 \
    --mlp_dropout 0.40
```

### 5.2 Experiment E2 (Regularization + Safe Augmentation)
```bash
python kaggle_vit_finetuning_phase3_exp_e.py \
    --experiment exp_e2 \
    --train_manifest train_manifest_10800.csv \
    --val_manifest val_manifest_900.csv \
    --legacy_val_manifest val_legacy_manifest_450.csv \
    --candidate_checkpoint best_exp_b.pth \
    --output_dir /kaggle/working/FalsifyX_Phase3_ExpE \
    --epochs 10 \
    --patience 2 \
    --batch_size 16 \
    --grad_accum 2 \
    --backbone_lr 3e-6 \
    --head_lr 8e-5 \
    --backbone_wd 0.05 \
    --head_wd 0.02 \
    --label_smoothing 0.05 \
    --backbone_dropout 0.10 \
    --mlp_dropout 0.40
```

---

## 6. Preflight Checklist & Readiness Declaration

| Preflight Check Item | Verification Status | Notes / Evidence |
| :--- | :---: | :--- |
| **All 10,800 train images accessible** | **100% PASSED** | Verified on disk and in ZIP |
| **All 900 validation images accessible** | **100% PASSED** | Verified on disk and in ZIP |
| **Zero train/val overlap** | **100% PASSED** | 0 sample ID, 0 SHA-256, 0 cluster collisions |
| **Warm-start checkpoint SHA-256 match** | **100% PASSED** | Digest `3cb096fc4cdce...` verified |
| **Strict checkpoint loading (no fallback)** | **100% PASSED** | Explicit `FileNotFoundError` enforced |
| **Bounding-box retention audit** | **100% PASSED** | 43.11% full, 55.89% moderate, 0.97% severe, 1 excluded |
| **Augmentation safety verified** | **100% PASSED** | Spatial cropping unconstrained avoided; safe non-spatial only |
| **Deterministic validation verified** | **100% PASSED** | Max difference across 5 runs = 0.0 |
| **Phase 3 Test Vault quarantined** | **100% PASSED** | 0 test images in ZIP; vault sealed |
| **ZIP archive CRC-32 integrity** | **100% PASSED** | 0 corrupt files across 11,710 entries |
| **Local production models untouched** | **100% PASSED** | Production weights, routes, and video models 100% intact |
| **Phase 3 Step 3 Readiness** | **READY FOR REVIEW** | Awaiting user authorization before Kaggle upload |
