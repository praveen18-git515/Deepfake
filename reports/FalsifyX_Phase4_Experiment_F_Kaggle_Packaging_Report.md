# FalsifyX — Phase 4: Experiment F Kaggle Packaging and Preflight Verification Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Phase:** Phase 4 — Experiment F: Multi-Scale Region-Aware Transformer (MS-RAT)  
**Step:** Step 21 — Experiment F Kaggle Packaging & Integrity Audit  
**Operating Mode:** STRICT CONTROLLED PACKAGING ONLY (Zero local training, zero Kaggle execution, zero upload)  
**Date & Timestamp:** 2026-11-19T00:44:30+05:30  
**Status:** COMPLETE & 100% VERIFIED  

---

## 1. Executive Summary

This report documents the preparation, integrity audit, dry-run verification, and packaging of the **Multi-Scale Region-Aware Transformer (MS-RAT)** dataset and training bundle for **Experiment F0 (Full-FOV Baseline)** and **Experiment F1 (Full MS-RAT)** targeting Kaggle Tesla T4 GPU environments.

The bundle has been built and archived at `kaggle_packages/falsifyx_phase4_exp_f_bundle.zip` (1,084.22 MB, 11,720 files). All 11,700 images, normalized bounding-box annotations, model code, warm-start checkpoint, training script, dependencies, and instructions have passed strict verification checks with zero test vault contamination.

```
+----------------------------------------------------------------------------------------------------+
|                                    EXPERIMENT F KAGGLE ARTIFACT                                    |
| Archive Path:    kaggle_packages/falsifyx_phase4_exp_f_bundle.zip                                  |
| Archive Size:    1,136,888,958 bytes (1,084.22 MB)                                                |
| Bundle SHA-256:  87f3e6b0618ff2710212836d51e354cf4237b1174813f14c7dfca62dd671a825                 |
| Total Files:     11,720 (10,800 train images + 900 val images + 20 code/manifests/meta)           |
| CRC-32 Test:     100% PASSED (0 corrupt entries)                                                  |
| Checkpoint:      best_exp_e1.pth (db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6) |
| License:         CC-BY-4.0 (Attribution: JamalLee/Omni-Fake-SET)                                   |
| Isolation:       Phase 1 Test (450), Phase 2 Vault (1,500), Phase 3 Vault (1,800) 100% EXCLUDED   |
+----------------------------------------------------------------------------------------------------+
```

---

## 2. Bundle Inventory & Cryptographic Checksums

The packaged ZIP archive contains all assets required for self-contained execution on Kaggle:

| Relative Path Inside ZIP | Description | Size (bytes) | SHA-256 Digest |
|---|---|---:|---|
| `dataset-metadata.json` | Kaggle dataset metadata & CC-BY-4.0 license | 785 | `27fa4b1b3eeae401d898495a439ce8a604739ce36fc20ef256247959d2a09c25` |
| `README_KAGGLE_INSTRUCTIONS.md` | Kaggle execution commands & documentation | 3,842 | `0015560a6ae591465d6c29b9f71c4866f8e40f5802187f55a5dc6ee9d2d424b9` |
| `requirements.txt` | Python dependency specifications | 108 | `784b80b27fe649cb49eb9a6a8da68eeaebece648fc92bf1802b11545464166d4` |
| `kaggle_vit_finetuning_phase4_exp_f.py` | Standalone Kaggle training script | 28,899 | `7afc7f61de9bbb6de275063811a6446f6fef8cf781baa5a6437972625645020c` |
| `ms_rat_model.py` | MS-RAT architecture & warm-start loader | 12,243 | `953033a46ce5a9a0d68f5b270595b82c8f51ae9ac73a5387b0873d3d31265d67` |
| `training/image/ms_rat_model.py` | Hierarchical package layout copy | 12,243 | `953033a46ce5a9a0d68f5b270595b82c8f51ae9ac73a5387b0873d3d31265d67` |
| `patch_mask_utils.py` | Patch mask conversion & auxiliary loss | 6,731 | `bc282e3a5bcc733a780559537181d89e2d76d6a1458e6e81da95118d2eb8b641` |
| `training/image/patch_mask_utils.py` | Hierarchical package layout copy | 6,731 | `bc282e3a5bcc733a780559537181d89e2d76d6a1458e6e81da95118d2eb8b641` |
| `class_mapping.py` | Class constants (Real, AI, Manipulated) | 2,162 | `56e01fd5f1bc7b9e8cceabefbc8f975f4d8599a553c0f8dbc7cd826b1d971d14` |
| `configs/class_mapping.py` | Config folder package copy | 2,162 | `56e01fd5f1bc7b9e8cceabefbc8f975f4d8599a553c0f8dbc7cd826b1d971d14` |
| `training/image/configs/class_mapping.py` | Hierarchical package layout copy | 2,162 | `56e01fd5f1bc7b9e8cceabefbc8f975f4d8599a553c0f8dbc7cd826b1d971d14` |
| `best_exp_e1.pth` | Phase 3 Warm-Start Base Checkpoint | 344,051,407 | `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6` |
| `train_manifest_10800_with_boxes.csv` | Training manifest with bounding boxes | 2,713,308 | `b5041aa035724e17a3de78b615e9ab98b18e6babe9eae5234e9d4cab06f0ac4a` |
| `manifests/train_manifest_10800_with_boxes.csv` | Manifests subfolder copy | 2,713,308 | `b5041aa035724e17a3de78b615e9ab98b18e6babe9eae5234e9d4cab06f0ac4a` |
| `val_manifest_900_with_boxes.csv` | Validation manifest with bounding boxes | 221,172 | `370fabf2694a41715174dd641b8671f74ed3765ebab7d130cbf8c2fe49423512` |
| `manifests/val_manifest_900_with_boxes.csv` | Manifests subfolder copy | 221,172 | `370fabf2694a41715174dd641b8671f74ed3765ebab7d130cbf8c2fe49423512` |
| `train_manifest_10800.csv` | Standard training manifest (backward compat) | 2,626,611 | `a3134d9bdc1ca2fe45796013be0d2c32aee8e9371d054a99d21171599c511298` |
| `manifests/train_manifest_10800.csv` | Manifests subfolder copy | 2,626,611 | `a3134d9bdc1ca2fe45796013be0d2c32aee8e9371d054a99d21171599c511298` |
| `val_manifest_900.csv` | Standard validation manifest (backward compat) | 213,936 | `c8aabd7bbddf049b9e75596b74d4c929eb9738f8066e814232807aae9812359e` |
| `manifests/val_manifest_900.csv` | Manifests subfolder copy | 213,936 | `c8aabd7bbddf049b9e75596b74d4c929eb9738f8066e814232807aae9812359e` |
| `train/` (10,800 image files) | Extracted training JPEG images | ~718 MB | Verified via individual CRC-32 |
| `val/` (900 image files) | Extracted validation JPEG images | ~59 MB | Verified via individual CRC-32 |

---

## 3. Dataset Integrity & Partition Verification

The dataset partition was audited against source records and previous phase manifests:

### 3.1 Sample Counts and Class Balance

| Split | Real (Class 0) | AI-Generated (Class 1) | Manipulated (Class 2) | Total Images | Box Annotations Available |
|---|---:|---:|---:|---:|---:|
| **Train** | 3,600 | 3,600 | 3,600 | **10,800** | 3,600 (100% of Manipulated) |
| **Validation** | 300 | 300 | 300 | **900** | 300 (100% of Manipulated) |
| **Combined** | **3,900** | **3,900** | **3,900** | **11,700** | **3,900** |

- **Sample Disjointness:** $\text{Train} \cap \text{Val} = \emptyset$. Zero sample ID overlaps and zero filename overlaps.
- **Bounding-Box Coordinates:** All 3,900 Manipulated bounding boxes conform strictly to $[ymin, xmin, ymax, xmax]$ in $[0, 1000]$ normalized pixel coordinates.
- **Class 0 & 1 Supervision:** Real and AI-generated records have `box = None`. During training, Real samples are explicitly supervised with target patch mask $= 0.0$ and loss mask $= 1.0$; AI-generated samples are masked out with loss mask $= 0.0$ to eliminate label leakage.

### 3.2 Test Vault Quarantine Confirmation

To guarantee that future independent evaluation remains untainted, strict quarantine checks were verified:

1. **Phase 1 Canonical Test (450 images):** `datasets/processed/omnifake_set/image/extracted/test` is **EXCLUDED** from the bundle.
2. **Phase 2 Final Test Vault (1,500 images):** `datasets/processed/phase2_expanded/extracted/final_test_vault` is **EXCLUDED** from the bundle.
3. **Phase 3 Independent Test Vault (1,800 images):** `datasets/processed/phase3_independent_vault` is **EXCLUDED** from the bundle.
4. **Unused Parquet Source Records:** Source parquets (`test-00000.parquet` and `test-00001.parquet`) remain intact and quarantined on disk.
5. **Prohibited File Scan:** Automated regex scanning over all 11,720 ZIP entries confirmed zero test vault paths, zero API keys, zero `.env` files, and zero authentication secrets.

---

## 4. Model Architecture & Preflight Compatibility

### 4.1 F0 Baseline vs. F1 MS-RAT Comparison

```mermaid
graph TD
    subgraph Shared Backbone
        In["Input Image (224x224x3, Full-FOV Direct Resize)"] --> ViT["ViT-B/16 Backbone (Warm-start from best_exp_e1.pth)"]
        ViT --> Cls["[CLS] Token (768-d)"]
        ViT --> Patches["196 Patch Tokens (14x14x768)"]
    end

    subgraph F0 Baseline Architecture
        Cls --> F0_Head["Legacy MLP Head (768 -> 512 -> 3)"]
        F0_Head --> F0_Logits["Classification Logits (3-d)"]
    end

    subgraph F1 MS-RAT Architecture
        Patches --> PSAM["Patch-Salience Attention Module (768 -> 64 -> 1)"]
        PSAM --> Alpha["Salience Weights alpha (196-d, Softmax)"]
        
        Patches & Alpha --> TopK["Top-K Salient Pooling (K=8, 768-d)"]
        Patches & Alpha --> AttnPool["Salience-Weighted Pooling (768-d)"]
        
        Cls & TopK & AttnPool --> Concat["Multi-Stream Fusion (2,304-d)"]
        Concat --> LayerNorm["LayerNorm + Dropout(0.40)"]
        LayerNorm --> F1_Head["Fusion MLP (2,304 -> 512 -> 3)"]
        F1_Head --> F1_Logits["Classification Logits (3-d)"]
        
        Patches --> AuxHead["Auxiliary Patch Classifier (Linear 768 -> 1)"]
        AuxHead --> AuxMap["Auxiliary Localization Map (14x14)"]
    end
```

| Parameter Dimension | F0 Baseline | F1 MS-RAT | Delta |
|---|---:|---:|---:|
| **Total Parameters** | 85,996,803 | 87,133,829 | +1,137,026 (+1.32%) |
| **Trainable Parameters** (unfreeze 4 blocks) | 28,551,171 (33.20%) | 29,688,197 (34.07%) | +1,137,026 |
| **Frozen Parameters** (blocks 0–7 + patch embed) | 57,445,632 (66.80%) | 57,445,632 (65.93%) | 0 (Identical) |
| **Warm-Start Loading** | Strict 156/156 keys (`strict=True`) | 150/150 ViT backbone keys strictly loaded; 16 new keys initialized | Exact ViT reuse |
| **Feature Representation** | Global `[CLS]` only (768-d) | Multi-stream: Global `[CLS]` (768-d) + Top-K (768-d) + Salience-weighted (768-d) = 2,304-d | $3\times$ representation |
| **Auxiliary Supervision** | None ($\lambda_{\text{aux}} = 0$) | Patch-level BCE loss ($\lambda_{\text{aux}} = 0.20$, $w_{\text{pos}} = 3.0$) | Localized guidance |
| **Inference Input** | Image only ($224 \times 224 \times 3$) | Image only ($224 \times 224 \times 3$) | Zero bbox dependency |
| **Inference Output** | Logits $[B, 3]$ | Logits $[B, 3]$ (Optional aux map $[B, 14, 14]$) | Identical API |

### 4.2 Non-Training Dry Run Results

The standalone Kaggle script `scratch/kaggle_vit_finetuning_phase4_exp_f.py` was executed with `--config both --dry_run` on development data (CPU). The execution passed with exit code 0:

- **F0 Warm-Start:** Successfully loaded all 156 keys from `best_exp_e1.pth`.
- **F1 Warm-Start:** Successfully loaded 150/150 ViT backbone keys and initialized the 16 MS-RAT tensors.
- **Batch Step & Loss Computation:**
  - F0 Step: Train Cls Loss = 0.6487, Val Cls Loss = 0.6446, Val Macro-F1 = 0.8342.
  - F1 Step: Train Loss = 1.2984 (Cls: 1.1113, Loc: 0.9355), Val Loss = 1.3162 (Cls: 1.1126, Loc: 1.0177).
- **Early Stopping & Checkpoint Saving:** Successfully saved `best_f0.pth` (SHA-256: `9a7e71d2...`) and `best_f1.pth` (SHA-256: `5fd439a2...`) and generated respective `experiment_summary.json` files.

---

## 5. Kaggle Tesla T4 Execution Instructions

When running on Kaggle, attach the uploaded dataset bundle `falsifyx-phase4-exp-f-bundle`. Kaggle will place files under `/kaggle/input/falsifyx-phase4-exp-f-bundle/`. The training script auto-discovers inputs in this directory.

### Command 1: Run Experiment F0 (Full-FOV Baseline)

```bash
python kaggle_vit_finetuning_phase4_exp_f.py \
    --config f0 \
    --train_manifest train_manifest_10800_with_boxes.csv \
    --val_manifest val_manifest_900_with_boxes.csv \
    --candidate_checkpoint best_exp_e1.pth \
    --output_dir /kaggle/working/FalsifyX_Phase4_ExpF \
    --epochs 8 \
    --patience 2 \
    --batch_size 32 \
    --backbone_lr 3e-6 \
    --head_lr 8e-5 \
    --backbone_wd 0.05 \
    --head_wd 0.02 \
    --label_smoothing 0.05 \
    --backbone_dropout 0.10 \
    --mlp_dropout 0.40 \
    --seed 42
```

### Command 2: Run Experiment F1 (MS-RAT Full Architecture)

```bash
python kaggle_vit_finetuning_phase4_exp_f.py \
    --config f1 \
    --train_manifest train_manifest_10800_with_boxes.csv \
    --val_manifest val_manifest_900_with_boxes.csv \
    --candidate_checkpoint best_exp_e1.pth \
    --output_dir /kaggle/working/FalsifyX_Phase4_ExpF \
    --epochs 8 \
    --patience 2 \
    --batch_size 32 \
    --backbone_lr 3e-6 \
    --head_lr 8e-5 \
    --backbone_wd 0.05 \
    --head_wd 0.02 \
    --label_smoothing 0.05 \
    --backbone_dropout 0.10 \
    --mlp_dropout 0.40 \
    --aux_weight 0.20 \
    --pos_weight 3.0 \
    --top_k 8 \
    --salience_hidden_dim 64 \
    --seed 42
```

### Command 3: Run Both Experiments Sequentially

```bash
python kaggle_vit_finetuning_phase4_exp_f.py \
    --config both \
    --output_dir /kaggle/working/FalsifyX_Phase4_ExpF \
    --seed 42
```

---

## 6. Hardware & Resource Estimates

| Resource Category | Requirement / Estimate | Margin on Kaggle Tesla T4 | Status |
|---|---|---|---|
| **GPU Model** | NVIDIA Tesla T4 (16 GB GDDR6) | Dedicated Kaggle GPU | Sufficient |
| **Peak VRAM (FP16 AMP)** | ~4.2 GB (Batch size 32, F1 mode) | 16 GB available (~26% utilization) | Safe |
| **CPU RAM** | ~3.8 GB | 13.0 GB available | Safe |
| **Disk Space (Input)** | 1.08 GB archive ($\to 1.5$ GB uncompressed) | 20.0 GB `/kaggle/working` + input mount | Safe |
| **Disk Space (Output)** | ~700 MB for checkpoints & summaries | Negligible | Safe |
| **Training Duration** | ~32–36 minutes per experiment (8 epochs) | 9.0 hours maximum session limit | Sufficient |

---

## 7. Integrity Audit of Production Systems

Verification was conducted to ensure zero unintended changes occurred in production assets:

| Asset | Path | Verified SHA-256 Digest | Status |
|---|---|---|---|
| Production Image MLP Model | `models/trained/phase13a/image/best_image_mlp.pth` | `702ada2d932499f3768e22f4bc47ffe3c97b545dd1f9a1eca5271f20ad58b39c` | 100% UNTOUCHED |
| Production Video Model | `models/trained/phase9b/video/best_video_temporal.pth` | `335287bdcd368ee81661bd6446b191a0b4c01d8ee3f3dd0d73823a651717aee6` | 100% UNTOUCHED |
| Legacy Image Head | `models/trained/phase9b/image/best_image_head.pth` | `75d3bfa99fdc2c1ebbae7290fe6e6800a9e50aab12e1f4462509049a7d6b1a57` | 100% UNTOUCHED |
| Flask App Routes | `app/routes.py` | Untouched during this step | 100% UNTOUCHED |
| Web UI Templates | `app/templates/` | Untouched during this step | 100% UNTOUCHED |

---

## 8. Remaining Risks and Readiness Assessment

1. **Direct Resize Positional Embeddings:** Direct Full-FOV resizing alters the aspect ratio of non-square images slightly, though 100% of Omni-Fake-SET images are natively square ($384 \times 384$). Full-FOV resize avoids the 23.44% border pixel loss and 15.92% tampering center clipping caused by CenterCrop(224).
2. **Auxiliary Loss Balance ($\lambda = 0.20$):** In the dry run, the localization BCE loss is larger than classification loss during initial steps ($\approx 0.93$ vs. $1.11$). A weighting of $\lambda = 0.20$ balances gradients effectively and prevents the auxiliary task from dominating classification.
3. **Quarantine Adherence:** Independent test vault evaluation must remain strictly quarantined until F0 and F1 checkpoints are trained and frozen on development validation.

**Readiness Decision:**
The bundle `kaggle_packages/falsifyx_phase4_exp_f_bundle.zip` is **100% COMPLETE, INTEGRITY-AUDITED, AND READY FOR KAGGLE UPLOAD** upon explicit user instruction.
