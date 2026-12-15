# FalsifyX — Phase 3 Experiment E1 Independent Evaluation Preflight Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Stage:** Phase 3 — Step 16: Model Lock & Independent Vault Evaluation Preflight  
**Operating Mode:** STRICT READ-ONLY AUDIT & PREFLIGHT VERIFICATION (INFERENCE HELD)  
**Date:** 2026-11-18  

---

## 1. Executive Summary

This preflight report certifies the readiness of **Phase 3 Experiment E1** (Regularization Control Baseline) for evaluation on the sealed **Phase 3 Independent Test Vault (1,800 images)**.

All cryptographic hashes, model architecture definitions, weights parameters, dataset integrity checks, and inference pipelines have been independently audited and verified with **100% compliance**. In accordance with Phase 3 protocol constraints, **no test inference has been executed**. Model weights and evaluation data remain completely untouched and isolated.

| Verification Dimension | Expected / Specification | Verified Value / Status | Result |
| :--- | :--- | :--- | :---: |
| **Selected Checkpoint** | `kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth` | Confirmed on disk (344,051,407 bytes) | **PASS** |
| **Checkpoint SHA-256** | `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6` | `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6` | **MATCH (Exact)** |
| **Model Architecture** | ViT-B/16 + `ImageMLPClassifier` (156 parameter keys) | All 156 keys loaded with `strict=True` (0 missing, 0 unexpected) | **PASS** |
| **Parameters & State** | 85,996,803 total parameters | 0 trainable in `eval()` mode (`training=False`) | **LOCKED** |
| **Class Ordering** | `0: Real`, `1: AI-generated`, `2: Manipulated` | Aligned with `configs/class_mapping.py` | **LOCKED** |
| **Test Vault Manifest** | `datasets/processed/phase3_independent_vault/manifests/phase3_independent_test_vault_manifest_1800.csv` | Confirmed on disk (275,548 bytes) | **PASS** |
| **Manifest SHA-256** | `c76b8525ca28771e1dfac5a7cfccdbaea4b298002a6f1054360d9c8e32b5ac44` | `c76b8525ca28771e1dfac5a7cfccdbaea4b298002a6f1054360d9c8e32b5ac44` | **MATCH (Exact)** |
| **Image Files on Disk** | Exactly 1,800 images (600 Real, 600 AI, 600 Manipulated) | 1,800 files accessible, 0 missing | **PASS** |
| **Per-Image Byte Hashes** | 1,800 SHA-256 hashes matching manifest | 1,800 / 1,800 SHA-256 byte hashes verified (0 mismatch) | **100% MATCH** |
| **Contamination / Leakage**| 0 sample ID or source row overlap with all dev splits | 0 overlaps with Train (10,800), Val (900), Legacy (450), Vault-1 (1,500) | **ISOLATED** |
| **Preprocessing** | Canonical EXIF $\to$ RGB $\to$ Resize(256) $\to$ CenterCrop(224) $\to$ Normalize | Fully deterministic, 0 random augmentation | **VERIFIED** |
| **Evaluation Script** | `scratch/evaluate_phase3_exp_e1_independent_vault.py` | Preflight executed (`--preflight_only`), exited code 0 | **READY** |
| **Test Inference Status**| Strictly held until explicit user authorization | 0 test images evaluated, `evaluation/` directory uncreated | **STOPPED** |

---

## 2. Checkpoint Verification & Training Provenance

### 2.1 File Identity & Cryptographic Hash
- **Local File Path:** `kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth`
- **File Size:** 344,051,407 bytes (328.11 MB)
- **Computed SHA-256:** `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`
- **Expected SHA-256:** `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`
- **Verification Status:** **IDENTICAL (Byte-for-byte verified)**

### 2.2 Model Training Provenance (Kaggle Tesla T4 Run)
The checkpoint was generated from the execution of `scratch/kaggle_vit_finetuning_phase3_exp_e.py` on Kaggle (`exp_e1` branch) with the following verified hyperparameter profile:
- **Warm-Start Base:** Phase 2 Experiment B Checkpoint (`best_exp_b.pth`, SHA-256: `3cb096fc4cdce148555e022d40ef447cd5c5d9a61651d83e7101996f06985a67`)
- **Unfrozen Blocks:** Top 4 transformer blocks (layers 8, 9, 10, 11) + final LayerNorm + MLP Head (28,551,171 trainable parameters during training)
- **Regularization Pipeline:**
  - Backbone internal dropout: $0.10$ (active across all 38 self-attention and projection dropout nodes)
  - Head dropout: $0.40$ (in `ImageMLPClassifier`)
  - Differential learning rates: $\eta_{\text{backbone}} = 3 \times 10^{-6}$, $\eta_{\text{head}} = 8 \times 10^{-5}$
  - Weight decay: $0.05$ (backbone), $0.02$ (head)
  - Label smoothing: $\alpha = 0.05$
  - Class weights: $[1.15, 1.00, 1.15]$ (giving $+15\%$ penalization for Real and Manipulated errors)
  - Data Augmentation: **None** (pure deterministic control baseline)

### 2.3 Verified In-Domain Validation Performance
From `kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/experiment_summary.json`:
- **Best Validation Epoch:** Epoch 5 (of 7 total epochs)
- **Best Validation Loss:** **0.4646** (divergence successfully mitigated compared to Phase 2)
- **Validation Accuracy:** **90.00%** (810/900 correct)
- **Validation Macro-F1:** **0.8999**
- **Per-Class Validation Performance (Epoch 5):**
  - **Real (Class 0):** Precision: $88.89\%$, Recall: $88.00\%$, F1: $0.8844$ ($264/300$ TP, $33$ FP, $36$ FN)
  - **AI-generated (Class 1):** Precision: $90.26\%$, Recall: $92.67\%$, F1: $0.9145$ ($278/300$ TP, $30$ FP, $22$ FN)
  - **Manipulated (Class 2):** Precision: $90.85\%$, Recall: $89.33\%$, F1: $0.9008$ ($268/300$ TP, $27$ FP, $32$ FN)
- **Validation Confusion Matrix (Epoch 5, N=900):**
  $$\begin{bmatrix} 264 & 15 & 21 \\ 16 & 278 & 6 \\ 17 & 15 & 268 \end{bmatrix}$$
- **Real $\leftrightarrow$ Manipulated Mutual Confusion on Validation:** $21 + 17 = 38$ errors (down from $>40$ in Phase 2).
- **Selection Decision:** Experiment E1 achieved the target $90.00\%$ validation accuracy and has been locked as the primary candidate. Experiment E2 is preserved but not selected for evaluation.

---

## 3. Model Architecture & Parameter Lock

### 3.1 Network Topology
```
EnhancedViTClassifier
└── vit: VisionTransformer (ViT-B/16)
    ├── conv_proj: Conv2d(3, 768, kernel_size=(16, 16), stride=(16, 16))
    ├── class_token: Parameter(1, 1, 768)
    ├── encoder: Encoder
    │   ├── pos_embedding: Parameter(1, 197, 768)
    │   ├── dropout: Dropout(p=0.10)
    │   ├── layers: Sequential(12 EncoderBlocks)
    │   └── ln: LayerNorm((768,), eps=1e-05)
    └── heads: Heads
        └── head: ImageMLPClassifier
            ├── 0: Linear(in_features=768, out_features=256, bias=True)
            ├── 1: LayerNorm((256,), eps=1e-05)
            ├── 2: GELU(approximate='none')
            ├── 3: Dropout(p=0.40)
            └── 4: Linear(in_features=256, out_features=3, bias=True)
```

### 3.2 State Dictionary Verification
- **Total State Dictionary Tensors:** 156
- **Missing Keys:** 0
- **Unexpected Keys:** 0
- **Total Parameters:** 85,996,803
- **Inference Parameter State:** When set to `model.eval()`, all dropout operations are bypassed deterministically.
- **Inference Mode:** Wrapped with `torch.inference_mode()`, preventing autograd tracking and minimizing VRAM/RAM overhead.
- **Dummy Input Verification:** A forward pass with a dummy tensor `(2, 3, 224, 224)` on CPU confirmed an exact output shape of `torch.Size([2, 3])` with finite real activations.

### 3.3 Locked Class Order
The class indices are strictly locked across datasets, configuration dictionaries, and model heads:
- **Class 0:** `Real` (Authentic camera captures)
- **Class 1:** `AI-generated` (Full synthetic generation via Midjourney, DALL-E, SD, etc.)
- **Class 2:** `Manipulated` (Photoshop splicing, inpainting, face-swapping, copy-move)

---

## 4. Test Vault Integrity & Isolation Audit

### 4.1 Manifest Cryptographic Verification
- **Manifest Path:** `datasets/processed/phase3_independent_vault/manifests/phase3_independent_test_vault_manifest_1800.csv`
- **File Size:** 275,548 bytes
- **Computed SHA-256:** `c76b8525ca28771e1dfac5a7cfccdbaea4b298002a6f1054360d9c8e32b5ac44`
- **Expected SHA-256:** `c76b8525ca28771e1dfac5a7cfccdbaea4b298002a6f1054360d9c8e32b5ac44`
- **Verification Status:** **EXACT MATCH**

### 4.2 File Existence & Per-Image Hash Audit
All 1,800 images referenced in the manifest were verified directly against the filesystem:
- **Total Samples in Manifest:** 1,800
- **Class Balance:**
  - Real: **600**
  - AI-generated: **600**
  - Manipulated: **600**
- **Missing Files:** **0**
- **Unreadable / Corrupted Images:** **0**
- **Per-Image Byte Hashes:** All 1,800 files match their manifest-declared `image_sha256` checksums with **0 mismatches**.

### 4.3 Data Isolation & Contamination Check
The sample IDs and source Parquet row indices of all 1,800 vault samples were cross-checked against all training, validation, and historical test sets:

| Dataset Manifest Checked | Split Role | Total Records | Overlapping Sample IDs | Overlapping Source Rows | Contamination Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `train_manifest_10800.csv` | Phase 2/3 Training | 10,800 | **0** | **0** | **CLEAN (Disjoint)** |
| `val_manifest_900.csv` | Phase 2/3 Validation | 900 | **0** | **0** | **CLEAN (Disjoint)** |
| `val_legacy_manifest_450.csv` | Phase 1/2 Diagnostic Val | 450 | **0** | **0** | **CLEAN (Disjoint)** |
| `final_test_vault_manifest_1500.csv`| Phase 2 Test Vault | 1,500 | **0** | **0** | **CLEAN (Disjoint)** |

In addition, during Step 1 preparation, candidate images were screened against 16,780 reference images using vectorized `dHash` and `pHash` (Hamming distance $\le 4$), excluding 17 near-duplicates.

### 4.4 Shard-Level Relationship & Generalization Boundaries
> [!IMPORTANT]
> **Honest Scientific Generalization Disclosure:**
> 1. The 1,800 images in this vault were sampled from `test-00001.parquet` of the Omni-Fake-SET distribution.
> 2. Although strictly sample-disjoint and near-duplicate screened from training and validation data, these images originate from the same underlying dataset collection methodology.
> 3. Evaluating on this vault measures **unseen held-out in-distribution generalization**. It does **not** demonstrate out-of-distribution generalizability across completely external datasets (e.g., FaceForensics++, DeepfakeDetection, or fresh web-crawls).
> 4. **Zero Model Selection Feedback:** This vault was created prior to Experiment E training and has never been evaluated. Its results must serve as a final benchmark and must not be used to tune further hyperparameters.

---

## 5. Preprocessing Pipeline Verification

The evaluation script replicates the canonical, deterministic validation preprocessing without stochastic augmentation:

```mermaid
flowchart LR
    A["Raw Image File (Disk)"] --> B["Safe EXIF Transpose"]
    B --> C["RGB Mode Convert"]
    C --> D["Resize(256, Bilinear)"]
    D --> E["CenterCrop(224)"]
    E --> F["ToTensor()"]
    F --> G["Normalize(ImageNet Mean/Std)"]
    G --> H["Tensor (1, 3, 224, 224) to Model"]
```

### 5.1 Preprocessing Safeguards
1. **EXIF Transpose:** Guarantees smartphone and camera rotation flags do not cause spatial distortion.
2. **RGB Mode Enforced:** Drops alpha channels (RGBA $\to$ RGB) and converts grayscale (L $\to$ RGB) consistently.
3. **Deterministic Center Crop:**
   - As audited in Step 4 across 3,600 training manipulated images, `Resize(256) -> CenterCrop(224)` retains **91.04% mean** and **93.49% median** manipulated region area.
   - 43.11% of manipulated regions are 100% inside the crop; 55.89% retain $>50\%$ area; only 0.03% (1 sample) was fully clipped.
   - Deterministic center crop avoids the severe background-slicing false-positive issue caused by random spatial cropping.
4. **Zero Randomness:** Inference involves zero random rotations, zero random cropping, zero stochastic color jitter, and exactly **one deterministic forward pass per image**.

---

## 6. Evaluation Script Implementation & Preflight Verification

### 6.1 Script Identity & Capabilities
- **Script Location:** [scratch/evaluate_phase3_exp_e1_independent_vault.py](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/scratch/evaluate_phase3_exp_e1_independent_vault.py)
- **Device Support:** Auto-detects CUDA/GPU, with seamless fallback to CPU.
- **Batch Processing:** Defaults to batch size 16 (or 8 via `--batch_size 8`), avoiding VRAM/RAM spikes.
- **Safety Mode:** Includes `--preflight_only` flag that executes all hash, model, and dataset validations without running test inference.

### 6.2 Preflight Test Execution Result
The script was executed in `--preflight_only` mode under the `phase2` virtual environment:
```
================================================================================
STARTING FALSIFYX EXPERIMENT E1 PREFLIGHT VERIFICATION
================================================================================

[1/5] Checking Model Checkpoint...
  Checkpoint Path:   kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth
  Checkpoint Size:   344,051,407 bytes
  Checkpoint SHA256: db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6
  --> Checkpoint cryptographic verification: PASSED

[2/5] Checking Architecture & Strict Loading on cpu...
  Total Parameters:     85,996,803
  Trainable Parameters: 0 (guaranteed 0 in locked eval mode)
  Training Mode Active: False (must be False)
  Dummy Forward Pass:   Output shape torch.Size([2, 3]) -> PASSED
  --> Model architecture & parameter lock: PASSED

[3/5] Checking Test Vault Manifest...
  Manifest Path:     datasets/processed/phase3_independent_vault/manifests/phase3_independent_test_vault_manifest_1800.csv
  Manifest SHA256:   c76b8525ca28771e1dfac5a7cfccdbaea4b298002a6f1054360d9c8e32b5ac44
  --> Manifest cryptographic verification: PASSED

[4/5] Checking All 1,800 Vault Image Files & Per-Image Hashes...
  Total Rows:        1800
  Class Balance:     {0: 600, 1: 600, 2: 600} (Target: 600 Real, 600 AI, 600 Manip)
  Missing Files:     0
  Hash Mismatches:   0
  --> Test vault file integrity & byte hashes: PASSED

[5/5] Checking Isolation from Dev and Historical Splits...
  Overlap with train_10800           : 0 IDs, 0 Source Rows (Disjoint)
  Overlap with val_900               : 0 IDs, 0 Source Rows (Disjoint)
  Overlap with val_legacy_450        : 0 IDs, 0 Source Rows (Disjoint)
  Overlap with final_test_vault_1500 : 0 IDs, 0 Source Rows (Disjoint)
  --> Isolation and zero-contamination check: PASSED

================================================================================
ALL PREFLIGHT CHECKS PASSED (100% READY FOR EVALUATION)
================================================================================

[PREFLIGHT MODE] Execution stopped as requested. Test inference was NOT executed.
```

### 6.3 Planned Output Artifacts (Upon Authorization)
When executed in evaluation mode, outputs will be generated strictly under `evaluation/phase3_exp_e1_independent_vault/`:
1. `test_predictions.csv`: Row-level predictions for all 1,800 images with softmax probabilities (`prob_real`, `prob_ai_generated`, `prob_manipulated`), top prediction, and ground truth.
2. `confusion_matrix.csv`: Complete $3 \times 3$ confusion matrix.
3. `evaluation_summary.json`: Machine-readable metadata, class metrics, forensic ratios, and 95% confidence intervals.
4. `evaluation_report.md`: Formal markdown report detailing overall accuracy, macro-F1, false-positive fake rate, false-negative fake rate, and Real-to-Manipulated mutual confusion.

---

## 7. Execution Readiness & PowerShell Command

### 7.1 Single-Line Execution Command
When approved by the user, the evaluation can be executed with the following single-line PowerShell command:

```powershell
& "C:\Users\gowda\AppData\Local\FalsifyX\venvs\phase2\Scripts\python.exe" "scratch/evaluate_phase3_exp_e1_independent_vault.py" --batch_size 16
```

*(Note: Adding `--device cuda` will utilize NVIDIA GPU acceleration if available; omitting `--device` automatically detects CUDA if present, else falls back cleanly to multi-threaded CPU execution).*

### 7.2 Safety Check & STOP Condition
> [!CAUTION]
> **Strict Operational Halt:**
> In compliance with project guidelines, **test inference on the 1,800-image vault has NOT been run**.
> The evaluation directory `evaluation/phase3_exp_e1_independent_vault/` does not currently exist.
> We are stopped and awaiting explicit user authorization before launching evaluation.
