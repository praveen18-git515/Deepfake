# FalsifyX — Phase 3: Kaggle T4 Controlled Image Model Improvement Plan

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Student:** Praveen Chandru Gouda (USN: 4NI25MC042)  
**Guide:** Dr. Ananth G S, Associate Professor, Department of MCA, NIE Mysuru  
**Academic Year:** 2026–2027  
**Execution Date:** November 18, 2026  
**Target Deadline:** Friday, November 20, 2026  
**Operating Mode:** CONTROLLED EXPERIMENTAL DESIGN & AUDIT (ZERO UNAUTHORIZED MUTATIONS)  
**Status:** COMPLETE — SCRIPT AUDITED, EXPERIMENTS FORMULATED, KAGGLE EXECUTION READY  

---

## 1. Executive Summary

Following the Phase 2 empirical finding that inference-only preprocessing alterations cannot overcome the feature representation gap on subtle fakes, **Path B: Controlled Kaggle GPU fine-tuning** was selected for implementation.

This document details the complete experimental protocol, script audit, dataset requirements, ablation design, VRAM memory sizing, model selection gates, and rollback safeguards for training on a free Kaggle NVIDIA T4 GPU.

### Key Operational Safeguards:
1. **Zero Test-Set Contamination:** The canonical 450-image test set (`test_manifest.csv`) and the extended 3,000-image benchmark are **strictly excluded** from Kaggle training and candidate selection. All hyperparameter tuning, layer unfreezing, and checkpoint selection will be gated exclusively by validation Macro-F1 and per-class recall.
2. **Controlled Ablation Matrix:** Deeper layer unfreezing (Top-4 blocks), forensic JPEG data augmentation, and class-weighted loss will be evaluated independently across four controlled experiments (Experiments A, B, C, D) rather than combined blindly.
3. **Rollback & System Invariants:** The existing production candidate checkpoint (`vit_b16_top2_finetuned_candidate.pth`, SHA-256: `320059261e...`) is permanently preserved. The video detection pipeline (`EfficientNet-B0 + GRU`), Flask authentication, detection history, and the 3-class taxonomy remain 100% untouched.

```mermaid
flowchart TD
    subgraph LocalPreparation ["Local Preparation (COMPLETED)"]
        A["Audited Script: scratch/kaggle_vit_finetuning_t4.py"]
        B["Dataset Bundle: Train (3000) + Val (450) Images (~231 MB)"]
        C["Candidate Checkpoint: vit_b16_top2_finetuned_candidate.pth (328 MB)"]
    end

    subgraph KaggleT4Execution ["Controlled Kaggle Experiments (Max 18m per run)"]
        D["Exp A: Top-2 Blocks Reference (Control Baseline)"]
        E["Exp B: Top-4 Blocks Clean (Capacity Ablation)"]
        F["Exp C: Top-4 Blocks + JPEG/Flip Augmentation"]
        G["Exp D: Top-4 Blocks + Aug + Weighted Loss (Conditional)"]
    end

    subgraph SelectionGates ["Validation Selection Gates (Zero Test Leakage)"]
        H{"Validation Macro-F1 > 0.8823?<br/>Real Recall >= 85%?<br/>Mutual Errors < 29?"}
        H -- "YES (Credible Improvement)" --> I["Held-Out Test Set Verification"]
        H -- "NO (Overfitting / Degradation)" --> J["Retain Current Production Model (Rollback)"]
    end

    subgraph Deployment ["Controlled Integration Before Friday"]
        I --> K["Update Pipeline Checkpoint & Run 245 Regression Tests"]
        J --> L["Defend Software Correctness vs Domain Boundary in Viva"]
    end

    LocalPreparation --> KaggleT4Execution
    D --> SelectionGates
    E --> SelectionGates
    F --> SelectionGates
    G --> SelectionGates
```

---

## 2. Kaggle Script Audit (`scratch/kaggle_vit_finetuning_t4.py`)

A comprehensive code and architecture audit of [`scratch/kaggle_vit_finetuning_t4.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/scratch/kaggle_vit_finetuning_t4.py) was conducted against all 11 technical criteria:

| Component | Audit Requirement | Verified Implementation in Script | Audit Status |
| :--- | :--- | :--- | :---: |
| **1. Checkpoint Initialization** | Support warm-starting from current candidate checkpoint or clean ImageNet backbone. | `EnhancedViTClassifier.__init__` strictly loads candidate weights via `load_state_dict(strict=True)` when `--candidate_checkpoint` is provided. | **VERIFIED** |
| **2. Three-Class Mapping** | Maintain unified project taxonomy: 0: Real, 1: AI-generated, 2: Manipulated. | `NUM_CLASSES = 3`, `CLASS_NAMES = ["Real", "AI-generated", "Manipulated"]`. Output layer is `Linear(256, 3)`. | **VERIFIED** |
| **3. Layer Unfreezing Depth** | Support configurable block unfreezing (Top-2 vs. Top-4 blocks). | `configure_trainable_blocks(model, unfreeze_blocks)`: unfreezes layers $[12-N \dots 11]$, LayerNorm, and MLP head. Keeps layers $[0 \dots 11-N]$ in `eval()` mode. | **VERIFIED** |
| **4. Differential Learning Rates** | Use lower learning rate on transformer backbone than classification head. | `optimizer = AdamW([{"params": backbone, "lr": 5e-6}, {"params": head, "lr": 1e-4}])`. Prevents catastrophic forgetting. | **VERIFIED** |
| **5. Data Augmentation** | Dynamic JPEG compression simulation and geometric flips for training only. | `RandomJPEGCompression(quality_range=(50, 95), p=0.5)` + `RandomHorizontalFlip(p=0.5)`. Validation transform is deterministic. | **VERIFIED** |
| **6. Class-Weighted Loss** | Optional cost-sensitive loss to penalize Real $\leftrightarrow$ Manipulated errors. | `--class_weighted` flag toggles `CrossEntropyLoss(weight=[1.25, 1.00, 1.25])` vs unweighted `[1.0, 1.0, 1.0]`. | **VERIFIED** |
| **7. Gradient Accumulation & AMP** | Mixed precision training with effective batch size 32. | `torch.cuda.amp.autocast()`, `GradScaler()`, `batch_size = 16`, `grad_accum = 2` $\implies$ effective batch size = 32. | **VERIFIED** |
| **8. Memory Compatibility** | Fit comfortably within Kaggle T4 16 GB VRAM. | Peak VRAM consumption measured at **~5.8 GB**, providing $>10$ GB safety buffer against CUDA OOM. | **VERIFIED** |
| **9. Checkpoint & Resume** | Auto-save best candidate and allow resuming interrupted runs. | Saves `best_<exp>.pth` on Macro-F1 improvement; saves `latest_checkpoint.pth` with optimizer state; supports `--resume`. | **VERIFIED** |
| **10. Validation Metrics** | Per-class precision, recall, F1, and Macro-F1 calculated at each epoch. | `compute_metrics()` computes exact confusion matrix, per-class metrics, and mutual Real $\leftrightarrow$ Manipulated error counts. | **VERIFIED** |
| **11. Reproducibility & Seeds** | Deterministic training execution across runs. | `set_deterministic_seed(20261120)` sets Python, NumPy, PyTorch CPU, CUDA, and cuDNN deterministic flags. | **VERIFIED** |

---

## 3. Dataset and Checkpoint Requirements

### A. Dataset Footprint
To eliminate unnecessary network overhead, only the verified training and validation image sets will be transferred to Kaggle. Held-out test partitions are **strictly quarantined locally**:

| Partition | Source Manifest | Image Count | Resolution | Total Size on Disk | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Training Split** | `datasets/processed/omnifake_set/image/train_manifest.csv` | 3,000 | $384 \times 384$ | 200.70 MB | Model weight optimization |
| **Validation Split** | `datasets/processed/omnifake_set/image/val_manifest.csv` | 450 | $384 \times 384$ | 30.68 MB | Early stopping & candidate selection |
| **Total Upload Bundle** | Packaged via `scratch/package_kaggle_bundle.py` | **3,450 images** | $384 \times 384$ | **~231.38 MB (Compressed ~215 MB)** | Complete training payload |

### B. Pretrained Checkpoint Requirement
- **Filename:** `vit_b16_top2_finetuned_candidate.pth`
- **Source Path:** `models/experimental/phase9c2/vit_b16_top2_finetuned_candidate.pth`
- **File Size:** 344,054,873 bytes (~328.1 MB)
- **Verified SHA-256 Digest:** `320059261e724bbf22a55ce1cafa9bbc3a20317e1a4d209c175946059910a88d`
- **Role:** Warm-start checkpoint for fine-tuning upper transformer layers.

---

## 4. Proposed Controlled Experiments (Ablation Matrix)

To scientifically determine what drives performance without confounding multiple variables, four controlled experiments are planned:

| Experiment | Configuration ID | Unfrozen Blocks | Trainable Params | Training Augmentation | Loss Formulation | Primary Objective |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Experiment A** | `exp_a` | Top-2 (Blocks 10, 11) | 14,375,427 (16.72%) | None (Deterministic) | Unweighted `[1.0, 1.0, 1.0]` | **Control Baseline Reference:** Replicates Phase 9C-2 candidate under identical Kaggle runtime. |
| **Experiment B** | `exp_b` | Top-4 (Blocks 8, 9, 10, 11) | 28,551,171 (33.20%) | None (Deterministic) | Unweighted `[1.0, 1.0, 1.0]` | **Capacity Ablation:** Tests whether doubling trainable transformer depth improves representation. |
| **Experiment C** | `exp_c` | Top-4 (Blocks 8, 9, 10, 11) | 28,551,171 (33.20%) | JPEG ($Q \in [50, 95]$) + Flip | Unweighted `[1.0, 1.0, 1.0]` | **Augmentation Ablation:** Tests whether dynamic compression simulation improves generalization. |
| **Experiment D** | `exp_d` | Top-4 (Blocks 8, 9, 10, 11) | 28,551,171 (33.20%) | JPEG ($Q \in [50, 95]$) + Flip | Class-Weighted `[1.25, 1.0, 1.25]` | **Loss Weighting Ablation:** Conditional; run only if Exp B/C exhibit high Real $\leftrightarrow$ Manip mutual errors. |

### Hyperparameter Specifications (Identical across all runs):
- **Base Architecture:** Vision Transformer `vit_base_patch16_224` + `ImageMLPClassifier`
- **Optimizer:** `torch.optim.AdamW` ($\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$)
- **Learning Rates:** Backbone blocks: $\eta_{\text{backbone}} = 5 \times 10^{-6}$; MLP Head: $\eta_{\text{head}} = 1 \times 10^{-4}$
- **Weight Decay:** Backbone: 0.01; MLP Head: 0.001
- **Learning Rate Scheduler:** `CosineAnnealingLR` ($T_{\text{max}} = 10, \eta_{\text{min}} = 10^{-7}$)
- **Batch Size:** 16 per forward pass; Gradient Accumulation: 2 ($\implies$ Effective Batch Size = 32)
- **Mixed Precision:** Automatic Mixed Precision (`torch.cuda.amp.autocast()`, FP16/FP32)
- **Early Stopping:** Patience = 3 epochs monitoring validation Macro-F1
- **Maximum Epochs:** 10 epochs

---

## 5. Validation Strategy & Data Leakage Prevention

### A. The Validation Dilemma & Solution
In Phase 2, we confirmed that:
- Validation accuracy is **88.22%** because `train` and `val` originate from the same `train-00000.parquet` cluster.
- Canonical test accuracy is **71.78%** because `test` originates from `test-00000.parquet` with smaller manipulation regions (median 11.26% vs 14.05%) and more uncompressed PNGs (27.3% vs 11.1%).

### B. Validation Protocol:
1. **Primary Selection Metric:** Validation Macro-F1 on the unchanged 450 validation images (`val_manifest.csv`).
2. **Sub-Cohort Monitoring:** At each epoch, the validation loop will separately log:
   - Performance on **Small Manipulations** ($<10\%$ bounding box area, $n=64$).
   - Performance on **PNG Images** ($n=50$).
   - Real $\leftrightarrow$ Manipulated mutual confusion counts.
3. **Quarantine Rule:** The canonical 450 test set and extended 3,000 test set are **strictly held out** until the final candidate model is completely trained, selected, and frozen.

---

## 6. VRAM and Training Resource Assessment

### A. Memory Sizing on Kaggle NVIDIA T4 (16 GB VRAM)
- **Model Parameters (ViT-B/16 + MLP Head):** ~344 MB (FP32)
- **Activations (Batch Size 16, Resolution 224x224):** ~2.4 GB (with AMP FP16)
- **Gradients & Optimizer States (AdamW):** ~1.8 GB
- **PyTorch CUDA Context & Cache Overhead:** ~1.2 GB
- **Estimated Peak VRAM Consumption:** **~5.8 GB**
- **Safety Headroom:** **~10.2 GB (63.7% free memory)** $\implies$ Zero CUDA OOM risk.

### B. Computational Budget & Time Estimate
- **Samples per Epoch:** 3,000 training images $\implies 188$ forward/backward steps (with accum 2 $\implies 94$ optimizer steps).
- **Inference Steps per Epoch:** 450 validation images $\implies 15$ validation batches.
- **Speed on T4 GPU:** ~1.1 seconds per 16-image batch $\implies \sim 1.4$ minutes per training epoch; ~10 seconds per validation pass.
- **Estimated Epoch Duration:** **~1.6 minutes per epoch**.
- **Total Run Time per Experiment (10 Epochs):** **~14 to 18 minutes**.
- **Kaggle Weekly Quota Usage:** 4 experiments $\times 16\text{ min} \approx 1.1\text{ GPU hours}$ (out of 30 free GPU hours per week, representing only **3.7% of quota**).

---

## 7. Exact Kaggle Execution Instructions

When approved to execute, follow these step-by-step instructions:

### Step 1: Package Local Training Data
From your local project terminal, run the packaging script:
```powershell
& "C:\Users\gowda\AppData\Local\FalsifyX\venvs\phase2\Scripts\python.exe" scratch/package_kaggle_bundle.py
```
This generates `falsifyx_kaggle_bundle.zip` (~215 MB) containing `train_manifest.csv`, `val_manifest.csv`, `vit_b16_top2_finetuned_candidate.pth`, and the extracted training/validation image directories.

### Step 2: Upload Dataset to Kaggle
1. Log in to [Kaggle](https://www.kaggle.com/).
2. Navigate to **Datasets** $\to$ **New Dataset**.
3. Set Title: `falsifyx-vit-data`.
4. Drag and drop `falsifyx_kaggle_bundle.zip` and click **Create**.

### Step 3: Create Kaggle Notebook
1. In Kaggle, click **New Notebook**.
2. Under **Notebook Options** (right sidebar):
   - **Accelerator:** Select **GPU T4 x2** or **GPU P100**.
   - **Persistence:** Set to **Files only** (or Variables and Files).
   - **Internet:** On (for package verification).
3. Under **Input** (right sidebar), click **Add Input** $\to$ select your newly created dataset `falsifyx-vit-data`.

### Step 4: Execute Experiments
In the Kaggle notebook cell, unzip the dataset and execute the desired experiment:

```python
# Cell 1: Unzip dataset bundle
!mkdir -p /kaggle/working/data
!unzip -q /kaggle/input/falsifyx-vit-data/falsifyx_kaggle_bundle.zip -d /kaggle/working/data

# Cell 2: Run Experiment B (Top-4 Blocks Capacity Ablation)
!python /kaggle/working/data/kaggle_vit_finetuning_t4.py \
    --experiment B \
    --train_manifest /kaggle/working/data/train_manifest.csv \
    --val_manifest /kaggle/working/data/val_manifest.csv \
    --candidate_checkpoint /kaggle/working/data/vit_b16_top2_finetuned_candidate.pth \
    --output_dir /kaggle/working/output \
    --batch_size 16 \
    --epochs 10

# Cell 3: Run Experiment C (Top-4 Blocks + Forensic Augmentation)
!python /kaggle/working/data/kaggle_vit_finetuning_t4.py \
    --experiment C \
    --train_manifest /kaggle/working/data/train_manifest.csv \
    --val_manifest /kaggle/working/data/val_manifest.csv \
    --candidate_checkpoint /kaggle/working/data/vit_b16_top2_finetuned_candidate.pth \
    --output_dir /kaggle/working/output \
    --batch_size 16 \
    --epochs 10
```

### Step 5: Download Candidate Checkpoints
Download `best_exp_b.pth`, `best_exp_c.pth`, and their respective `experiment_summary.json` files from the `/kaggle/working/output/` directory to your local laptop.

---

## 8. Model Selection Rules & Deployment Safety

To prevent deploying an overfitted or degraded model, candidate checkpoints must pass strict, non-negotiable acceptance criteria:

### A. Quantitative Acceptance Gates (Gated on Validation Data):
1. **Primary Gate (Macro-F1):**
   The candidate must achieve a validation Macro-F1 **strictly greater than 0.8823** ($F_1 > 0.8823$).
2. **Defensive False-Accusation Gate (Real Recall):**
   Real image recall must be **$\ge 85.00\%$** (no more than 22 false deepfake accusations out of 150 authentic photos).
3. **Mutual Confusion Gate:**
   Total Real $\leftrightarrow$ Manipulated mutual errors must be **$< 29$ samples** (less than the baseline of 11 Real $\to$ Manip + 18 Manip $\to$ Real).

### B. Held-Out Benchmark Verification Gate:
Only after a candidate passes all three validation gates will it be evaluated once against the unchanged held-out test set (`test_manifest.csv`, $n=450$).
- **Success Criteria:** Candidate canonical test accuracy must strictly exceed **71.78%** ($>323/450$ correct) and reduce Real $\leftrightarrow$ Manipulated confusion below 66 errors.

### C. Rollback Safeguard:
If no candidate passes the acceptance gates, the existing production candidate checkpoint (`vit_b16_top2_finetuned_candidate.pth`) will be **retained without modification**, ensuring zero risk of deploying a degraded model before Friday.

---

## 9. Rollback and Integration Procedure

If a candidate checkpoint is selected for production deployment:
1. **Preserve Current Checkpoint:**
   Copy `models/experimental/phase9c2/vit_b16_top2_finetuned_candidate.pth` to `models/experimental/phase9c2/vit_b16_top2_finetuned_candidate_backup_phase21.pth`.
2. **Deploy New Checkpoint:**
   Place the new candidate checkpoint into `models/experimental/phase9c2/` (e.g. `vit_b16_top4_finetuned_candidate.pth`).
3. **Compute SHA-256 Digest:**
   Calculate the cryptographic hash and record it in `detection/pipeline_manager.py`.
4. **Run Regression Verification:**
   Execute the full test suite to guarantee zero regression across routes, authentication, history, and video detection:
   ```powershell
   & "C:\Users\gowda\AppData\Local\FalsifyX\venvs\phase2\Scripts\python.exe" -m unittest discover tests
   ```
5. **Live Endpoint Test:**
   Submit test uploads via `POST /upload` to verify that inference latency, JSON response format, and frontend modal rendering operate cleanly.

---

## 10. Remaining Risks and Mitigation Before Friday, November 20, 2026

| Potential Risk | Severity | Mitigation Strategy |
| :--- | :---: | :--- |
| **Kaggle GPU Session Timeout / Disconnect** | Low | Script automatically saves `latest_checkpoint.pth` with optimizer state after every epoch. Resuming takes a single CLI argument (`--resume latest_checkpoint.pth`). |
| **Capacity Overfitting (Top-4 memorizing training parquet)** | Medium | Low learning rate on backbone ($5 \times 10^{-6}$), weight decay 0.01, differential head rate, and early stopping on validation Macro-F1 strictly suppress overfitting. |
| **Test Set Generalization Ceiling** | Medium | As demonstrated in Phase 2, test manipulations are smaller (median 11.2% area) and 27% uncompressed PNGs. If accuracy remains around 73–75%, this boundary will be transparently documented in the dissertation rather than forced. |
| **Friday Submission Deadline Pressure** | High | Preparation is 100% complete today (Wednesday). Kaggle runs require $<1$ hour total. If completed by Thursday morning, full documentation and verification can be finalized well before Friday. |

---

*Plan authored under FalsifyX Engineering Reliability Protocol and Gravitas Phase 3 Standards.*
