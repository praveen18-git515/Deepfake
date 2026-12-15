# FalsifyX — Phase 5, Step 53: Final Independent Image Evaluation Preparation Report

**Document ID:** `reports/FalsifyX_Phase5_Step53_Final_Independent_Evaluation_Preparation_Report.md`  
**Execution Date:** 2026-11-20  
**Phase:** Phase 5 — Model Evaluation, Calibration & Final Independent Verification  
**Step:** Step 53 — Final Independent Image Evaluation Preparation  
**Operating Mode:** CONTROLLED PREPARATION ONLY (Zero Test Inference Executed)  
**System Status:** **STANDBY / READY FOR AUTHORIZED EXECUTION**  

---

## 1. Executive Summary & Freeze Verification

This audit and preparation report establishes the formal experimental protocol, code implementation, and dataset partitioning for the final, one-time independent evaluation of the **FalsifyX Vision Transformer (ViT-B/16)** image detection pipeline.

In Phase 5, Step 52, post-training calibration demonstrated that optimizing temperature scaling ($T = 1.0988$) and risk-balanced decision thresholds ($\boldsymbol{\tau} = [0.62, 1.00, 0.95]$) reduced Real False Positive Rate on development data from 14.50% to 11.50% (and 9.67% on dev-validation) without retraining model parameters. To evaluate the true out-of-distribution generalization and assess the operational impact of this calibration, this protocol sets up a blind, head-to-head comparison between two decision rules on identical test images:

1. **Policy A (Baseline Argmax):** $\hat{y}_{\text{A}} = \arg\max_{i} (z_i)$  
   Standard raw logit argmax identical to Phase 3 Experiment E1 evaluation.
2. **Policy B (Frozen Calibrated Decision Rule):** $\hat{y}_{\text{B}} = \arg\max_{i} (z_i + \Delta_i)$  
   Full-precision additive logit offset derived from temperature-scaled risk thresholds, computed in a single inference pass over the identical forward-pass logits.

### Frozen Checkpoint Integrity
The image classification backbone is strictly frozen to the verified Experiment E1 checkpoint:
- **Model Checkpoint:** `kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth`
- **Expected SHA-256:** `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`
- **Verified SHA-256:** `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6` (Match confirmed, strict 156/156 state dict keys loaded)
- **Architecture:** TorchVision ViT-B/16 backbone (`patch_size=16`, `dropout=0.10`) + `ImageMLPClassifier` head (`Linear(768, 256) -> LayerNorm(256) -> GELU() -> Dropout(0.40) -> Linear(256, 3)`).
- **Preprocessing Pipeline:** Deterministic evaluation transform:
  $$\text{PIL Image} \xrightarrow{\text{RGB}} \text{Resize}(256, \text{bilinear}) \xrightarrow{} \text{CenterCrop}(224) \xrightarrow{} \text{ToTensor}() \xrightarrow{} \text{Normalize}(\mu, \sigma)$$
  where $\mu = [0.485, 0.456, 0.406]$ and $\sigma = [0.229, 0.224, 0.225]$.

---

## 2. Dataset Isolation & Cross-Manifest Overlap Audit

The evaluation uses the reserved Omni-Fake-SET shard:
- **Shard Path:** `datasets/raw/omnifake_set/image/test-00000.parquet`
- **File Size:** 352,564,999 bytes (~336.23 MB)
- **File SHA-256:** `732ea0505053cfaef9ca7c321eddd48dbdc9a28534b86870319b48b62115f1b6`
- **Total Parquet Rows:** Exactly 3,604 images.

### Raw Label Distribution in `test-00000.parquet`
| Parquet `label` String | Target Class ID | Target Semantic Name | Row Count |
|:---|:---:|:---|:---:|
| `REAL` | 0 | Real | 837 |
| `FULL_SYNTHETIC` | 1 | AI-generated | 861 |
| `TAMPERED` | 2 | Manipulated | 1,906 |
| **Total** | — | — | **3,604** |

### Comprehensive Manifest Exclusion Audit
To prevent data leakage, every historical training, validation, calibration, and test manifest across the entire repository was audited for ID overlaps against `test-00000.parquet`:

| Manifest Checked | Purpose / Phase | Total Manifest IDs | Overlap with `test-00000.parquet` | Status |
|:---|:---|:---:|:---:|:---|
| `datasets/processed/omnifake_set/image/train_manifest.csv` | Phase 3 E1 Training Set | 10,800 | **0** | Clean (Zero Leakage) |
| `datasets/processed/omnifake_set/image/val_manifest.csv` | Phase 3 E1 Dev-Val Set | 900 | **0** | Clean (Zero Leakage) |
| `datasets/processed/omnifake_set/image/val_manifest_450.csv` | Legacy Phase 1 Val Set | 450 | **0** | Clean (Zero Leakage) |
| `datasets/processed/omnifake_set/image/dev_cal_600.csv` | Phase 5 Step 52 Calibration Set | 600 | **0** | Clean (Zero Leakage) |
| Phase 2 Test Vault Manifest | Phase 2 Benchmark Vault | 1,500 | **0** | Clean (Zero Leakage) |
| Phase 3 Test Vault Manifest | Phase 3 E1 Independent Vault | 1,800 | **0** | Clean (Zero Leakage) |
| `datasets/processed/omnifake_set/image/test_manifest.csv` | Legacy Phase 1 Test Set | 450 | **450** | **EXCLUDED** |

### Explanation of Excluded Records
The audit revealed that Phase 1's legacy test set (`test_manifest.csv`) had extracted exactly 450 records from `test-00000.parquet` (150 Real, 150 AI-generated, 150 Manipulated). Because those 450 images had been evaluated during early preliminary baseline tests, **all 450 IDs are strictly excluded** from this final evaluation to ensure zero prior exposure across any phase of research.

### Net Untouched Candidate Pool
Subtracting the 450 excluded IDs from the 3,604 rows leaves an untouched candidate pool of **3,154 images**:
- **Untouched Real (Class 0):** $837 - 150 = \mathbf{687}$
- **Untouched AI-generated (Class 1):** $861 - 150 = \mathbf{711}$
- **Untouched Manipulated (Class 2):** $1,906 - 150 = \mathbf{1,756}$

Because the smallest untouched class pool contains 687 images, the requirement for a balanced final independent evaluation set of **600 images per class (1,800 total images)** is fully satisfied with ample margin.

---

## 3. Deterministic Sampling Protocol

To guarantee full scientific reproducibility and eliminate sampling bias:
1. All eligible untouched records for each class are sorted lexicographically by their unique `id` string.
2. A pseudo-random number generator is seeded with deterministic master seed `20261120`:
   ```python
   rng = random.Random(20261120)
   selected_ids = rng.sample(sorted_eligible_ids, 600)
   ```
3. The selected subsets (600 Real, 600 AI-generated, 600 Manipulated) are merged and sorted by index to preserve deterministic batch streaming.
4. Images are decoded directly in-memory from the parquet record's byte stream (`io.BytesIO(img_bytes)`), converted to RGB, and passed to the evaluation loader with batch size 32. **No images are written to disk during the evaluation.**

---

## 4. Frozen Decision Policies & Mathematical Equivalence

During inference, a single forward pass through the frozen ViT-B/16 network produces raw unnormalized logit vector $\mathbf{z} = [z_0, z_1, z_2] \in \mathbb{R}^3$. Both policies evaluate on this identical tensor:

```
                      +-----------------------------+
                      |   Frozen ViT-B/16 + Head    |
                      | Checkpoint: best_exp_e1.pth |
                      +--------------+--------------+
                                     |
                             Raw Logits: z
                                     |
               +---------------------+---------------------+
               |                                           |
               v                                           v
    +----------------------+                    +----------------------+
    |       POLICY A       |                    |       POLICY B       |
    |   Standard Argmax    |                    |  Calibrated Offsets  |
    |      argmax(z)       |                    |  argmax(z + Delta)   |
    +----------------------+                    +----------------------+
```

### Policy A (Baseline E1 Standard Argmax)
$$\hat{y}_{\text{A}} = \arg\max_{i \in \{0, 1, 2\}} (z_i)$$
This reproduces the default inference policy used in all previous phases.

### Policy B (Frozen Calibrated Decision Rule)
$$\hat{y}_{\text{B}} = \arg\max_{i \in \{0, 1, 2\}} \left( \frac{p_i}{\tau_i} \right)$$
where $p_i = \text{softmax}(\mathbf{z} / T)_i$ is the temperature-scaled probability vector ($T = 1.0988$) and $\boldsymbol{\tau} = [\tau_0, \tau_1, \tau_2] = [0.62, 1.00, 0.95]$ is the frozen cost-sensitive threshold vector.

#### Logit-Space Equivalence Proof
Because $\ln(\cdot)$ is strictly monotonically increasing:
$$\arg\max_i \left( \frac{p_i}{\tau_i} \right) = \arg\max_i \left( \ln p_i - \ln \tau_i \right)$$
Substituting the definition of temperature-scaled softmax:
$$\ln p_i = \frac{z_i}{T} - \ln \left( \sum_{j} e^{z_j / T} \right)$$
The partition term $\ln \left( \sum_{j} e^{z_j / T} \right)$ is independent of class index $i$, so:
$$\arg\max_i \left( \frac{z_i}{T} - \ln \tau_i \right)$$
Multiplying by scalar constant $T > 0$ preserves the ordering:
$$\arg\max_i \left( z_i - T \ln \tau_i \right) = \arg\max_i \left( z_i + \Delta_i \right)$$
where the additive logit offset is:
$$\Delta_i = - T \ln \tau_i$$

#### Exact Frozen Offset Constants:
$$\Delta_0 = - 1.0988 \times \ln(0.62) = +0.5252657388741364 \dots \approx \mathbf{+0.52526574}$$
$$\Delta_1 = - 1.0988 \times \ln(1.00) = \mathbf{0.0}$$
$$\Delta_2 = - 1.0988 \times \ln(0.95) = - 1.0988 \times (-0.05129329) \approx \mathbf{+0.05636107}$$

Policy B is computed via vector addition $\mathbf{z} + \boldsymbol{\Delta}$ on the raw GPU tensor before calling `argmax`, guaranteeing zero floating-point exponentiation drift or precision loss.

---

## 5. Evaluation Script Architecture & Preflight Audit

The complete evaluation logic is codified in:
`scratch/evaluate_final_independent_shard_e1.py`

### Script Capabilities
1. `--verify_preflight`: Validates file paths, computes SHA-256 hashes, instantiates the architecture, strictly loads the checkpoint, verifies forward pass output shapes, and verifies parquet schema and label counts without evaluating the test dataset.
2. `--execute_eval`: Executes the one-time final independent evaluation across the 1,800 selected images, computes all pre-registered metrics, and exports structured reports.
3. Zero-Dependency In-Memory Stream: Reads parquet metadata via `pyarrow.parquet`, decodes raw images in memory, runs inference in batches of 32 on CUDA (or CPU fallback), and generates comprehensive evaluation artifacts.

### Preflight Verification Execution Log
The preflight check was executed in the workspace environment:
```powershell
& "C:\Users\gowda\AppData\Local\FalsifyX\venvs\phase2\Scripts\python.exe" `
    scratch/evaluate_final_independent_shard_e1.py --verify_preflight
```

**Verification Results:**
- Checkpoint Path: `kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth`
  - Expected SHA-256: `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`
  - Observed SHA-256: `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`  
  - **Result: PASSED**
- Checkpoint State Dict Loading:
  - Total keys: 156 / 156
  - Missing keys: 0 | Unexpected keys: 0
  - Forward pass verification: Dummy batch `(2, 3, 224, 224)` produced logit output `(2, 3)`
  - **Result: PASSED**
- Additive Offset Verification:
  - Offset Real: `+0.52526574`
  - Offset AI: `+0.00000000`
  - Offset Manipulated: `+0.05636107`
  - **Result: PASSED**
- Reserved Parquet Shard Integrity:
  - File: `datasets/raw/omnifake_set/image/test-00000.parquet`
  - Expected SHA-256: `732ea0505053cfaef9ca7c321eddd48dbdc9a28534b86870319b48b62115f1b6`
  - Observed SHA-256: `732ea0505053cfaef9ca7c321eddd48dbdc9a28534b86870319b48b62115f1b6`
  - Total rows: 3,604 (`TAMPERED`: 1,906, `FULL_SYNTHETIC`: 861, `REAL`: 837)
  - Excluded IDs: 450 (Phase 1 overlap)
  - Eligible untouched rows: 3,154 (`REAL`: 687, `FULL_SYNTHETIC`: 711, `TAMPERED`: 1,756)
  - Required per class: 600 (Feasibility: 100% Guaranteed)
  - **Result: PASSED**

**Overall Preflight Status: 100% PASSED.**

---

## 6. Pre-Registered Evaluation Metrics & Artifact Outputs

When authorized, the evaluation script will compute and output:

### Primary Metrics
1. **Overall Accuracy (Policy A vs Policy B):**
   $$\text{Accuracy} = \frac{1}{N} \sum_{k=1}^{N} \mathbb{I}(y_k = \hat{y}_k)$$
   Reported with **Wilson Score 95% Confidence Intervals**:
   $$\text{CI}_{95\%} = \frac{\hat{p} + \frac{z^2}{2N} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{N} + \frac{z^2}{4N^2}}}{1 + \frac{z^2}{N}} \quad (z = 1.96)$$
2. **Macro-Averaged F1-Score:**
   $$\text{Macro-F1} = \frac{1}{3} \sum_{c=0}^{2} F1_c$$
3. **Real Class False Positive Rate (FPR):**
   $$\text{FPR}_{\text{Real}} = \frac{\text{False Positives}_{\text{Real}}}{\text{True Negatives}_{\text{Real}} + \text{False Positives}_{\text{Real}}} = \frac{\sum_{k: y_k \ne 0} \mathbb{I}(\hat{y}_k = 0)}{N_{\text{AI}} + N_{\text{Manipulated}}}$$
   Evaluates the specific goal of Phase 5: lowering false accusations of genuine images.
4. **Per-Class Metrics:**
   - Real (Class 0): Precision, Recall, F1
   - AI-generated (Class 1): Precision, Recall, F1
   - Manipulated (Class 2): Precision, Recall, F1
5. **Confusion Matrices ($3 \times 3$):**
   Full counts and normalized percentages for both policies.
6. **Real-Manipulated Mutual Confusion:**
   Specific count and percentage of Real misclassified as Manipulated, and Manipulated misclassified as Real.
7. **Policy Transition Matrix ($3 \times 3$):**
   Tracking prediction changes from Policy A to Policy B:
   $$M_{i,j} = \sum_{k=1}^N \mathbb{I}(\hat{y}_{\text{A}}^{(k)} = i \land \hat{y}_{\text{B}}^{(k)} = j)$$
   Quantifying exactly how many images shifted categories under calibration.

### Generated Artifacts on Execution
Output directory: `evaluation/final_independent_shard_e1/`
- `final_shard_evaluation_results.json`: Comprehensive machine-readable metrics, confusion matrices, transition matrices, Wilson 95% CIs, and execution metadata.
- `final_shard_predictions.csv`: Row-by-row prediction manifest containing `[image_id, true_label, policy_a_pred, policy_b_pred, raw_logits, calibrated_scores]`.
- `FalsifyX_Phase5_Step54_Final_Independent_Evaluation_Report.md`: Formal academic final report.

---

## 7. Operational Readiness & Constraints

| Invariant / Constraint | Current Status | Verification Evidence |
|:---|:---:|:---|
| **Zero Test Extraction During Preparation** | **COMPLIANT** | No test images extracted or written to disk. |
| **Zero Test Inference During Preparation** | **COMPLIANT** | Only dummy tensor `(2, 3, 224, 224)` used in preflight. Zero parquet images passed through model. |
| **Model Weight Freezing** | **COMPLIANT** | Model loaded in `eval()` mode with `torch.no_grad()`. SHA-256 strictly verified. |
| **Threshold Parameter Freezing** | **COMPLIANT** | $T = 1.0988, \boldsymbol{\tau} = [0.62, 1.00, 0.95]$ hardcoded from Step 52. Zero re-tuning allowed. |
| **Dataset Isolation** | **COMPLIANT** | 450 prior Phase 1 test images excluded. 3,154 virgin candidate images identified. |
| **Execution Script Ready** | **COMPLIANT** | `scratch/evaluate_final_independent_shard_e1.py` preflight passed with exit code 0. |

### Conclusion & Next Step
All preflight criteria, data splits, and model checkpoints are locked and validated. The evaluation pipeline is in a formal **READY** state.

In accordance with strict operating boundaries, **no further actions or evaluations will be executed without the user's explicit authorization**.
