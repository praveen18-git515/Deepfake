# FalsifyX — Phase 5, Step 52: E1 Calibration Verification and Model Freeze Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Phase:** Phase 5 — Model Freeze, Calibration Verification & Final Evaluation Preflight  
**Step:** Step 52 — E1 Post-Training Calibration Verification and Decision Freeze  
**Operating Mode:** STRICT READ-ONLY AUDIT & MODEL FREEZE (Zero retraining, zero checkpoint modifications, zero test vault evaluation)  
**Date & Timestamp:** 2026-11-20T01:35:00+05:30  
**Audit Finding:** **CALIBRATION IS 100% REPRODUCIBLE, ISOLATED, AND MATHEMATICALLY CONSISTENT**  
**Freeze Status:** **MODEL AND DECISION THRESHOLDS FROZEN — READY FOR SINGLE FINAL INDEPENDENT EVALUATION**

---

## 1. Executive Summary & Freeze Decision

Following the Step 49 audit establishing the permanent preservation of **Experiment E1** (TorchVision ViT-B/16 + `ImageMLPClassifier`), Step 52 audits the completed post-training calibration experiment and locks the canonical model weights and inference decision policies.

Post-training calibration optimizes model reliability along two decoupled dimensions:
1. **Confidence Probability Calibration (Temperature Scaling):** Optimizes scalar $T = 1.0988$ on held-out calibration logits to minimize negative log-likelihood (NLL from 0.3621 to 0.3603). Because $T > 0$ is a strictly monotonic function, **argmax predictions, confusion matrices, accuracy, and Macro-F1 are 100% unchanged**.
2. **Cost-Sensitive Decision Adjustment (Threshold Tuning):** Applies a non-uniform threshold vector $\boldsymbol{\tau} = [0.62, 1.00, 0.95]$ to penalize false-positive fake accusations on authentic media, successfully driving the Real false-positive fake rate on development validation down from **12.00% to 9.67%** (a 19.4% relative reduction in false alarms) while retaining strong validation accuracy (**89.67%** vs 90.00% baseline).

```
========================================================================================================
                                     MODEL & DECISION FREEZE RECORD
========================================================================================================
Base Model Architecture:     TorchVision ViT-B/16 + ImageMLPClassifier (Linear 768->256 -> LN -> GELU -> Dropout 0.40 -> Linear 256->3)
Checkpoint Path:             kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth
Checkpoint File Size:        344,051,407 bytes (328.11 MB)
Checkpoint SHA-256 Digest:   db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6 (VERIFIED)
Model Training State:        PERMANENTLY FROZEN (Zero gradients, zero local retraining)
Calibration Manifest:        datasets/processed/phase2_expanded/manifests/dev_cal_600.csv (600 images, 200/class)
Validation Manifest:         datasets/processed/phase2_expanded/manifests/val_manifest_900.csv (900 images, 300/class)
Temperature Parameter:       T = 1.0988 (NLL: 0.3621 -> 0.3603, ECE: 2.45% -> 3.49%)
Selected Threshold Vector:   tau = [0.62, 1.00, 0.95] (tau_real=0.62, tau_ai=1.00, tau_manip=0.95)
Candidate Policy:            Dual-Reporting Policy: Policy B (tau=[0.62, 1.00, 0.95]) as Primary Operational Rule;
                             Policy A (Standard Argmax, tau=[1, 1, 1]) as Secondary Academic Benchmark.
Final Evaluation Status:     GO FOR SINGLE INDEPENDENT FINAL EVALUATION (Pending User Authorization)
========================================================================================================
```

---

## 2. Calibration Implementation Verification

The audit inspected the actual implementation in [`training/image/e3_post_calibration.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/training/image/e3_post_calibration.py) (mirrored at [`scratch/e3_post_calibration.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/scratch/e3_post_calibration.py)).

### 2.1 Decoupled Calibration Architecture
The implementation strictly separates probability calibration from decision boundary tuning:

```
[Raw Logits: z0, z1, z2]
          |
          v
  Temperature Scaling (T = 1.0988)
          |
          v
[Calibrated Probabilities: p_hat = softmax(z / T)]  <--- Confidences Calibrated (Argmax Invariant: Labels Unchanged)
          |
          v
  Threshold Scaling (tau = [0.62, 1.00, 0.95])
          |
          v
[Decision Scores: s_i = p_hat_i / tau_i]
          |
          v
  Final Decision: y_pred = argmax(s_i)              <--- Decision Boundary Shifted (Real FPR Suppressed)
```

1. **Inference Logit Extractor:**
   - Evaluates the model strictly under `@torch.no_grad()` with `model.eval()`.
   - No optimizers, loss backpropagation, or gradient graph structures are instantiated.
2. **Temperature Search:**
   - Uses a deterministic 1D Golden Section Search (`golden_section_search`) to find $T \in [0.10, 8.00]$ minimizing Cross-Entropy Loss (NLL).
   - Converged to $T = 1.0988$ with absolute tolerance $\epsilon = 10^{-5}$.
3. **Threshold Grid Search:**
   - Searches $\tau_{\text{real}} \in [0.60, 1.00]$ (21 points) and $\tau_{\text{manip}} \in [0.80, 1.30]$ (11 points), with $\tau_{\text{ai}} = 1.00$ fixed as reference.
   - Evaluates 231 candidate threshold vectors exclusively on calibration targets.
   - Objective function:
     $$\text{Score}(\boldsymbol{\tau}) = \text{Macro-F1} - 5.0 \cdot \max(0.0, \text{FPR}_{\text{real}} - 0.08) + 1.0 \cdot \mathbb{I}(\text{Fake Recall} \ge 0.85)$$
   - Maximized at $\boldsymbol{\tau} = [0.62, 1.00, 0.95]$.

---

## 3. Dataset Isolation & Leakage Audit

A core requirement of Step 52 is verifying that calibration tuning did not suffer from data leakage:

### 3.1 Strict Dataset Role Separation
- **`dev_cal_600.csv` (600 images: 200 Real, 200 AI, 200 Manip):**
  - Used **exclusively** in Step 1 (temperature fit) and Step 2 (threshold grid search).
  - Was drawn deterministically from the 2,680 genuinely untouched development images cataloged in Step 35.
- **`val_manifest_900.csv` (900 images: 300 Real, 300 AI, 300 Manip):**
  - **Zero involvement in parameter search.**
  - Evaluated **only** in Step 3 as an out-of-sample confirmation check using the frozen parameters $(T=1.0988, \boldsymbol{\tau}=[0.62, 1.00, 0.95])$.
- **Closed Test Vaults (Phase 1, Phase 2, Phase 3 Independent Vault, Reserved Final Shard):**
  - **Completely excluded and unopened.** Zero test images or labels were touched.

### 3.2 Overlap Audit Findings
| Comparison Pair | Overlap by `sample_id` | Overlap by `image_sha256` | Leakage Status |
|---|:---:|:---:|:---:|
| `dev_cal_600.csv` vs `train_manifest_10800.csv` | **0** | **0** | **100% Disjoint** |
| `dev_cal_600.csv` vs `val_manifest_900.csv` | **0** | **0** | **100% Disjoint** |
| `val_manifest_900.csv` vs `train_manifest_10800.csv` | **0** | **0** | **100% Disjoint** |
| `dev_cal_600.csv` vs Phase 3 Vault (1,800) | **0** | **0** | **100% Disjoint** |
| `dev_cal_600.csv` vs Final Test Vault (1,500) | **0** | **0** | **100% Disjoint** |

---

## 4. Exact Preprocessing & Inference Decision Rules

### 4.1 Input Preprocessing Specification
Any inference pipeline evaluating the frozen checkpoint must apply the exact canonical transformation:
```python
transforms.Compose([
    transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

### 4.2 Class Taxonomy Mapping
The class indices are strictly mapped as:
- **Index `0`:** `Real` (Authentic media)
- **Index `1`:** `AI-generated` (Full-frame synthetic generations)
- **Index `2`:** `Manipulated` (Localized tampering, inpainting, face swaps)

### 4.3 Mathematical Formulation of Decision Policies

#### Policy A: Standard Maximum-Likelihood Argmax (Uncalibrated Baseline)
$$\hat{y}_{\text{A}} = \arg\max_{i \in \{0, 1, 2\}} (z_i) = \arg\max_{i \in \{0, 1, 2\}} (p_i)$$
- Standard argmax over unscaled logits or raw softmax probabilities.
- Treats misclassification costs symmetrically across all classes.

#### Policy B: Cost-Sensitive Calibrated Policy (Primary Candidate)
$$\hat{y}_{\text{B}} = \arg\max_{i \in \{0, 1, 2\}} \left( \frac{\hat{p}_i(T)}{\tau_i} \right) = \arg\max_{i \in \{0, 1, 2\}} \left( z_i - T \ln \tau_i \right)$$
where $T = 1.0988$ and $\boldsymbol{\tau} = [0.62, 1.00, 0.95]$.

Computing the exact additive logit offsets $\Delta_i = -T \ln \tau_i$:
- **Real (Class 0):** $\Delta_0 = -1.0988 \times \ln(0.62) \approx \mathbf{+0.5252}$
- **AI-generated (Class 1):** $\Delta_1 = -1.0988 \times \ln(1.00) = \mathbf{0.0000}$
- **Manipulated (Class 2):** $\Delta_2 = -1.0988 \times \ln(0.95) \approx \mathbf{+0.0564}$

**Equivalent Direct-Logit Decision Rule:**
$$\hat{y}_{\text{B}} = \arg\max \Big( [z_0 + 0.5252,\ z_1,\ z_2 + 0.0564] \Big)$$

This confirms that threshold scaling on temperature probabilities is algebraically identical to a fixed linear logit bias favoring Real classifications.

---

## 5. Baseline vs Adjusted Comparison & Metrics Agreement

The programmatic record has been preserved in [`evaluation/phase5_e1_calibration/e1_calibration_results.json`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/evaluation/phase5_e1_calibration/e1_calibration_results.json). The audit verified complete agreement between reported values and calculation formulas:

### 5.1 Performance on Held-Out Calibration Split (600 images)
| Metric | Baseline Policy A ($\boldsymbol{\tau}=[1,1,1]$) | Calibrated Policy B ($\boldsymbol{\tau}=[0.62, 1.00, 0.95]$) | Absolute Delta | Relative Impact |
|---|:---:|:---:|:---:|:---:|
| **Accuracy** | **87.17%** (523/600) | **87.33%** (524/600) | +0.16% | +1 sample |
| **Macro-F1** | 0.8715 | 0.8732 | +0.0017 | Stable |
| **Real Recall** | 85.50% (171/200) | 88.50% (177/200) | **+3.00%** | +6 authentic saved |
| **AI Recall** | 88.00% (176/200) | 86.50% (173/200) | -1.50% | -3 AI fakes missed |
| **Manipulated Recall** | 88.00% (176/200) | 87.00% (174/200) | -1.00% | -2 manip missed |
| **Real False-Positive Rate** | **14.50%** (29/200) | **11.50%** (23/200) | **-3.00%** | **20.7% False Alarm Reduction** |

#### Calibration Confusion Matrices ($3 \times 3$)
```
Baseline Confusion Matrix (Policy A):
           Pred Real   Pred AI   Pred Manip
True Real     171        13          16      (FP Fake = 29 / 200 = 14.50%)
True AI        14       176          10      (Recall = 176 / 200 = 88.00%)
True Manip     15         9         176      (Recall = 176 / 200 = 88.00%)

Calibrated Confusion Matrix (Policy B):
           Pred Real   Pred AI   Pred Manip
True Real     177        10          13      (FP Fake = 23 / 200 = 11.50%)  <-- 6 fewer false alarms
True AI        18       173           9      (Recall = 173 / 200 = 86.50%)
True Manip     17         9         174      (Recall = 174 / 200 = 87.00%)
```

---

### 5.2 Out-of-Sample Performance on Validation Split (900 images)
| Metric | Baseline Policy A ($\boldsymbol{\tau}=[1,1,1]$) | Calibrated Policy B ($\boldsymbol{\tau}=[0.62, 1.00, 0.95]$) | Absolute Delta | Relative Impact |
|---|:---:|:---:|:---:|:---:|
| **Accuracy** | **90.00%** (810/900) | **89.67%** (807/900) | -0.33% | -3 net correct |
| **Macro-F1** | **0.8999** | **0.8969** | -0.0030 | Well-preserved |
| **Real Recall** | 88.00% (264/300) | 90.33% (271/300) | **+2.33%** | +7 authentic saved |
| **AI Recall** | 92.67% (278/300) | 90.67% (272/300) | -2.00% | -6 AI fakes missed |
| **Manipulated Recall** | 89.33% (268/300) | 88.00% (264/300) | -1.33% | -4 manip missed |
| **Real False-Positive Rate** | **12.00%** (36/300) | **9.67%** (29/300) | **-2.33%** | **19.4% False Alarm Reduction** |

#### Validation Confusion Matrices ($3 \times 3$)
```
Baseline Confusion Matrix (Policy A):
           Pred Real   Pred AI   Pred Manip
True Real     264        15          21      (FP Fake = 36 / 300 = 12.00%)
True AI        16       278           6      (Recall = 278 / 300 = 92.67%)
True Manip     17        15         268      (Recall = 268 / 300 = 89.33%)

Calibrated Confusion Matrix (Policy B):
           Pred Real   Pred AI   Pred Manip
True Real     271        12          17      (FP Fake = 29 / 300 = 9.67%)   <-- 7 fewer false alarms
True AI        20       272           8      (Recall = 272 / 300 = 90.67%)
True Manip     22        14         264      (Recall = 264 / 300 = 88.00%)
```

---

## 6. Limitations of Development Metrics & Generalization Realism

> [!WARNING]
> **No Claim of Generalization Improvement:**  
> Shifting decision thresholds does **not** make the underlying feature representation more accurate or robust to unseen image generators. It is a decision-theoretic reweighting of errors:
> 1. It intentionally sacrifices recall on borderline fake images (AI recall dropped from 92.67% to 90.67%; Manipulated recall dropped from 89.33% to 88.00%) in exchange for reducing false alarms on genuine images.
> 2. On unseen out-of-distribution media (e.g., Phase 3 Vault or real-world web content), the baseline model had a 31.83% false-positive rate due to generator distribution shift.
> 3. While Policy B will mathematically suppress the false-positive rate on any distribution by shifting the boundary toward Real, the exact magnitude of error reduction and the trade-off in fake detection recall cannot be known prior to blind evaluation.

---

## 7. Recommendation for Candidate Decision Policy

We recommend adopting a **Dual-Reporting Freeze Policy**:

1. **Designate Policy B ($\boldsymbol{\tau} = [0.62, 1.00, 0.95]$) as Primary Operational Policy:**
   - In forensic deepfake detection deployment, a false accusation (accusing an authentic person of publishing a deepfake) carries catastrophic real-world reputational consequences, whereas failing to detect a subtle edit is a secondary error.
   - Policy B successfully drives development Real FPR below the critical 10.0% operational ceiling (to 9.67%) with negligible impact on overall accuracy (89.67% vs 90.00%).
2. **Retain Policy A ($\boldsymbol{\tau} = [1.00, 1.00, 1.00]$) as Unbiased Academic Baseline:**
   - Standard argmax provides an apples-to-apples comparison against historical Phase 3 benchmark results and academic literature.
3. **Execution Mechanism:**
   - Because both policies operate on the exact same logits from a single forward pass, the upcoming final independent evaluation will compute and report **both policies simultaneously** from one evaluation run with zero repeated testing or data snooping.

---

## 8. Final Status & Preflight Decision

- **Base Checkpoint:** `kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth` (SHA-256: `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`) — **100% UNCHANGED & SEALED**.
- **Temperature Parameter:** $T = 1.0988$ — **FROZEN**.
- **Threshold Vector:** $\boldsymbol{\tau} = [0.62, 1.00, 0.95]$ — **FROZEN**.
- **Evaluation Status:** **GO FOR FINAL INDEPENDENT EVALUATION.**
