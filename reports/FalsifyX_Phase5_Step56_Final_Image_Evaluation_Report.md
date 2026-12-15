# FalsifyX — Phase 5, Step 56: Final Image Model Evaluation Report

**Document ID:** `reports/FalsifyX_Phase5_Step56_Final_Image_Evaluation_Report.md`  
**Execution Date:** 2026-11-20  
**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Phase:** Phase 5 — Model Evaluation, Post-Training Calibration & Release Verification  
**Step:** Step 56 — Final Image Model Evaluation Report  
**Operating Mode:** DOCUMENTATION AND SCIENTIFIC VERIFICATION ONLY  
**Evaluation Status:** **COMPLETED, LOCKED, AND CRYPTOGRAPHICALLY FROZEN**  

---

## 1. Executive Summary

This academic evaluation report presents the final, verified empirical results of the **FalsifyX Image Detection Pipeline** for the MCA Final Project.

The deployed image classifier is based on **Experiment E1**, a Vision Transformer (**ViT-B/16**) spatial backbone paired with a multi-layer perceptron (**ImageMLPClassifier**) head. Following post-training calibration in Step 52 and dataset preparation in Step 54A, a one-time blind evaluation was conducted on a reserved independent test set of **1,800 images (600 per class)** extracted from Omni-Fake-SET shard `test-00000.parquet`.

The evaluation compared two pre-registered decision rules on the exact same model forward pass:
1. **Policy A (Standard Argmax Baseline):** Standard maximum raw logit selection ($\hat{y} = \arg\max_i z_i$).
2. **Policy B (Frozen Calibrated Policy):** Risk-sensitive decision rule with temperature scaling ($T = 1.0988$) and cost-weighted class thresholds ($\boldsymbol{\tau} = [0.62, 1.00, 0.95]$), implemented as additive logit offsets $[+0.5253, 0.0, +0.0564]$.

### High-Level Summary of Findings
| Metric / Characteristic | Policy A (Baseline Argmax) | Policy B (Calibrated Offsets) | Absolute Delta ($\text{B} - \text{A}$) |
|:---|:---:|:---:|:---:|
| **Overall Accuracy** | **75.94%** (1367/1800) | **75.72%** (1363/1800) | -0.22% |
| **Wilson 95% Confidence Interval** | [73.92%, 77.86%] | [73.69%, 77.65%] | — |
| **Macro-Averaged F1-Score** | **0.7577** | **0.7565** | -0.0012 |
| **Real Class Recall (Class 0)** | 67.17% (403/600) | **73.17%** (439/600) | **+6.00%** |
| **Real Class False Positive Rate** | 32.83% (197/600) | **26.83%** (161/600) | **-6.00%** |
| **AI-Generated Recall (Class 1)** | **86.00%** (516/600) | 84.50% (507/600) | -1.50% |
| **Manipulated Recall (Class 2)** | **74.67%** (448/600) | 69.50% (417/600) | -5.17% |
| **Real–Manipulated Mutual Confusion** | 207 images | 228 images | +21 images |

### Core Scientific Takeaways
1. **Calibration Trade-off Confirmed:** Policy B successfully lowered the Real class False Positive Rate by **6.00 percentage points** (saving 36 genuine images from false accusations). However, this threshold leniency introduced 51 additional false negatives among fake samples (11 AI-generated and 40 Manipulated images misclassified as Real), resulting in a minor reduction in overall accuracy (-0.22%) and a drop in Manipulated recall (-5.17%).
2. **Generalization Gap Identified:** While Experiment E1 achieved **90.00%** accuracy on the development validation set (810/900), it achieved **75.94%** on the independent test set. This 14.06% generalization drop represents an empirical limitation of transfer learning on complex synthetic image distributions and is reported transparently without post-hoc data dredging.
3. **Strict Release Boundary:** In alignment with scientific pre-registration principles, further hyperparameter tuning against this final test set is strictly prohibited. Deployment changes to the production Flask application are withheld pending a formal release decision.

---

## 2. Model Architecture & Evaluated Checkpoint

The evaluated model is the strictly frozen checkpoint from **Experiment E1**:

```
Input Image: (3, 224, 224) RGB
          |
          v
+-------------------------------------------------------+
|  Vision Transformer Backbone (ViT-B/16)               |
|  - Patch Size: 16x16 (196 patches + 1 [CLS] token)    |
|  - Hidden Dimension: 768                              |
|  - Transformer Layers: 12 Encoder Blocks              |
|  - Self-Attention Heads: 12                           |
|  - Backbone Dropout: 0.10                             |
+-------------------------------------------------------+
          | [CLS] Feature Vector (768-d)
          v
+-------------------------------------------------------+
|  ImageMLPClassifier Head                              |
|  - Linear: 768 -> 256                                 |
|  - LayerNorm: 256 (eps=1e-5)                          |
|  - GELU Activation                                    |
|  - Head Dropout: 0.40                                 |
|  - Linear: 256 -> 3 Classes                           |
+-------------------------------------------------------+
          |
          v
Raw Logit Vector: z = [z_0 (Real), z_1 (AI), z_2 (Manipulated)]
```

### Checkpoint Provenance
- **Checkpoint File:** `kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth`
- **Cryptographic Hash:** `SHA-256: db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`
- **State Dictionary Structure:** Strict 156/156 parameter tensors loaded without omission or modification.
- **Preprocessing Pipeline:** Resize to $256 \times 256$ (bilinear interpolation) $\rightarrow$ CenterCrop to $224 \times 224$ $\rightarrow$ ToTensor $\rightarrow$ Normalize with ImageNet parameters ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).

---

## 3. Independent Test Shard & Dataset Independence

### Dataset Isolation Protocol
The evaluation was executed on images extracted from the reserved shard:
- **Source Shard:** `datasets/raw/omnifake_set/image/test-00000.parquet`
- **Shard SHA-256:** `732ea0505053cfaef9ca7c321eddd48dbdc9a28534b86870319b48b62115f1b6`
- **Shard File Size:** 352,564,999 bytes (~336.23 MB)
- **Manifest File:** `datasets/processed/phase5_final_independent_shard/manifests/final_independent_test_manifest_1800.csv`
- **Manifest SHA-256:** `32c2bd10ea196d5e4dc45f933c33d633c7f59cba7bf150e4bf8c216d40c61f9c`

### Cross-Manifest Overlap Screening
To ensure complete independence from all prior training, validation, tuning, and calibration steps, all historical manifest records across the repository (16,500 total IDs) were audited:
1. Exactly 450 records in `test-00000.parquet` had been sampled in Phase 1 (`test_manifest.csv`). **All 450 IDs were strictly excluded.**
2. Zero records overlapped with Phase 3 training (`train_manifest_10800.csv`), validation (`val_manifest_900.csv`), or Step 52 calibration (`dev_cal_600.csv`).
3. Out of 3,154 eligible untouched images, exactly 600 per class were sampled using deterministic seed `20261120` after sorting IDs lexicographically.

### Important Methodological Limitation: Record vs. Source Independence
While **record-level disjointness** is 100% verified (0 overlapping sample IDs), **source independence** cannot be guaranteed mathematically. The images originate from the Omni-Fake-SET corpus, meaning that some test samples may share generative architectures (e.g., Stable Diffusion, Midjourney, StyleGAN), base camera sensor profiles, or common underlying prompt distributions with training images. This is an inherent property of static split benchmarking in deepfake detection.

---

## 4. Empirical Evaluation Results: Head-to-Head Policy Comparison

Both policies were evaluated simultaneously on a single forward pass over all 1,800 test images, ensuring that logit tensors $\mathbf{z}^{(k)}$ were identical.

### 4.1 Global Metric Comparison
| Performance Metric | Policy A (Baseline Argmax) | Policy B (Calibrated Rule) | Delta ($\text{B} - \text{A}$) |
|:---|:---:|:---:|:---:|
| **Correct Predictions** | 1,367 / 1,800 | 1,363 / 1,800 | -4 |
| **Accuracy** | **75.94%** | **75.72%** | **-0.22%** |
| **Wilson 95% CI** | [73.92%, 77.86%] | [73.69%, 77.65%] | — |
| **Macro-Precision** | 75.92% | 75.64% | -0.28% |
| **Macro-Recall** | 75.94% | 75.72% | -0.22% |
| **Macro-F1 Score** | **0.7577** | **0.7565** | **-0.0012** |
| **Real Class Recall** | 67.17% | **73.17%** | **+6.00%** |
| **Real Class False Positive Rate** | 32.83% | **26.83%** | **-6.00%** |
| **Real-Manipulated Mutual Confusion** | 207 | 228 | +21 |

---

### 4.2 Per-Class Detailed Performance Breakdown

#### Policy A: Standard Argmax Baseline ($\hat{y} = \arg\max_i z_i$)
| Class Index & Name | Support (N) | True Positives | False Positives | False Negatives | Precision | Recall | F1-Score |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Class 0: Real** | 600 | 403 | 123 | 197 | 76.62% | 67.17% | **0.7158** |
| **Class 1: AI-generated** | 600 | 516 | 142 | 84 | 78.42% | 86.00% | **0.8203** |
| **Class 2: Manipulated** | 600 | 448 | 168 | 152 | 72.73% | 74.67% | **0.7368** |
| **Macro Average** | **1,800** | — | — | — | **75.92%** | **75.94%** | **0.7577** |

#### Policy B: Calibrated Decision Policy ($\hat{y} = \arg\max_i (z_i + \Delta_i)$)
| Class Index & Name | Support (N) | True Positives | False Positives | False Negatives | Precision | Recall | F1-Score |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Class 0: Real** | 600 | 439 | 174 | 161 | 71.62% | 73.17% | **0.7238** |
| **Class 1: AI-generated** | 600 | 507 | 116 | 93 | 81.38% | 84.50% | **0.8291** |
| **Class 2: Manipulated** | 600 | 417 | 147 | 183 | 73.94% | 69.50% | **0.7165** |
| **Macro Average** | **1,800** | — | — | — | **75.64%** | **75.72%** | **0.7565** |

---

### 4.3 Full Confusion Matrices ($3 \times 3$)

In the matrices below, rows represent **Ground Truth (Actual)** and columns represent **Model Predictions**. Each class has exactly 600 ground-truth samples.

#### Policy A Confusion Matrix
```
                       Predicted Real    Predicted AI    Predicted Manipulated    Total
Actual Real (0)             403               72                  125              600
Actual AI-gen (1)            41              516                   43              600
Actual Manipulated (2)       82               70                  448              600
Total Predicted             526              658                  616             1800
```
- **Normalized Row Percentages (Recall):** Real: 67.17%, AI: 86.00%, Manipulated: 74.67%.
- **Normalized Column Percentages (Precision):** Real: 76.62%, AI: 78.42%, Manipulated: 72.73%.

#### Policy B Confusion Matrix
```
                       Predicted Real    Predicted AI    Predicted Manipulated    Total
Actual Real (0)             439               55                  106              600
Actual AI-gen (1)            52              507                   41              600
Actual Manipulated (2)      122               61                  417              600
Total Predicted             613              623                  564             1800
```
- **Normalized Row Percentages (Recall):** Real: 73.17%, AI: 84.50%, Manipulated: 69.50%.
- **Normalized Column Percentages (Precision):** Real: 71.62%, AI: 81.38%, Manipulated: 73.94%.

---

### 4.4 Policy Prediction Transition Dynamics

To analyze the exact behavioral shift caused by the calibrated logit offsets, the $3 \times 3$ transition matrix maps how individual predictions migrated from Policy A to Policy B:

```
Policy A Prediction \ Policy B Prediction     -> Real     -> AI-gen     -> Manipulated     Total Policy A
Predicted Real (0)                               526           0               0               526
Predicted AI-generated (1)                        32         623               3               658
Predicted Manipulated (2)                         55           0             561               616
Total Policy B                                   613         623             564              1800
```

#### Detailed Transition Breakdown
1. **Zero Attrition from Real:** Every single sample predicted as Real by Policy A (526 images) remained classified as Real by Policy B. This is guaranteed mathematically because $\Delta_0 = +0.5253$ provides an additive advantage to Class 0 over all other classes.
2. **Migration into Real:** Exactly **87 images** shifted from fake predictions to Real:
   - 32 images shifted from AI-generated to Real.
   - 55 images shifted from Manipulated to Real.
3. **Accuracy of Migrated Samples:**
   - **Genuinely Real Samples Rescued:** 36 images (Real TP increased from 403 to 439).
   - **Fake Samples Misclassified as Real (False Negatives):** 51 images (AI FN increased by 11; Manipulated FN increased by 40).
   - **Trade-off Ratio:** For every **1 genuine image** rescued from being falsely flagged as deepfake, **1.42 fake images** slipped past the detector undetected.

---

## 5. Scientific Discussion: Calibration Mechanics & Trade-offs

### 5.1 Why Real False Positives Decreased
In real-world deployment, accusing an authentic image of being an AI-generated forgery or malicious tamper carries a heavy reputational and operational cost (e.g., false content moderation strikes, legal liability).

The calibration vector $\boldsymbol{\tau} = [0.62, 1.00, 0.95]$ was chosen on the 600-image development calibration split to prioritize Real specificity. Under the monotonic logit-offset mapping:
$$\Delta_i = - T \ln(\tau_i)$$
Because $\tau_0 = 0.62 < 1.0$, the offset is positive:
$$\Delta_0 = - 1.0988 \times \ln(0.62) = \mathbf{+0.52526574}$$
This additive boost reduces the evidence threshold required for the network to assign the Real class. On the test set, this mechanism successfully dropped Real false positives from 197 to 161 (a **6.00% absolute decrease in Real FPR**).

### 5.2 Why Fake Detection Sensitivity Decreased
The trade-off is governed by the conservation of decision boundary mass. Because the Real decision region expanded, border-case synthetic images whose logits weakly favored AI or Manipulated were drawn into the Real classification region:
- **AI-generated Recall:** Dropped from 86.00% to 84.50% (-1.50%).
- **Manipulated Recall:** Dropped from 74.67% to 69.50% (-5.17%).
- **Mutual Confusion (Real $\leftrightarrow$ Manipulated):** Increased from 207 to 228 images. Subtle facial tampering artifacts (e.g., localized face-swapping or splicing) share high semantic overlap with pristine images, making Manipulated samples particularly vulnerable to leaking into the Real class when the Real threshold is relaxed.

---

## 6. The Validation-to-Test Generalization Gap

### 6.1 Empirical Gap Quantification
| Experimental Milestone | Dataset Description | Sample Size | Accuracy | Macro-F1 |
|:---|:---|:---:|:---:|:---:|
| **Experiment E1 Dev-Validation** | Split from `train-00000/00001` | 900 (300/class) | **90.00%** | **0.8999** |
| **Independent Vault (Phase 3)** | Sampled from `test-00001` | 1,800 (600/class) | **76.00%** | **0.7580** |
| **Final Independent Test (Phase 5, Policy A)** | Sampled from `test-00000` | 1,800 (600/class) | **75.94%** | **0.7577** |
| **Final Independent Test (Phase 5, Policy B)** | Sampled from `test-00000` | 1,800 (600/class) | **75.72%** | **0.7565** |

### 6.2 Analysis of the 14.06% Generalization Deficit
The drop from 90.00% validation accuracy to 75.94% final test accuracy is a classic **out-of-distribution (OOD) generalization gap**. Several key factors explain this gap:
1. **Distributional Shift in Test Shard:** The reserved `test-00000` shard contains image generators, manipulation methods, and compression artifacts that were not present in the development training split.
2. **Fine-Tuning Memorization vs. Representation:** ViT-B/16 was fine-tuned with 10,800 images using a frozen shallow prefix and unfrozen upper layers. While the attention maps successfully learned discrimination features on development data, the representations did not fully generalize across unseen manipulation toolsets.
3. **Academic Integrity:** In accordance with rigorous scientific standards, **90.00% must never be cited as the final operational accuracy of the system**. The true independent generalizability is **75.94% (Policy A)** or **75.72% (Policy B)**.

---

## 7. History of Unpromoted Alternative Experiments

To maintain complete documentation for project viva and exhibition verification, the following candidate experiments were investigated during Phase 4 and rejected:

### 7.1 Experiment F0 & F1: Multi-Scale Recurrent Attention Transformer (MS-RAT)
- **Architecture:** ViT-B/16 augmented with Recurrent Patch-Selection Attention Modules (PSAM) and auxiliary bounding-box localization loss.
- **Results:**
  - Experiment F0 achieved **80.78%** validation accuracy (lower than E1's 90.00%).
  - Experiment F1 suffered from class imbalance collapse, achieving only **66.44%** validation accuracy and becoming heavily biased toward the AI-generated class (86.33% AI recall vs 57.67% Real recall).
- **Disposition:** **ABORTED / NOT PROMOTED.** MS-RAT introduced architectural instability and gradient contention between classification and localization objectives.

### 7.2 Experiment E3-A: Layer-Wise Learning Rate Decay (LLRD) Audit
- **Architecture:** Intended as a controlled LLRD ablation from warm-start E1 checkpoint.
- **Audit Findings (Step 49):** The audit uncovered **7 concurrent optimization confounds** in `kaggle_vit_finetuning_phase4_exp_e3.py` (missing gradient accumulation, effective batch size halved from 32 to 16, doubled optimizer step frequency, step vs. epoch scheduler, halved classification head LR, frozen prefix dropout leakage, and optimizer momentum re-heating on converged weights).
- **Result:** Validation accuracy fell from 90.00% to **86.78%**.
- **Disposition:** **REJECTED / NOT PROMOTED.**

### 7.3 Experiments E3-B and E3-C
- **Experiment E3-B:** LLRD + Mixup / CutMix data augmentations.
- **Experiment E3-C:** LLRD + Sharpness-Aware Minimization (SAM).
- **Disposition:** **NEVER TRAINED.** Following the negative result and confounding analysis of E3-A in Step 49, all subsequent E3 retraining runs were formally canceled to conserve compute and avoid compounding errors.

---

## 8. Separation Between Image and Video Pipelines

A critical distinction must be maintained between the image detection results reported here and the FalsifyX video detection pipeline:

```
+-----------------------------------------------------------------------------------------+
|                               FALSIFYX DUAL-MODAL ARCHITECTURE                          |
+-----------------------------------------------------------------------------------------+
|                                           |                                             |
|        IMAGE DETECTION PIPELINE           |          VIDEO DETECTION PIPELINE           |
|                                           |                                             |
| • Spatial Backbone: ViT-B/16 (TorchVision)| • Spatial Backbone: EfficientNet-B0 (Frozen)|
| • Head: ImageMLPClassifier (768->256->3)  | • Temporal Backbone: 2-Layer Unidir. GRU    |
| • Input: Single Static Image (224x224)    | • Input: Frame Sequences (16 frames)        |
| • Checkpoint: best_exp_e1.pth             | • Checkpoint: best_video_temporal.pth       |
| • Parameters: ~86.0M                      | • Parameters: ~5.58M (1.58M trained)        |
| • Final Test Accuracy: 75.94% (Policy A)  | • Evaluated in Phase 9B / 34A               |
|                                           |                                             |
+-----------------------------------------------------------------------------------------+
```

Image model performance metrics, calibration thresholds, and confusion matrices apply **exclusively to the image classification service** and must not be conflated with video detection metrics.

---

## 9. Final Recommendations & Deployment Guidance

1. **Pre-Registration Integrity:** Policy B was formally pre-registered in Step 52 based on development data. Its performance on the final independent test set (75.72% accuracy, 26.83% Real FPR) has been recorded transparently.
2. **Withhold Automated Production Changes:** Although Policy B reduces Real false positives, it reduces Manipulated recall from 74.67% to 69.50%. For general deepfake detection where catching tampered media is critical, this may be an undesirable operational penalty.
3. **Recommendation:** **Retain Policy A (Standard Argmax) as the active default in the production Flask application** for the project demonstration. Withhold automated production deployment of Policy B until an application-level toggle or user preference can be introduced.

---

## 10. Document Verification Sign-Off

- **Lead Research Agent:** Antigravity (Google DeepMind Agentic Assistant)
- **Primary Checkpoint SHA-256:** `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`
- **Evaluation Manifest SHA-256:** `32c2bd10ea196d5e4dc45f933c33d633c7f59cba7bf150e4bf8c216d40c61f9c`
- **Scientific Audit Status:** **VERIFIED, ACCURATE, AND FINAL.**
