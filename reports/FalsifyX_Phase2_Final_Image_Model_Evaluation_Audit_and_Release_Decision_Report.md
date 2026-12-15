# FalsifyX — Final Image Model Evaluation Audit and Release Decision Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Evaluation Milestone:** Step 85 — Phase 2 Experiment B Final Audit & Release Decision (Corrected)  
**Operating Mode:** STRICT READ-ONLY AUDIT AND DOCUMENTATION  
**Date:** November 18, 2026  
**Status:** AUDIT COMPLETED — FORMAL RELEASE DECISION RENDERED  

---

## 1. Executive Summary

This report establishes the technical audit, empirical verification, and formal release decision for the **Phase 2 Experiment B Image Classification Model** (`ViT-B/16` + `ImageMLPClassifier`).

The candidate model was fine-tuned on an expanded training dataset of **10,800 balanced images** (3,600/class) and evaluated in a single-pass execution on the sealed, previously unevaluated **1,500-image Final Test Vault** (`test-00001.parquet`), which was filtered to guarantee zero near-duplicate overlap with development data.

### 1.1 Core Audit Findings
1. **Measured Held-Out Test Accuracy:** **76.67% (1,150 / 1,500 correct)** with a **95% Confidence Interval of [74.53%, 78.81%]** (margin of error $\pm 2.14\%$).
2. **Macro-Averaged F1 Score:** **0.7674** (Macro-Precision: 0.7702, Macro-Recall: 0.7667).
3. **Target Gap:** The project target accuracy threshold of **90.00% was NOT achieved** (shortfall: -13.33 percentage points).
4. **False-Positive Fake Rate:** **27.00% of authentic Real images (135 out of 500)** were falsely classified as fraudulent (37 as AI-generated, 98 as Manipulated).
5. **Absence of Paired Comparison:** The candidate's 76.67% accuracy on the 1,500-image Final Test Vault cannot be interpreted as a direct +4.89% improvement over the historical 71.78% baseline because the two evaluations were conducted on distinct test datasets (`test-00001.parquet` vs `test-00000.parquet`).
6. **Production System Integrity:** The active production image model, video detection pipeline, Flask web routes, and user authentication remain **100% intact, unmodified, and unreplaced**.

### 1.2 Formal Release Recommendation
> [!IMPORTANT]
> **FORMAL DECISION: RETAIN AS EXPERIMENTAL CANDIDATE — DO NOT PROMOTE TO PRODUCTION.**  
> While the Phase 2 candidate model was successfully evaluated on a high-power 1,500-image test vault, a **27.00% false-positive rate on authentic media** (135 / 500 authentic Real images misclassified as fake) violates production reliability and forensic standards. Furthermore, the overall accuracy of 76.67% falls short of the project's 90.00% acceptance target. The model will remain archived as an experimental research candidate, serving as an evidence-backed study of dataset scaling and architecture boundaries for the MCA project dissertation.

---

## 2. Verified Final Test Results (N = 1,500 Images)

The single-pass evaluation was executed using [`scratch/evaluate_phase2_final_vault.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/scratch/evaluate_phase2_final_vault.py) on the 1,500-image Final Test Vault. All results are cryptographically tied to the frozen manifest and checkpoint.

### 2.1 Overall Performance Metrics

| Evaluation Metric | Measured Value | Standard Normal 95% Confidence Interval | Methodological Interpretation |
| :--- | :---: | :---: | :--- |
| **Overall Accuracy** | **76.67%** | **[74.53%, 78.81%]** | 1,150 correct classifications out of 1,500 held-out images |
| **Total Incorrect** | **23.33%** | — | 350 misclassifications across all three classes |
| **Macro-F1 Score** | **0.7674** | — | Balanced harmonic mean of precision and recall |
| **Macro-Precision** | **0.7702** | — | Unweighted arithmetic mean of class precisions |
| **Macro-Recall** | **0.7667** | — | Unweighted arithmetic mean of class recalls |
| **Margin of Error** | $\mathbf{\pm 2.14\%}$ | $Z = 1.96$ | Estimated precision of the 1,500-sample benchmark |

### 2.2 Per-Class Precision, Recall, and F1 Breakdown

| Class ID | Class Label | True Positives (TP) | False Positives (FP) | False Negatives (FN) | Support (N) | Precision | Recall | Class F1 Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Real** | 365 | 144 | 135 | 500 | 71.71% | **73.00%** | **0.7235** |
| **1** | **AI-generated** | 384 | 68 | 116 | 500 | 84.96% | **76.80%** | **0.8067** |
| **2** | **Manipulated** | 401 | 138 | 99 | 500 | 74.40% | **80.20%** | **0.7719** |
| **—** | **Macro Average** | **1,150** | **350** | **350** | **1,500** | **77.02%** | **76.67%** | **0.7674** |

### 2.3 Full 3×3 Confusion Matrix

Rows represent Ground Truth labels; Columns represent Model Predictions:

| Ground Truth \ Predicted | Predicted Real (Class 0) | Predicted AI-generated (Class 1) | Predicted Manipulated (Class 2) | Total Support | Class Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Real (Class 0)** | **365** | 37 | 98 | 500 | **73.00%** |
| **AI-generated (Class 1)** | 76 | **384** | 40 | 500 | **76.80%** |
| **Manipulated (Class 2)** | 68 | 31 | **401** | 500 | **80.20%** |
| **Total Predicted** | **509** | **452** | **539** | **1,500** | — |

---

## 3. Production System Integrity Audit

A comprehensive hash and filesystem audit confirms that the production environment was **completely isolated** from the experimental pipeline:

| System Component | Production Path | Expected SHA-256 Digest | Actual SHA-256 Digest | Documented Performance Benchmark | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Production Image Model** | `models/trained/phase13a/image/best_image_mlp.pth` | `702ada2d...` | `702ada2d...` | **71.78% accuracy** on 450-sample canonical test split (Phase 32) | **100% INTACT** |
| **Production Video Model** | `models/trained/phase9b/video/best_video_temporal.pth` | `335287bd...` | `335287bd...` | **92.00% accuracy** on 300-video test split (Phase 32) | **100% INTACT** |
| **Flask Routes & Web App** | `app/routes.py`, `app/templates/`, `app/static/` | Verified against git HEAD | Verified against git HEAD | Active web UI and detection endpoints | **100% INTACT** |
| **Pipeline Manager** | `detection/pipeline_manager.py` | Active routing to `IMAGE_MLP_CHECKPOINT_PATH` | Active routing | Integrity constants verified | **100% INTACT** |
| **Database & User Auth** | `instance/falsifyx.db`, `instance/users.json` | Active persistent credential stores | Active persistent | User authentication isolated | **100% INTACT** |

> [!NOTE]
> All experimental training, data extraction, and evaluation took place in isolated directories: `datasets/processed/phase2_expanded/`, `kaggle_experiment_results/FalsifyX_Phase2_ExpB/`, and `evaluation/phase2_final_vault/`. Production files were never overwritten or modified during execution.

---

## 4. Multi-Dataset Evaluation Clarification (Absence of Paired Comparison)

To ensure methodological rigor in the MCA dissertation, evaluations across different test datasets must **never be presented as a paired comparison**. The table below contextualizes model performance across distinct historical benchmarks:

| Model Version | Training Data Size | Evaluation Split / Dataset | Sample Count (N) | Overall Accuracy | Macro-F1 | Real Recall | Manip Recall | Dataset Role / Nature |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Phase 9B (Linear Head)** | 3,000 | Canonical Test (`test-00000`) | 450 | 61.33% | 0.6142 | 61.33% | 61.33% | Historical linear probe baseline |
| **Phase 13A (Production MLP)** | 3,000 | Canonical Test (`test-00000`) | 450 | **71.78%** | **0.7197** | 69.33% | 72.67% | **Active Production Image Benchmark** |
| **Phase 13A (Production MLP)** | 3,000 | Extended Benchmark (`test-00000`) | 3,000 | 73.33% | 0.7341 | 70.27% | 73.33% | Extended candidate stress test |
| **Phase 1 Exp B (Kaggle T4)** | 3,000 | Legacy Validation (`train-00000`) | 450 | 88.22% | 0.8822 | 87.33% | 88.00% | In-domain diagnostic check |
| **Phase 2 Exp B (Candidate)** | 10,800 | Legacy Validation (`train-00000`) | 450 | 88.00% | 0.8800 | 88.00% | 88.00% | In-domain capacity diagnostic |
| **Phase 2 Exp B (Candidate)** | 10,800 | New Validation (`train-00000+01`) | 900 | 89.89% | 0.8989 | 89.67% | 90.33% | Expanded validation benchmark |
| **Phase 2 Exp B (Candidate)** | **10,800** | **Final Test Vault (`test-00001`)** | **1,500** | **76.67%** | **0.7674** | **73.00%** | **80.20%** | **Held-Out Final Evaluation Vault** |

### 4.1 Methodological Distinction: Distinct Test Sets
- **Different Test Slices:** The Phase 13A production model's 71.78% accuracy and 72.67% Manipulated recall were measured on a 450-sample slice drawn exclusively from `test-00000.parquet`. In contrast, the Phase 2 Experiment B candidate model's 76.67% accuracy and 80.20% Manipulated recall were measured on a completely separate 1,500-sample vault drawn from `test-00001.parquet`.
- **No Paired Improvement Claim:** Because these two evaluations evaluated different images drawn from distinct Parquet shards, the difference in scores does **NOT** establish a paired evaluation or prove a causal +4.89% improvement from training data expansion. Claiming a direct percentage delta across different test sets is methodologically invalid.
- **Statistical Resolution:** The Canonical Test (N=450) exhibits an estimated 95% confidence interval margin of error of $\pm 4.15\%$, whereas the Final Test Vault (N=1,500) achieves a tighter margin of $\pm 2.14\%$. Each result represents an independent point-in-time estimate on its respective test distribution.

---

## 5. Generalization Limitations & Forensic Risk Analysis

The detailed forensic error analysis highlights structural challenges in automated image forgery detection:

```
Error Distribution (Total Misclassifications = 350 / 1500):
├── False Positive Fake (135 images / 38.6% of all errors):
│   ├── Real -> AI-Generated:   37 images ( 7.4% of all Real)
│   └── Real -> Manipulated:    98 images (19.6% of all Real)
├── False Negative Fake (144 images / 41.1% of all errors):
│   ├── AI-Generated -> Real:   76 images (15.2% of all AI)
│   └── Manipulated -> Real:    68 images (13.6% of all Manipulated)
└── Cross-Forgery Confusion (71 images / 20.3% of all errors):
    ├── AI-Generated -> Manipulated: 40 images
    └── Manipulated -> AI-Generated: 31 images
```

### 5.1 The Critical Operational Risk: 27.00% False-Positive Fake Rate
In forensic verification, accusing authentic content carries severe asymmetric risk:
- **Observed Rate:** **135 out of 500 authentic Real images** were classified as fraudulent (**27.00% False Positive Fake rate**).
- **Reputational and Editorial Harm:** In journalism, social media moderation, and legal contexts, falsely labeling authentic photographs as "AI-generated" or "Manipulated" damages credibility and silences authentic reporting.
- **User Trust Erosion:** An automated tool that generates false alarms on more than 1 in 4 authentic images fails user acceptance criteria and creates operational alert fatigue.

### 5.2 Real-to-Manipulated Mutual Confusion (166 Errors)
- **98 Real images were misclassified as Manipulated**, while **68 Manipulated images were misclassified as Real** (total: 166 mutual errors).
- **Empirical Cause:** Localized tampering (inpainting, object removal) typically affects only a small percentage of total pixels ($< 15\%$ of image area). In a standard Vision Transformer operating on uniform $16 \times 16$ spatial patches, the CLS token feature vector is often dominated by authentic background semantics, creating ambiguity between subtle tampering boundaries and natural high-frequency textures or compression artifacts.

---

## 6. Frozen Reproducibility Records

All experimental artifacts have been sealed with SHA-256 cryptographic digests to ensure complete reproducibility:

| Artifact Identifier | Filesystem Path | SHA-256 Cryptographic Hash |
| :--- | :--- | :--- |
| **Phase 2 Checkpoint** | `kaggle_experiment_results/FalsifyX_Phase2_ExpB/best_exp_b.pth` | `3cb096fc4cdce148555e022d40ef447cd5c5d9a61651d83e7101996f06985a67` |
| **Final Test Vault Manifest** | `datasets/processed/phase2_expanded/manifests/final_test_vault_manifest_1500.csv` | `70315ad9f0985338fe0eb3b54a9e96c14017fe701e775e4634667e809f940ecf` |
| **Expanded Training Manifest** | `datasets/processed/phase2_expanded/manifests/train_manifest_10800.csv` | `a3134d9bdc1ca2fe45796013be0d2c32aee8e9371d054a99d21171599c511298` |
| **New Validation Manifest** | `datasets/processed/phase2_expanded/manifests/val_manifest_900.csv` | `c8aabd7bbddf049b9e75596b74d4c929eb9738f8066e814232807aae9812359e` |
| **Legacy Validation Manifest** | `datasets/processed/phase2_expanded/manifests/val_legacy_manifest_450.csv` | `1db1e8c112ed5d488aaa2cf16a3aa666afd64c9870764c2eec592a41518d447d` |
| **Kaggle Deployment Bundle** | `kaggle_packages/falsifyx_phase2_image_11700.zip` | `f1ff8cf8d1ba706f4cc25637bc0e465229b699a2d574b7069cf67a403bfe04ec` |
| **Evaluation Summary JSON** | `evaluation/phase2_final_vault/final_evaluation_summary.json` | `dfc63a660a931ca879c940d99ba7b7e0ad10115e4a8677fec2d5e9d9e97f2c8f` |
| **Prediction Records CSV** | `evaluation/phase2_final_vault/final_test_predictions.csv` | `dcbef2c70da0e8e9e23ba9ec8619bcbb8b97b2bc777b75fefd77e433f0e74f88` |
| **Confusion Matrix CSV** | `evaluation/phase2_final_vault/final_confusion_matrix.csv` | `606ea2f65a4e5124fa68ff2103f169f99f3da59ca3df7df20ef9cfd98ba29a8f` |

---

## 7. Strategic Release Recommendation & Future Research Directions

### 7.1 Production Release Recommendation
- **Formal Decision:** **Do NOT promote Phase 2 Experiment B to production.**
- **Preserved Production Deployment:** Keep the active Phase 13A checkpoint (`best_image_mlp.pth`) in production. While its measured accuracy on the canonical 450-sample test set is 71.78%, it is paired with verified temperature calibration guardrails (`T = 1.0` and fallback thresholding) that prevent aggressive overconfidence.
- **Candidate Archival:** Archive Phase 2 Experiment B under `models/experimental/phase2_expb/` as an advanced research candidate.
- **Video Model Confirmation:** The production video classification pipeline (`models/trained/phase9b/video/best_video_temporal.pth`), which achieved **92.00% accuracy** on its documented 300-video test split, remains untouched.

### 7.2 Experimental Observations (Empirically Verified)
1. **Validation vs Held-Out Generalization Drop:**
   High in-domain validation accuracy (~89.89% on `train-00000+01`) does not guarantee equivalent held-out performance (76.67% on `test-00001`), demonstrating domain shift across generator families.
2. **Limits of Pure Spatial RGB Representation:**
   Fine-tuning top transformer blocks on 10,800 spatial RGB images achieved 76.67% accuracy, confirming that spatial cues alone struggle to separate inpainting boundaries from natural textures.

### 7.3 Proposed Future Enhancements (Research Roadmap for Future Work)
To bridge the gap toward $\ge 90\%$ accuracy without high false-positive rates, future research should explore architectural paradigms beyond standard spatial ViT fine-tuning:
1. **Dual-Stream Spatial-Frequency Networks:**
   Combining a spatial ViT stream with a discrete cosine transform (DCT) or Steganalysis Rich Model (SRM) filter stream to expose frequency-domain generator artifacts that survive spatial resizing.
2. **Localized Tampering Bounding Heads:**
   Utilizing dataset bounding box annotations to train an auxiliary localization head that guides attention to manipulation boundaries and penalizes false alarms on authentic backgrounds.
3. **Confidence-Gated Rejection / Human-in-the-Loop:**
   Implementing an "Inconclusive / Requires Verification" decision bucket when top-class softmax confidence falls below 0.65, protecting authentic media from false accusations.

---

## 8. MCA Project Submission Conclusion

This Phase 2 investigation delivers a rigorous, academically sound study on machine learning generalization in deepfake and synthetic content detection:

1. **Methodological Rigor Over Inflated Claims:**
   Rather than reporting inflated validation numbers (89.89%) or making invalid paired comparisons across different test slices, this audit enforced single-pass evaluation on a cryptographically sealed, perceptually isolated 1,500-image vault, establishing a verified held-out benchmark of **76.67% accuracy (95% CI: [74.53%, 78.81%])**.
2. **Evidence-Based Engineering Decision:**
   The decision to reject production promotion—driven by the **27.00% false-positive rate on authentic content** and the shortfall against the 90.00% target—demonstrates industry-standard model governance. Prioritizing system reliability over marginal metric shifts aligns with professional software engineering principles.
3. **Academic Value for MCA Dissertation:**
   The empirical evidence, complete error distribution analysis, and frozen reproducibility digests provide an authentic, publication-grade foundation for the final dissertation documentation.
