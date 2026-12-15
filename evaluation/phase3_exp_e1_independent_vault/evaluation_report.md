# FalsifyX — Phase 3 Experiment E1 Independent Test Vault Evaluation Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Evaluation Scope:** Phase 3 Held-Out Independent Test Vault Benchmark (1,800 Images, Balanced 600/Class)  
**Evaluation Timestamp:** `2026-11-18T23:37:31.406769`  
**Model Checkpoint:** `C:\MCA 1st Year\Deepfake_Detection_first\Deepfake_Detection\kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth`  
**Checkpoint SHA-256:** `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`  
**Test Manifest:** `C:\MCA 1st Year\Deepfake_Detection_first\Deepfake_Detection\datasets/processed/phase3_independent_vault/manifests/phase3_independent_test_vault_manifest_1800.csv`  
**Manifest SHA-256:** `c76b8525ca28771e1dfac5a7cfccdbaea4b298002a6f1054360d9c8e32b5ac44`  

---

## 1. Executive Summary

The locked **Phase 3 Experiment E1 Vision Transformer** (`ViT-B/16` + `ImageMLPClassifier`) was evaluated on the sealed **1,800-image Phase 3 Independent Test Vault** reserved from `test-00001.parquet`.

| Evaluation Metric | Measured Value | Confidence Interval / Description |
| :--- | :---: | :--- |
| **Overall Accuracy** | **76.00%** (1368/1800) | **95% Normal CI: [74.03%, 77.97%]** (Wilson: [73.97%, 77.92%]) |
| **Macro-Averaged F1** | **0.7591** | Arithmetic mean of per-class F1 scores |
| **Macro-Precision** | **0.7598** | Arithmetic mean of per-class precision |
| **Macro-Recall** | **0.7600** | Arithmetic mean of per-class recall |
| **False Positive Fake Rate** | **31.83%** (191/600) | Authentic Real images incorrectly classified as Fake |
| **False Negative Fake Rate** | **11.50%** (138/1200) | Fake images (AI or Manipulated) incorrectly classified as Real |
| **Real $\leftrightarrow$ Manipulated Confusion** | **198 errors** | Direct ambiguity between authentic and tampered content |

---

## 2. Per-Class Performance Breakdown

| Class ID | Class Label | Support (N) | Precision | Recall | F1 Score | True Positives | False Positives | False Negatives |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | **Real** | 600 | 0.7477 | 0.6817 | **0.7132** | 409 | 138 | 191 |
| 1 | **AI-generated** | 600 | 0.7971 | 0.8183 | **0.8076** | 491 | 125 | 109 |
| 2 | **Manipulated** | 600 | 0.7347 | 0.7800 | **0.7567** | 468 | 169 | 132 |

---

## 3. Confusion Matrix (3x3)

| Ground Truth \ Predicted | Pred: Real (0) | Pred: AI-generated (1) | Pred: Manipulated (2) | Total |
| :--- | :---: | :---: | :---: | :---: |
| **True: Real (0)** | **409** (Recall 68.2%) | 59 | 132 | 600 |
| **True: AI-generated (1)** | 72 | **491** (Recall 81.8%) | 37 | 600 |
| **True: Manipulated (2)** | 66 | 66 | **468** (Recall 78.0%) | 600 |
| **Total Predicted** | 547 | 616 | 637 | 1800 |

---

## 4. Forensic Error Analysis

- **False-Positive Fake Rate (FP Fake):** 31.83% (191/600)
  - Real images predicted as AI-generated: 59
  - Real images predicted as Manipulated: 132
- **False-Negative Fake Rate (FN Fake):** 11.50% (138/1200)
  - AI-generated images predicted as Real: 72
  - Manipulated images predicted as Real: 66
- **Real $\leftrightarrow$ Manipulated Mutual Confusion:** 198 errors
  - Real predicted as Manipulated: 132
  - Manipulated predicted as Real: 66
- **Synthetic $\leftrightarrow$ Manipulated Cross-Fake Ambiguity:** 103 errors
  - AI-generated predicted as Manipulated: 37
  - Manipulated predicted as AI-generated: 66

---

## 5. Dataset Boundary & Generalization Disclosure

1. **Disjointness:** The 1,800 test vault images are strictly sample-disjoint and near-duplicate screened (dHash/pHash Hamming > 4) from the 10,800 training images, 900 validation images, 450 legacy validation images, and the 1,500 Phase 2 test vault.
2. **Source Shard Context:** The vault was reserved exclusively from `test-00001.parquet` of the Omni-Fake-SET distribution. While strictly held-out, it shares the broader synthetic generation and tampering pipelines of the Omni-Fake-SET dataset, and therefore does not demonstrate out-of-distribution generalizability to unseen external datasets.
3. **Zero Selection Feedback:** This evaluation benchmark was locked prior to inference and must never be used to guide hyperparameter selection or model adjustments.

