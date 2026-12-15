# FalsifyX — Phase 2 Experiment B Final Test Vault Evaluation Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Evaluation Scope:** Held-Out Final Test Vault Benchmark (1,500 Images, Balanced 500/Class)  
**Evaluation Date:** 2026-11-18T19:51:32.125365  
**Model Checkpoint:** `C:\MCA 1st Year\Deepfake_Detection_first\Deepfake_Detection\kaggle_experiment_results\FalsifyX_Phase2_ExpB\best_exp_b.pth`  
**Checkpoint SHA-256:** `3cb096fc4cdce148555e022d40ef447cd5c5d9a61651d83e7101996f06985a67`  
**Test Manifest:** `C:\MCA 1st Year\Deepfake_Detection_first\Deepfake_Detection\datasets\processed\phase2_expanded\manifests\final_test_vault_manifest_1500.csv`  
**Manifest SHA-256:** `70315ad9f0985338fe0eb3b54a9e96c14017fe701e775e4634667e809f940ecf`  

---

## 1. Executive Summary

The Phase 2 Experiment B Vision Transformer (`ViT-B/16` + `ImageMLPClassifier`) was evaluated on the sealed, previously unevaluated **1,500-image Final Test Vault** sampled from `test-00001.parquet`.

| Evaluation Metric | Measured Value | Standard Deviation / Confidence Interval |
| :--- | :---: | :--- |
| **Overall Accuracy** | **76.67%** (1150/1500) | **95% CI: [74.53%, 78.81%]** (Margin $\pm2.14\%$) |
| **Macro-Averaged F1** | **0.7674** | Arithmetic mean of per-class F1 scores |
| **Macro-Precision** | **0.7702** | Arithmetic mean of per-class precision |
| **Macro-Recall** | **0.7667** | Arithmetic mean of per-class recall |
| **False Positive Fake Rate** | **27.00%** (135/500) | Authentic Real images incorrectly classified as Fake |
| **False Negative Fake Rate** | **14.40%** (144/1000) | Fake images (AI or Manipulated) incorrectly classified as Real |
| **Real $\leftrightarrow$ Manipulated Confusion** | **166 errors** | Direct ambiguity between authentic and tampered content |

---

## 2. Per-Class Performance Breakdown

| Class ID | Class Label | Support (N) | Precision | Recall | F1 Score | True Positives | False Positives | False Negatives |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | **Real** | 500 | 0.7171 | 0.7300 | **0.7235** | 365 | 144 | 135 |
| 1 | **AI-generated** | 500 | 0.8496 | 0.7680 | **0.8067** | 384 | 68 | 116 |
| 2 | **Manipulated** | 500 | 0.7440 | 0.8020 | **0.7719** | 401 | 138 | 99 |

---

## 3. Full 3×3 Confusion Matrix

Rows represent Ground Truth labels; Columns represent Model Predictions.

| Ground Truth \ Predicted | Predicted Real | Predicted AI-generated | Predicted Manipulated | Total Support |
| :--- | :---: | :---: | :---: | :---: |
| **Real (Class 0)** | **365** | 37 | 98 | 500 |
| **AI-generated (Class 1)** | 76 | **384** | 40 | 500 |
| **Manipulated (Class 2)** | 68 | 31 | **401** | 500 |

---

## 4. Forensic Error Analysis

### 4.1 False Positive Fake Analysis (Authentic Content Misclassification)
- **Total Real images misclassified as fake:** 135 / 500 (27.00%)
  - Real predicted as AI-generated: 37 images
  - Real predicted as Manipulated: 98 images

### 4.2 False Negative Fake Analysis (Missed Manipulations and Synthetic Content)
- **Total Fake images misclassified as Real:** 144 / 1,000 (14.40%)
  - AI-generated predicted as Real: 76 / 500 images
  - Manipulated predicted as Real: 68 / 500 images

### 4.3 Real-to-Manipulated Mutual Confusion
- **Real predicted as Manipulated:** 98
- **Manipulated predicted as Real:** 68
- **Total Mutual Real $\leftrightarrow$ Manipulated Ambiguity:** 166 errors

---

## 5. Methodological & Preprocessing Invariants

- **EXIF Handling:** `ImageOps.exif_transpose` applied safely before transformation.
- **Normalization:** Standard ImageNet channel means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]`.
- **Spatial Pipeline:** Bilinear Resize to 256 followed by deterministic CenterCrop to 224x224.
- **Inference Protocol:** Executed under `torch.inference_mode()` with frozen evaluation weights (`eval()`).
- **Zero Hyperparameter Tuning Rule:** Results are strictly recorded for reporting; no decision thresholds or parameters were tuned against this vault.

---

## 6. Output Artifacts & Links

- Full Prediction Records: [`evaluation/phase2_final_vault/final_test_predictions.csv`](file:///C:/MCA 1st Year/Deepfake_Detection_first/Deepfake_Detection/evaluation/phase2_final_vault/final_test_predictions.csv)
- 3x3 Confusion Matrix: [`evaluation/phase2_final_vault/final_confusion_matrix.csv`](file:///C:/MCA 1st Year/Deepfake_Detection_first/Deepfake_Detection/evaluation/phase2_final_vault/final_confusion_matrix.csv)
- Machine-Readable Summary JSON: [`evaluation/phase2_final_vault/final_evaluation_summary.json`](file:///C:/MCA 1st Year/Deepfake_Detection_first/Deepfake_Detection/evaluation/phase2_final_vault/final_evaluation_summary.json)
