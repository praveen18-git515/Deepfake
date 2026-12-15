# Kaggle Experiment B Held-Out Test Evaluation Report

**Model:** Vision Transformer Base Patch 16 (ViT-B/16) + ImageMLPClassifier  
**Checkpoint:** `kaggle_experiment_results/FalsifyX_Best_Candidate/falsifyx_experiment_B/exp_b/best_exp_b.pth`  
**Checkpoint SHA-256:** `671c93956fb8d90eca1f09383af63908b5d4a98ce6920f2ac922926f05160629`  
**Evaluation Date:** 2026-11-18T14:46:38.915615  
**Evaluation Device:** cpu  
**Test Dataset:** `datasets/processed/omnifake_set/image/test_manifest.csv` (450 samples)  
**Test Manifest SHA-256:** `24f7ad90920b04362c68661242b331e6ca36b7d4cd0c3e84895930ecdba426c6`  

---

## 1. Primary Metrics

- **Overall Accuracy:** **72.67%** (327 / 450 correct)
- **Previous Baseline Accuracy:** **71.78%** (323 / 450 correct)
- **Accuracy Delta:** **+0.89%** (+4 correct samples)
- **Macro F1-Score:** **0.7284**
- **Macro Precision:** **0.7369**
- **Macro Recall:** **0.7267**
- **Weighted F1-Score:** **0.7284**

---

## 2. Confusion Matrix

```
                     Predicted Real   Predicted AI-gen   Predicted Manipulated   Total
Actual Real             101              13                 36                      150
Actual AI-gen           14               110                26                      150
Actual Manipulated      28               6                  116                     150
```

---

## 3. Per-Class Metrics

| Class Label | Precision | Recall | F1-Score | True Positives | False Positives | False Negatives | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real (0)** | 70.63% | 67.33% | 0.6894 | 101 | 42 | 49 | 150 |
| **AI-generated (1)** | 85.27% | 73.33% | 0.7885 | 110 | 19 | 40 | 150 |
| **Manipulated (2)** | 65.17% | 77.33% | 0.7073 | 116 | 62 | 34 | 150 |

---

## 4. Key Error Analysis

- **Real Images False Accusations:** 49 / 150 (13 as AI-gen, 36 as Manipulated)
- **Fakes Missed as Real:** 42 / 300 (14 AI-gen, 28 Manipulated)
- **Mutual Real <-> Manipulated Confusion:** 64 errors (vs. 66 errors in previous candidate baseline)
- **Subtype Confusion (AI <-> Manip):** 32 errors (26 AI as Manip, 6 Manip as AI)

---

*Report generated automatically by `scratch/evaluate_kaggle_experiment_b.py`.*
