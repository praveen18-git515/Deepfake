# FalsifyX — Phase 1 vs Phase 2 Experiment B Diagnostic Comparison Report

**Evaluation Purpose:** Controlled diagnostic comparison of Phase 1 (3,000-train baseline) vs Phase 2 (10,800-train expanded) ViT-B/16 models on the 450-image Legacy Validation benchmark.

> [!NOTE]
> **Methodological Clarification:** This evaluation is strictly a **diagnostic comparison** on the in-domain legacy validation distribution. It measures model convergence, representation capacity, and learning trajectories across training pool expansions. It does **not** substitute for the untouched 1,500-image Final Test Vault.

---

## 1. Verified Model Artifacts & Hashes

| Model Identifier | Training Set Size | Checkpoint File | Checkpoint SHA-256 | Strict Load Status |
| :--- | :---: | :--- | :--- | :---: |
| **Phase 1 Exp B** | 3,000 images | `best_exp_b.pth` | `671c93956fb8d90eca1f09383af63908b5d4a98ce6920f2ac922926f05160629` | Verified (156 tensors) |
| **Phase 2 Exp B** | 10,800 images | `best_exp_b.pth` | `3cb096fc4cdce148555e022d40ef447cd5c5d9a61651d83e7101996f06985a67` | Verified (156 tensors) |

**Validation Manifest:** `datasets/processed/phase2_expanded/manifests/val_legacy_manifest_450.csv`  
**Manifest SHA-256:** `1db1e8c112ed5d488aaa2cf16a3aa666afd64c9870764c2eec592a41518d447d` (Exactly 450 images, 150/class)  
**Evaluation Timestamp:** `2026-11-18T18:13:40.226548`  

---

## 2. Primary Comparative Performance

| Metric | Phase 1 Exp B (Baseline) | Phase 2 Exp B (Expanded Data) | Comparison Delta | Relative Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Accuracy** | **88.22%** (397/450) | **88.00%** (396/450) | **-0.22%** (-1 images) | -0.25% |
| **Macro-F1 Score** | **0.8825** | **0.8800** | **-0.0025** | — |
| **Macro-Precision** | 0.8832 | 0.8801 | -0.0031 | — |
| **Macro-Recall** | 0.8822 | 0.8800 | -0.0022 | — |
| **Real $\leftrightarrow$ Manip Mutual Errors** | 29 errors | 29 errors | **+0 errors** | — |

---

## 3. Per-Class Precision, Recall & F1 Comparison

| Class Name | Phase 1 Prec | Phase 2 Prec | Phase 1 Rec | Phase 2 Rec | Phase 1 F1 | Phase 2 F1 | F1 Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real** | 0.8397 | 0.8497 | 0.8733 | 0.8667 | 0.8562 | 0.8581 | **+0.0019** |
| **AI-generated** | 0.9315 | 0.9139 | 0.9067 | 0.9200 | 0.9189 | 0.9169 | **-0.0020** |
| **Manipulated** | 0.8784 | 0.8767 | 0.8667 | 0.8533 | 0.8725 | 0.8649 | **-0.0076** |

---

## 4. Confusion Matrices (Ground Truth Rows $\times$ Predicted Columns)

### Phase 1 Experiment B (Baseline 3,000 Training Samples)

| Ground Truth \ Predicted | Pred Real | Pred AI-generated | Pred Manipulated | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Real (Class 0)** | **131** | 7 | 12 | 150 |
| **AI-generated (Class 1)** | 8 | **136** | 6 | 150 |
| **Manipulated (Class 2)** | 17 | 3 | **130** | 150 |

### Phase 2 Experiment B (Expanded 10,800 Training Samples)

| Ground Truth \ Predicted | Pred Real | Pred AI-generated | Pred Manipulated | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Real (Class 0)** | **130** | 8 | 12 | 150 |
| **AI-generated (Class 1)** | 6 | **138** | 6 | 150 |
| **Manipulated (Class 2)** | 17 | 5 | **128** | 150 |

---

## 5. Model Agreement & Disagreement Breakdown

- **Identical Predictions (Both Correct or Both Wrong):** 432 / 450 (96.00%)
- **Phase 2 Correct, Phase 1 Incorrect (Direct Gains):** 8 images
- **Phase 1 Correct, Phase 2 Incorrect (Regressions):** 9 images
- **Net Sample Improvement:** -1 images

---

## 6. Output Files & Artifact Links

- Phase 1 Detailed Predictions: [`evaluation/phase2_legacy_comparison/phase1_predictions.csv`](file:///C:/MCA 1st Year/Deepfake_Detection_first/Deepfake_Detection/evaluation/phase2_legacy_comparison/phase1_predictions.csv)
- Phase 2 Detailed Predictions: [`evaluation/phase2_legacy_comparison/phase2_predictions.csv`](file:///C:/MCA 1st Year/Deepfake_Detection_first/Deepfake_Detection/evaluation/phase2_legacy_comparison/phase2_predictions.csv)
- Side-by-Side Comparison: [`evaluation/phase2_legacy_comparison/side_by_side_predictions.csv`](file:///C:/MCA 1st Year/Deepfake_Detection_first/Deepfake_Detection/evaluation/phase2_legacy_comparison/side_by_side_predictions.csv)
- Machine-Readable Metrics: [`evaluation/phase2_legacy_comparison/comparison_summary.json`](file:///C:/MCA 1st Year/Deepfake_Detection_first/Deepfake_Detection/evaluation/phase2_legacy_comparison/comparison_summary.json)
