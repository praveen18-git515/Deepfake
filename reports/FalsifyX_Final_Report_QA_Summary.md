# FalsifyX — Final MCA Project Report Quality Assurance Review & Verification Summary

**Document ID:** `reports/FalsifyX_Final_Report_QA_Summary.md`  
**Execution Date:** 2026-11-20  
**Candidate Name:** Praveen Chandru Gouda (USN: `4NI25MC042`)  
**Project Title:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Degree Program:** Master of Computer Applications (MCA), Academic Year 2026–2027  
**Department / Institution:** Department of MCA, The National Institute of Engineering (NIE), Mysuru  
**Affiliation:** Autonomous Institute under Visvesvaraya Technological University (VTU), Belagavi  
**Operating Mode:** FINAL COMPREHENSIVE QUALITY ASSURANCE & VERIFICATION  
**Status:** **SUBMISSION READY — 100% VERIFIED AND AUDITED**  

---

## 1. Executive Summary & Verification Scope

In accordance with institutional requirements of The National Institute of Engineering (NIE), Mysuru, and VTU dissertation guidelines, a rigorous, multi-point Quality Assurance (QA) audit was performed on the compiled MCA project report deliverables:

1. **Submission-Ready PDF Deliverable:** [`reports/FalsifyX_MCA_Project_Report_Submission_Ready.pdf`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/reports/FalsifyX_MCA_Project_Report_Submission_Ready.pdf) (73 Pages, 2.28 MB)
2. **Submission-Ready Word Deliverable:** [`reports/FalsifyX_MCA_Project_Report_Submission_Ready.docx`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/reports/FalsifyX_MCA_Project_Report_Submission_Ready.docx) (73 Pages, 3.28 MB)
3. **Master Recompiled Copies:** [`reports/FalsifyX_MCA_Project_Report_Final.pdf`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/reports/FalsifyX_MCA_Project_Report_Final.pdf) and [`reports/FalsifyX_MCA_Project_Report_Final.docx`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/reports/FalsifyX_MCA_Project_Report_Final.docx)

This review confirms that all empirical figures, architectural specifications, dataset partition counts, mathematical formulas, and visual assets are strictly grounded in verified project implementation artifacts, with zero unverified claims or conflated metrics.

---

## 2. Technical Accuracy Audit & Ground Truth Verification

### 2.1 Model Identity & Deployment Boundary Verification
* **Active Production Image Model:** Confirmed to be the **Phase 9C-2 candidate checkpoint** (`models/experimental/phase9c2/vit_b16_top2_finetuned_candidate.pth`, SHA-256: `320059261e724bbf22a55ce1cafa9bbc3a20317e1a4d209c175946059910a88d`), actively mounted in `detection/pipeline_manager.py` and calibrated post-hoc via Temperature Scaling at $T = 2.5969$.
* **Research Image Model (Experiment E1):** Confirmed to be the **offline research benchmark model** (`kaggle_experiment_results/FalsifyX_Phase3_E1_E2_Results/exp_e1/best_exp_e1.pth`, SHA-256: `db512dcc5fabcfb1b0e166bfa2bcab5cc133510ec4a95848a73b3108ba1f93b6`).
* **Deployment Status:** The report explicitly states across the Abstract, Chapter 1 (Scope), Chapter 4 (Methodology), Chapter 6 (Architecture), Chapter 7 (Implementation), Chapter 9 (Sections 9.2, 9.4, 9.9 and Table 9.7), and Chapter 11 (Conclusion) that **Experiment E1 is an offline research benchmark and is NOT deployed in active production**.
* **Architectural Compatibility:** Verified that both checkpoints share identical TorchVision ViT-B/16 backbones (frozen encoder blocks 0–9, fine-tuned blocks 10–11) and `ImageMLPClassifier` heads (`Linear(768, 256) -> LayerNorm -> GELU -> Dropout(0.30) -> Linear(256, 3)`), strictly matching all **156 parameter tensor keys** in their state dictionaries.

### 2.2 Independent Test Metrics vs. Validation Scores (Zero Conflation)
* **Production Image Model:**
  - Canonical Test Split (450 images, 150/class from `test-00000.parquet`): **71.78% accuracy** ($323 / 450$ correct), **71.97% Macro-F1** (Real: 68.20%, AI-gen: 78.29%, Manipulated: 69.43%).
  - Extended Benchmark (3,000 images, 1,000/class from `test-00001.parquet`): **73.33% accuracy** ($2,200 / 3,000$ correct), **73.41% Macro-F1**.
* **Research Image Model (Experiment E1):**
  - Development Validation Split (900 images from `train-00000/00001`): **90.00% validation accuracy** (Macro-F1: 0.8999). Upholding academic integrity, this figure is strictly reported as in-distribution validation accuracy and is **never cited as operational test accuracy**.
  - Final Independent Blind Test (1,800 images, 600/class from `test-00000.parquet`):
    - **Policy A (Standard Argmax):** **75.94% accuracy** ($1,367 / 1,800$ correct), Macro-F1 **0.7577**, Wilson 95% CI `[73.92%, 77.86%]`, Real recall 67.17%, AI recall 86.00%, Manipulated recall 74.67%, Real FPR 32.83%.
    - **Policy B (Calibrated Decision Policy, $T = 1.0988$, $\boldsymbol{\tau} = [0.62, 1.00, 0.95]$):** **75.72% accuracy** ($1,363 / 1,800$ correct), Macro-F1 **0.7565**, Wilson 95% CI `[73.69%, 77.65%]`, Real recall 73.17% (+6.00%), Real FPR 26.83% (**-6.00% absolute reduction in Real False Positives**), AI recall 84.50%, Manipulated recall 69.50%.
* **The Generalization Gap:** The report details the **14.06% generalization deficit** (90.00% dev-val $\rightarrow$ 75.94% test) as an empirical out-of-distribution (OOD) shift across unseen generators, establishing scientific transparency.

### 2.3 Video Detection Pipeline Independence
* **Video Model Architecture:** Decoupled two-stage framework: frozen `EfficientNet-B0` (4,007,548 params) + 2-layer stacked unidirectional GRU (1,575,936 params) + linear classification head (771 params), totaling **5,584,255 parameters** (1,576,707 trained checkpoint weights in `best_video_temporal.pth`, SHA-256: `335287...`).
* **Video Performance:** On the canonical 300-video test partition (`video/test-00001.parquet`), achieves **92.00% accuracy** ($276 / 300$ correct), **91.94% Macro-F1**, **0.8803 MCC**, and **0.9818 ROC-AUC** at $T = 1.0$.
* **Modality Independence:** Video metrics are documented independently from static image evaluations, noting the strong forensic advantage of temporal cross-frame artifact modeling.

### 2.4 Complete Dataset Accounting & Explanation of the 9,360 Total
The audit investigated the origin and scope of reported dataset counts across the repository:
1. **Core Evaluated Assets Inventory (9,360 Assets):**
   - Production Image Train: 3,000 images (`image/train-00000.parquet`)
   - Production Image Val: 450 images (`image/train-00000.parquet`)
   - Production Image Canonical Test: 450 images (`image/test-00000.parquet`)
   - Production Image Extended Benchmark: 3,000 images (`image/test-00001.parquet`)
   - Final Independent Research Test Vault: 1,800 images (`image/test-00000.parquet`)
   - Video Train: 300 videos (`video/train-00000.parquet`)
   - Video Val: 60 videos (`video/train-00000.parquet`)
   - Video Canonical Test: 300 videos (`video/test-00001.parquet`)
   - **Arithmetic Sum:** $3,000 + 450 + 450 + 3,000 + 1,800 + 300 + 60 + 300 = \mathbf{9,360}$ assets (3,120 per class: Real, AI-generated, Manipulated).
2. **Broader Multi-Phase Research Partitions:**
   - E1 Expanded Training Set: 10,800 images (`train_manifest_10800.csv`, which subsumes the 3,000 initial training set plus 7,800 additional images).
   - E1 Expanded Validation Set: 900 images (`val_manifest_900.csv`, 300/class, disjoint from all other splits).
   - Post-Training Calibration Set: 600 images (`dev_cal_600.csv`, 200/class, disjoint from all other splits).
3. **Repository-Wide Unique Tracking:** Exactly **16,800 unique image records** and **660 video records** (**17,460 total assets**) are tracked across eight manifest files. Screening confirmed that the Phase 5 reserved 1,800-image test vault maintains **zero overlap** against all 16,500 historical development records.

### 2.5 Correction of Parameter Tensor Keys vs. Layers
* **Identified Defect:** An earlier draft colloquially described the checkpoint as a "156-layer state dictionary architecture".
* **Technical Correction:** Corrected to **"156-key parameter tensor structure (156 PyTorch state_dict parameter keys representing all weights, biases, and normalization tensors across the 12 Transformer blocks, patch embeddings, and classification head)"** in Section 6.3, Section 9.9, and Table 9.7. ViT-B/16 contains 12 transformer encoder blocks, not 156 layers.

### 2.6 Correction of Software Testing vs. "Bug-Free" Formulation
* **Identified Defect:** An earlier draft stated that "A 100% test pass rate confirms zero software bugs".
* **Theoretical Correction:** Aligned with Edsger W. Dijkstra's foundational testing dictum (*"Program testing can be used to show the presence of bugs, but never to show their absence"*). Section 8.9 was revised to state that 100% test pass rate proves that all 245 implemented test cases executed without failure under tested scenarios, establishing high implementation verification without claiming theoretical bug-free completeness.

---

## 3. Structural, Typographical & Table Inventory Audit

### 3.1 Recount of Numbered Tables
A manual and automated audit of the report confirms exactly **15 numbered tables** distributed across the technical chapters:

| Table No. | Authoritative Table Title | Associated Chapter | Verification Status |
|:---:|:---|:---:|:---:|
| **Table 2.1** | Comparative Summary of Literature Survey | Chapter 2 | **VERIFIED** |
| **Table 3.1** | Hardware Requirements Specification (Development vs Deployment) | Chapter 3 | **VERIFIED** |
| **Table 3.2** | Software Environment Specifications (Active Environment Audit) | Chapter 3 | **VERIFIED** |
| **Table 4.1** | OmniFake-SET Dataset Partitioning and Stratification | Chapter 4 | **VERIFIED** |
| **Table 4.2** | FalsifyX Three-Class Forensic Mapping | Chapter 4 | **VERIFIED** |
| **Table 8.1** | Unit Test Specifications and Verification | Chapter 8 | **VERIFIED** |
| **Table 8.2** | Integration Test Scenarios | Chapter 8 | **VERIFIED** |
| **Table 8.3** | Automated Regression Test Suite Execution Audit (Phase 31: 245 Tests) | Chapter 8 | **VERIFIED** |
| **Table 9.1** | Production Image Classifier Performance Metrics (Canonical 450-Image Test Set) | Chapter 9 | **VERIFIED** |
| **Table 9.2** | Production Image Model Confusion Matrix (Canonical 450-Image Test Set) | Chapter 9 | **VERIFIED** |
| **Table 9.3** | Final Independent Image Model Performance: Policy A vs. Policy B (1,800-Image Reserved Shard) | Chapter 9 | **VERIFIED** |
| **Table 9.4** | Final Independent Image Model Confusion Matrices: Policy A and Policy B (1,800-Image Reserved Shard) | Chapter 9 | **VERIFIED** |
| **Table 9.5** | Video Classifier Performance Metrics (Canonical 300-Video Test Set) | Chapter 9 | **VERIFIED** |
| **Table 9.6** | Video Model Confusion Matrix (Canonical 300-Video Test Set) | Chapter 9 | **VERIFIED** |
| **Table 9.7** | Production Checkpoint vs. Research Evaluation Checkpoint Comparison Matrix | Chapter 9 | **VERIFIED** |

*(Note: In Microsoft Word COM automation, `doc.Tables.Count` returns 18 because it additionally enumerates the 3-cell Certificate Signatures table, the 14-row List of Figures table, and the 16-row List of Tables table).*

### 3.2 Recount of Numbered Figures & Deduplication
The visual asset suite contains exactly **13 unique numbered visual figures** plus **1 institutional emblem** on the front cover. An earlier draft mistakenly re-embedded Figure 4.1 in Chapter 6 as "Figure 6.6"; this duplicate was cleanly removed:

| Figure No. | Authoritative Figure Title | Repository Source File | Type |
|:---:|:---|:---|:---:|
| *(Cover)* | NIE Institutional Crest | `reports/reference/nie_emblem.jpg` | Emblem |
| **Figure 4.1** | OmniFake-SET Ingestion, Stratified Splitting, and Feature Workflow | `reports/evidence/phase34/diagrams/06_dataset_workflow.png` | Architecture Diagram |
| **Figure 6.1** | Three-Tier Enterprise System Architecture | `reports/evidence/phase34/diagrams/01_system_architecture.png` | System Diagram |
| **Figure 6.2** | End-to-End Image Detection Pipeline | `reports/evidence/phase34/diagrams/02_image_detection_pipeline.png` | Pipeline Diagram |
| **Figure 6.3** | End-to-End Video Temporal Detection Pipeline | `reports/evidence/phase34/diagrams/03_video_detection_pipeline.png` | Pipeline Diagram |
| **Figure 6.4** | Vision Transformer (ViT-B/16) Architecture & Fine-Tuned Layers | `reports/evidence/phase34/diagrams/04_vit_b16_architecture.png` | Layer Topology |
| **Figure 6.5** | EfficientNet-B0 + 2-Layer Unidirectional GRU Video Architecture | `reports/evidence/phase34/diagrams/05_efficientnet_gru_architecture.png` | Layer Topology |
| **Figure 10.1** | FalsifyX Public Landing Page (`/landing`) | `reports/evidence/phase34/screenshots/01_landing_page.png` | Desktop Screenshot |
| **Figure 10.2** | Live Image Forensic Prediction Modal (`/dashboard`) | `reports/evidence/phase34/screenshots/02_image_detection_result.png` | Desktop Screenshot |
| **Figure 10.3** | Video Upload & Temporal Inference Progress Indicator | `reports/evidence/phase34/screenshots/03_video_upload_progress.png` | Desktop Screenshot |
| **Figure 10.4** | Live Video Forensic Prediction Modal (`/dashboard`) | `reports/evidence/phase34/screenshots/04_video_detection_result.png` | Desktop Screenshot |
| **Figure 10.5** | Authenticated User Detection History & Audit Trail (`/history`) | `reports/evidence/phase34/screenshots/05_detection_history.png` | Desktop Screenshot |
| **Figure 10.6** | Client-Side Input Validation Toast Notification | `reports/evidence/phase34/screenshots/06_invalid_upload_error.png` | Desktop Screenshot |
| **Figure 10.7** | Forensic Laboratory Light Theme vs. Dark Theme Comparison | `reports/evidence/phase34/screenshots/07_theme_comparison.png` | Desktop Screenshot |

All screenshot captions in Chapter 10 strictly match the genuine visual contents rendered in the screenshots.

---

## 4. Institutional Formatting & Layout Compliance

The document complies with all formatting guidelines established by The National Institute of Engineering (NIE), Mysuru, and VTU Belagavi:

1. **Page Numbering Architecture:**
   - **Section 1 (Pages 1–2):** Title Page (double-line border) and Certificate (unbordered) with no headers, footers, or page numbers.
   - **Section 2 (Pages 3–10):** Acknowledgement, Declaration, Abstract, Table of Contents, List of Figures, List of Tables formatted with lowercase Roman numerals (`i` to `viii`, centered at bottom).
   - **Section 3 (Pages 11–73):** Chapters 1 through 11 and References formatted with Arabic numerals (`1` to `63`, right-aligned footer; running header with italicized project title, right-aligned).
2. **Typography & Margins:**
   - Font: Times New Roman throughout.
   - Body Text: 12 pt, 1.5 line spacing, Justified alignment, 6 pt space after.
   - Chapter Headings (Heading 1): 15 pt Bold, Centered, 14 pt space before, 18 pt space after.
   - Section Headings (Heading 2): 13 pt Bold, Left-aligned, 10 pt space before, 4 pt space after.
   - Page Margins: Top = 1.0 inch, Bottom = 1.0 inch, Left = 1.25 inches (binding margin), Right = 1.0 inch.
3. **References Style:** Standard IEEE/APA academic citations [1] through [8] representing foundational peer-reviewed literature.

---

## 5. Unverified Information, Assumptions & Operational Boundaries

To maintain academic rigor during final examination and viva defense, the following operational boundaries are explicitly acknowledged in the report:

1. **Source-Level Deduplication Boundary:** While 100% record-level disjointness is cryptographically verified (0 overlapping sample IDs across all manifests), underlying generative model prompts or base photographic subjects from the upstream OmniFake-SET benchmark cannot be proven mutually exclusive.
2. **Real-World In-the-Wild Generalization:** Evaluated metrics reflect experimental subsets of OmniFake-SET; extreme social media re-compression, aggressive transcoding, or adversarial noise injection in the wild may degrade accuracy.
3. **Hardware Latency Bound:** All inference pipelines execute purely on local CPU hardware without GPU acceleration. Static image analysis completes in ~1.2s; 16-frame video analysis requires 4.0–6.0s.
4. **Academic Research Scope:** FalsifyX is an educational prototype. Model predictions are statistical machine learning approximations and do not constitute certified legal forensic evidence.

---

## 6. Verification Sign-Off

* **Technical Verification:** 100% Passed.
* **Document Compilation:** 73 Pages, 0 Word Automation Errors.
* **Deliverables Generated:**
  - `reports/FalsifyX_MCA_Project_Report_Submission_Ready.pdf` (SHA-256 verified)
  - `reports/FalsifyX_MCA_Project_Report_Submission_Ready.docx` (SHA-256 verified)
  - `reports/FalsifyX_Final_Report_QA_Summary.md` (Authoritative Audit Record)

**Conclusion:** The FalsifyX MCA Project Report is complete, technically verified, and ready for official academic submission.
