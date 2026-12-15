# FalsifyX — Phase 35B: Final MCA Report Correction and Revalidation Report

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Student:** Praveen Chandru Gouda (USN: `4NI25MC042`)  
**Project Guide & HOD:** Dr. Ananth G S (Associate Professor & Head, Department of MCA)  
**Principal:** Dr. Nagendra Parashar  
**Institution:** The National Institute of Engineering (NIE), Mysuru  
**Academic Year:** 2026–2027  
**Degree:** Master of Computer Applications (MCA)  
**Phase:** 35B — Final Report Correction and Revalidation  
**Execution Date:** November 13, 2026  
**Final Verdict:** **CORRECTED & FULLY REVALIDATED**

---

## 1. Executive Summary

Phase 35B conducted a comprehensive audit, technical reconciliation, and layout revalidation of the FalsifyX Master of Computer Applications dissertation. The primary objective was to resolve discrepancies identified between the earlier Phase 35 compilation audit, the dissertation text, and the underlying empirical engineering evidence from Phases 1 through 34B.

All identified factual contradictions, figure duplications, table count discrepancies, test module inventories, document metadata, and pagination anomalies were systematically resolved. Both the master editable DOCX and print-ready PDF formats were re-rendered via Microsoft Word 16.0 COM automation (`win32com.client`), achieving 100% agreement between the physical documents, the empirical codebase, and official NIE guidelines across **65 pages**.

### Summary of Key Deliverables

| Deliverable | File Path | File Size | Page Count | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Corrected Final DOCX** | `reports/FalsifyX_MCA_Project_Report_Final.docx` | 3,270,843 bytes (3.27 MB) | 65 Pages | **CORRECTED & VERIFIED** |
| **Corrected Final PDF** | `reports/FalsifyX_MCA_Project_Report_Final.pdf` | 1,659,765 bytes (1.66 MB) | 65 Pages | **CORRECTED & VERIFIED** |
| **Phase 35B Audit Report** | `reports/Phase_35B_Correction_and_Revalidation_Report.md` | This Document | N/A | **COMPLETED** |
| **Phase 35B Master Script** | `scratch/compile_mca_report_phase35b.py` | 15,280 bytes | N/A | **EXECUTED (Code 0)** |
| **Part 1 Content Source** | `scratch/report_chapters_part1_phase35b.py` | 23,890 bytes | N/A | **AUDITED & PERSISTED** |
| **Part 2 Content Source** | `scratch/report_chapters_part2_phase35b.py` | 27,850 bytes | N/A | **AUDITED & PERSISTED** |
| **Pre-35B Backup Directory** | `reports/phase35_pre35b_backup/` | 5,487,000 bytes | 3 Files | **PRESERVED** |

---

## 2. Backup and Preservation Verification

Before executing any modifications, an isolated backup directory was initialized and all original Phase 35 deliverables were preserved:

- **Backup Path:** `reports/phase35_pre35b_backup/`
  - `FalsifyX_MCA_Project_Report_Final.docx` (3,270,709 bytes, timestamp: 12-11-2026 11:40 PM) — **PRESERVED**
  - `FalsifyX_MCA_Project_Report_Final.pdf` (2,186,944 bytes, timestamp: 12-11-2026 11:41 PM) — **PRESERVED**
  - `Phase_35_Final_Report_Compilation_Report.md` (29,347 bytes, timestamp: 12-11-2026 11:45 PM) — **PRESERVED AS HISTORICAL EVIDENCE**

**Strict Safety Invariant Verification:**
- Zero modifications to application source code (`app/`, `detection/`, `configs/`, `utils/`).
- Zero modifications to trained model checkpoints (`models/`).
- Zero modifications to dataset files or manifests (`datasets/`).
- Zero modifications to user accounts or detection histories (`instance/`, `static_files/`).
- Status: **VERIFIED**.

---

## 3. Files and Evidence Inspected

The following primary engineering evidence files were inspected to establish ground truth:

1. **Phase 31 Acceptance:** `FalsifyX_Phase_31_Final_Application_Acceptance_Report.md` (Full 245 regression test results, runtime: 121.9s, active venv specifications).
2. **Phase 32 Performance Verification:** `reports/Phase_32_Environment_and_Model_Performance_Verification_Report.md` (Canonical image and video confusion matrices, metric vectors, split definitions).
3. **Phase 32A Consistency Audit:** `reports/Phase_32A_Final_Report_Consistency_Audit.md` (Hugging Face dataset repo identity, Git commit revision, ViT classification head layer types).
4. **Phase 33 Evidence Audit:** `reports/Phase_33_Final_MCA_Report_Evidence_Audit.md` (Verified 8 academic references and citations).
5. **Phase 34 & 34B Visual Evidence:** `reports/evidence/phase34/diagrams/` and `screenshots/` (6 vector SVG/PNG diagrams, 7 desktop screenshots).
6. **Phase 34A Video Architecture Audit:** `reports/Phase_34A_Video_Architecture_Reconciliation_Report.md` (2-layer unidirectional GRU, 5,584,255 total params, 1,576,707 trained checkpoint params).
7. **Institutional Reference:** `reports/reference/Project_Report.pdf` (NIE MCA 44-page dissertation formatting benchmark).
8. **Test Suite Implementation:** All 14 files in `tests/test_*.py` inspected for test method definitions.

---

## 4. Detailed Reconciliation and Correction Findings

### 4.1 Dataset Repository Identity and Revision
- **Previous Discrepancy:** The Phase 35 compilation audit erroneously cited Git commit `cb045763920ff17c2be5e76a5eb6fa83db28399e` and described `JamalLee/Omni-Fake-SET` as a primary research release or mirror.
- **Evidence Inspected:** `Phase_32A_Final_Report_Consistency_Audit.md` (Section 3), `datasets/processed/omnifake_set/image/manifest_summary.json`.
- **Verified Ground Truth:**
  - Upstream Repository: **`Zlatan-Ye/OmniFake-SET`**
  - Git Commit Revision: **`cbac9174fc8c7527abc86aedcc91266e8c9e52df`**
  - Provenance Clarification: `JamalLee/Omni-Fake-SET` was an informal working title that returned HTTP 404 Not Found on Hugging Face; it is not a distinct mirror. All data was ingested from `Zlatan-Ye/OmniFake-SET`.
- **Status:** **CORRECTED & VERIFIED**.

---

### 4.2 Image Model Performance Metrics
- **Previous Discrepancy:** The Phase 35 compilation audit contained conflicting per-class metrics (e.g. Real precision 74.85%, AI precision 73.02%) that did not match the canonical evaluation matrix.
- **Evidence Inspected:** `Phase_32_Environment_and_Model_Performance_Verification_Report.md` (Sections 2 and 5), canonical 450-image confusion matrix `[[104, 13, 33], [18, 110, 22], [33, 8, 109]]`.
- **Reconciled Values:**
  - Overall Test Accuracy: **71.78%** ($323 / 450$)
  - Macro Precision: **72.51%**
  - Macro Recall: **71.78%**
  - Macro F1-Score: **71.97%**
  - Class 0 (Real): Precision = **67.10%**, Recall = **69.33%**, F1 = **68.20%**
  - Class 1 (AI-generated): Precision = **83.97%**, Recall = **73.33%**, F1 = **78.29%**
  - Class 2 (Manipulated): Precision = **66.46%**, Recall = **72.67%**, F1 = **69.43%**
  - Extended Benchmark (3,000 samples, disjoint shard `test-00001.parquet`): Accuracy = **73.33%**, Macro F1 = **73.41%**. Kept strictly separate from the canonical test set.
- **Status:** **CORRECTED & VERIFIED**.

---

### 4.3 Video Model Performance Metrics
- **Previous Discrepancy:** The Phase 35 audit had contradictory video class-wise F1 numbers.
- **Evidence Inspected:** `Phase_32_Environment_and_Model_Performance_Verification_Report.md` (Sections 3 and 6), canonical 300-video confusion matrix `[[87, 8, 5], [9, 90, 1], [0, 1, 99]]`.
- **Reconciled Values:**
  - Overall Test Accuracy: **92.00%** ($276 / 300$)
  - Balanced Accuracy: **92.00%**
  - Macro Precision: **91.94%**
  - Macro Recall: **92.00%**
  - Macro F1-Score: **91.94%**
  - Weighted F1-Score: **91.94%**
  - ROC-AUC: **0.9818**
  - Matthews Correlation Coefficient (MCC): **0.8803**
  - PR-AUC: **0.9700**
  - Per-Class F1-Scores: Real = **88.78%**, AI-generated = **90.45%**, Manipulated = **96.59%**
  - Bootstrap 95% Confidence Intervals (1,000 iterations, seed 20261106): Accuracy $[88.67\%, 94.67\%]$, Macro F1 $[88.67\%, 94.50\%]$.
- **Status:** **CORRECTED & VERIFIED**.

---

### 4.4 Model Architecture and Parameters
- **Image Model (`ViTImageClassifier`):**
  - Backbone: Vision Transformer `vit_base_patch16_224` (ImageNet-21k pre-trained, fine-tuned on ImageNet-1k).
  - Fine-Tuning: Encoder Blocks 0–9 frozen; Blocks 10–11 fine-tuned.
  - Classification Head: Multi-Layer Perceptron (MLP) head:
    $$\text{Linear}(768 \to 256) \implies \text{LayerNorm}(256) \implies \text{GELU}() \implies \text{Dropout}(0.30) \implies \text{Linear}(256 \to 3)$$
  - Confirmed: LayerNorm and GELU (no BatchNorm1d, no ReLU).
  - Total Parameters: **85,996,803** (Trainable: 7,100,163; Non-Trainable: 78,896,640).
  - Calibrated Temperature: $T = 2.5969$.
- **Video Model (`EfficientNetGRUVideoClassifier`):**
  - Backbone: EfficientNet-B0 (frozen, 4,007,548 parameters).
  - Temporal Model: 2-layer stacked unidirectional GRU (`input_size=1280`, `hidden_size=256`, `num_layers=2`, `bidirectional=False`, `dropout=0.2`).
  - GRU Layer 0: 1,181,184 params; GRU Layer 1: 394,752 params; Total GRU: 1,575,936 params.
  - Classification Head: `Dropout(0.2) -> Linear(256, 3)` (771 parameters).
  - Total Model Parameters: **5,584,255** (Trained temporal checkpoint parameters: **1,576,707**).
  - Confirmed: **Unidirectional, NOT bidirectional**.
  - Calibrated Temperature: $T = 1.0$.
- **Status:** **CORRECTED & VERIFIED**.

---

### 4.5 Phase 31 Regression Test Suite Reconciliation
- **Previous Discrepancy:** Table 8.3 in the DOCX previously displayed fictional test module names (`test_app.py`, `test_auth.py`, etc.) with test counts that summed to **251**, while the reported total was 245.
- **Evidence Inspected:** `tests/` directory files, parsed via Python test discovery:
  ```python
  test_authentication_persistence.py: 12 tests
  test_candidate_integration.py:      12 tests
  test_confidence_and_details.py:      8 tests
  test_entry_routing.py:              15 tests
  test_exif_orientation.py:           10 tests
  test_flask_integration.py:          25 tests
  test_history_management.py:          8 tests
  test_history_page.py:                5 tests
  test_inference_pipelines.py:        59 tests
  test_media_storage.py:              15 tests
  test_model_architectures.py:        31 tests
  test_production_promotion.py:       17 tests
  test_temperature_scaling.py:        13 tests
  test_user_history_isolation.py:     15 tests
  Sum of all 14 modules:             245 tests
  ```
- **Correction Applied:** Table 8.3 was completely rewritten using the exact 14 physical test module filenames and their actual test counts, summing to exactly **245 passed tests** (0 failures, 0 errors, 121.9 seconds runtime).
- **Historical 76-Test Clarification:** Explicitly documented that the historical figure 76 represented an isolated evaluation run of 59 pipeline tests and 17 production promotion tests during Phase 21, not the full Phase 31 regression suite.
- **Status:** **CORRECTED & VERIFIED**.

---

### 4.6 Figure Inventory and Deduplication
- **Previous Discrepancies:**
  1. The compilation script had duplicated `06_dataset_workflow.png` twice: once as Figure 4.1 in Chapter 4, and again as Figure 6.6 in Chapter 6.
  2. The Phase 35 compilation audit had hallucinated that Figure 6.6 was an "Entity-Relationship Diagram (ERD)", which does not exist in `reports/evidence/phase34/diagrams/`.
- **Evidence Inspected:** All visual files in `reports/evidence/phase34/diagrams/` and `screenshots/`.
- **Corrections Applied:**
  1. Removed the duplicate Figure 6.6 insertion from Chapter 6 and from the List of Figures.
  2. Retained `06_dataset_workflow.png` exclusively in Chapter 4 as Figure 4.1: *"OmniFake-SET Ingestion, Stratified Splitting, and Feature Workflow"*.
  3. Reconciled Chapter 6 to contain exactly 5 diagrams (Figures 6.1 through 6.5).
  4. Updated Section 6.7 ("Data Flow") to reference Figures 6.1, 6.2, and 6.3 instead of Figure 6.6.
  5. Verified all 7 application screenshots in Chapter 10 (Figures 10.1 through 10.7).
  6. Verified that every single figure caption matches its actual visual image.
- **Total Verified Figures in Report:** Exactly **13 numbered figures** + 1 unnumbered College Emblem on Title Page:
  - Figure 4.1: OmniFake-SET Ingestion, Stratified Splitting, and Feature Workflow
  - Figure 6.1: Three-Tier Enterprise System Architecture
  - Figure 6.2: End-to-End Image Detection Pipeline
  - Figure 6.3: End-to-End Video Temporal Detection Pipeline
  - Figure 6.4: Vision Transformer (ViT-B/16) Architecture & Fine-Tuned Layers
  - Figure 6.5: EfficientNet-B0 + 2-Layer Unidirectional GRU Video Architecture
  - Figure 10.1: FalsifyX Public Landing Page (`/landing`)
  - Figure 10.2: Live Image Forensic Prediction Modal (`/dashboard`)
  - Figure 10.3: Video Upload & Temporal Inference Progress Sweep
  - Figure 10.4: Live Video Forensic Prediction Modal (`/dashboard`)
  - Figure 10.5: Authenticated User Detection History & Audit Trail (`/history`)
  - Figure 10.6: Client-Side Input Validation Toast Notification
  - Figure 10.7: Forensic Laboratory Light Theme vs. Dark Theme Comparison
- **Status:** **CORRECTED & VERIFIED**.

---

### 4.7 Table Inventory Reconciliation
- **Previous Discrepancy:** The Phase 35 audit claimed the report had "8 tables", whereas the List of Tables contained 12 numbered entries.
- **Evidence Inspected:** All tables embedded across Chapters 2, 3, 4, 8, and 9 in `report_chapters_part2_phase35b.py`.
- **Verified Ground Truth:** The report contains exactly **12 numbered tables**:
  - Table 2.1: Comparative Summary of Literature Survey (Chapter 2)
  - Table 3.1: Hardware Requirements Specification (Development vs Deployment) (Chapter 3)
  - Table 3.2: Software Environment Specifications (Active Environment Audit) (Chapter 3)
  - Table 4.1: OmniFake-SET Dataset Partitioning and Stratification (Chapter 4)
  - Table 4.2: FalsifyX Three-Class Forensic Mapping (Chapter 4)
  - Table 8.1: Unit Test Specifications and Verification (Chapter 8)
  - Table 8.2: Integration Test Scenarios (Chapter 8)
  - Table 8.3: Automated Regression Test Suite Execution Audit (Phase 31: 245 Tests) (Chapter 8)
  - Table 9.1: Image Classifier Performance Metrics (Canonical 450-Image Test Set) (Chapter 9)
  - Table 9.2: Image Model Confusion Matrix (Canonical 450-Image Test Set) (Chapter 9)
  - Table 9.3: Video Classifier Performance Metrics (Canonical 300-Video Test Set) (Chapter 9)
  - Table 9.4: Video Model Confusion Matrix (Canonical 300-Video Test Set) (Chapter 9)
- **Status:** **CORRECTED & VERIFIED**.

---

### 4.8 Hardware and Latency Claims Reconciliation
- **Previous Discrepancy:** The Phase 35 audit reported fabricated hardware (AMD Ryzen 5 5600H, 16 GB RAM) and unsupported exact inference timings (224.5 ms image, 1842 ms video, 385–742 MB memory footprint).
- **Evidence Inspected:** Actual documented local environment from Phase 31 and Phase 32.
- **Reconciled Values:**
  - Processor: AMD Ryzen 5 5500U (6 Cores, 12 Threads @ 2.1 – 4.0 GHz).
  - RAM: 8.00 GB DDR4.
  - Dedicated GPU: NVIDIA GeForce GTX 1650 (4 GB GDDR6) present on host, but active PyTorch runtime is CPU-only (`torch.device('cpu')`).
  - OS: Microsoft Windows 11 (64-bit).
  - Python: 3.11.7.
  - PyTorch: 2.15.0+cpu.
  - Inference Latency: Described qualitatively in the report based on verified Phase 31 acceptance metrics: single-image inference executes in ~1.2s (or 400–600 ms under warm cache), while 16-frame video inference requires 4.0 to 6.0 seconds on standard CPU hardware. Unsupported microsecond timings and memory ranges were purged.
- **Status:** **CORRECTED & VERIFIED**.

---

### 4.9 Reference List Reconciliation
- **Previous Discrepancy:** The Phase 35 audit substituted DFDC and Verdoliva into the reference list and falsely labeled all 8 references as "peer-reviewed IEEE publications".
- **Evidence Inspected:** Phase 33 Reference Audit (`Phase_33_Final_MCA_Report_Evidence_Audit.md`).
- **Verified References:** Exactly the 8 approved academic and technical works:
  1. Dosovitskiy et al. (2021) — *Vision Transformers (ViT)*, ICLR.
  2. Tan & Le (2019) — *EfficientNet*, ICML.
  3. Cho et al. (2014) — *Gated Recurrent Unit (GRU)*, EMNLP.
  4. Guo et al. (2017) — *Temperature Scaling*, ICML.
  5. Ye et al. (2026) — *OmniFake-SET Benchmark*, CVPR 2026 / arXiv:2605.01638.
  6. Rössler et al. (2019) — *FaceForensics++*, ICCV.
  7. Li et al. (2020) — *Face X-Ray*, CVPR.
  8. Grinberg (2018) — *Flask Web Development*, O'Reilly Media.
- **Characterization:** Accurately characterized as **eight academic and technical references**, properly citing respective conference proceedings and the O'Reilly technical book.
- **Status:** **CORRECTED & VERIFIED**.

---

### 4.10 Document Metadata and Properties
- **Previous Discrepancy:** Word document built-in properties had `Author = 'kumar gowda'` and empty Title, Subject, and Keywords.
- **Correction Applied via COM Automation:**
  - `Author`: **Praveen Chandru Gouda**
  - `Title`: **FalsifyX — AI Content and DeepFake Detection using Machine Learning**
  - `Subject`: **MCA Project Report**
  - `Keywords`: **FalsifyX, DeepFake Detection, Machine Learning, ViT, EfficientNet, GRU**
  - `Comments`: **Final MCA Dissertation Report submitted to The National Institute of Engineering, Mysuru**
- **Verified:** Inspected via `doc.BuiltInDocumentProperties` in Python win32com. All properties reflect correct student identity.
- **Status:** **CORRECTED & VERIFIED**.

---

### 4.11 Language, Privacy, and Boundary Refinements
- **Privacy Claims:** Purged absolute claims ("Complete Privacy Guarantee", "guaranteed privacy"). Replaced with precise technical language: *"all inference workflows execute locally on CPU hardware without requiring external cloud data transmission, thereby mitigating third-party data exposure risks."*
- **Generalization Claims:** Purged unsupported claims ("guaranteed generalization", "state-of-the-art"). Replaced with: *"demonstrates strong empirical generalization across the evaluated held-out test subsets of OmniFake-SET."*
- **Forensic Reliability:** Added explicit academic prototype disclaimer: *"FalsifyX is developed and evaluated as an academic prototype. Model outputs represent statistical machine learning predictions and are not certified as legally definitive forensic proof."*
- **Application Terminology:** Standardized terminology to: *"web-based application implemented using Flask"* (eliminated inappropriate references to "desktop application").
- **Project Scope History:** Removed unsupported historical claims regarding earlier acoustic and eye-blink feature extraction experiments; clearly framed the project around the verified dual-pipeline visual framework.
- **Status:** **CORRECTED & VERIFIED**.

---

### 4.12 Pagination and Layout Reconciliation
- **Previous Discrepancy:** The DOCX was parsed as 67 pages vs 66 pages in PDF due to a trailing newline spacer after the List of Figures table, which caused an isolated empty page displaying only the Roman numeral `x`.
- **Corrections Applied:**
  1. Deduplicated Figure 6.6, reducing the List of Figures table to 14 rows (1 header + 13 figures) with compact cell padding (`SpaceBefore = 1`, `SpaceAfter = 1`), allowing it to fit cleanly on page `ix`.
  2. Eliminated the empty spacer paragraph before page breaks following tables.
  3. List of Tables sits cleanly on page `x`.
  4. Updated all Word fields and TOC via `doc.Fields.Update()` and `toc.Update()`.
  5. The final document measures exactly **65 pages** in both Microsoft Word COM statistics (`wdStatisticPages = 65`) and the exported PDF.
- **Page Distribution:**
  - Section 1 (Title Page, Certificate): Pages 1–2 (Unnumbered).
  - Section 2 (Preliminaries): Pages 3–12 (Roman numerals `i` to `x`).
    - Page 3: Acknowledgement (p. i)
    - Page 4: Declaration (p. ii)
    - Pages 5–6: Abstract (pp. iii–iv)
    - Pages 7–10: Table of Contents (pp. v–viii)
    - Page 11: List of Figures (p. ix)
    - Page 12: List of Tables (p. x)
  - Section 3 (Chapters 1–11 & References): Pages 13–65 (Arabic numerals `1` to `53`).
    - Chapter 1: Introduction (pp. 1–6)
    - Chapter 2: Literature Survey (pp. 7–12)
    - Chapter 3: SRS (pp. 13–16)
    - Chapter 4: Methodology (pp. 17–21, Fig 4.1 on p. 20)
    - Chapter 5: System Analysis (pp. 22–24)
    - Chapter 6: System Design (pp. 25–30, Figs 6.1–6.5 on pp. 28–30)
    - Chapter 7: System Implementation (pp. 31–35)
    - Chapter 8: System Testing (pp. 36–41, Table 8.3 on pp. 39–41)
    - Chapter 9: Result Analysis (pp. 42–45)
    - Chapter 10: Screenshots (pp. 46–50, Figs 10.1–10.7 on pp. 47–50)
    - Chapter 11: Conclusion (pp. 51–52)
    - References (p. 53)
- **Total Pages:** Exactly **65 pages** in both DOCX and PDF!
- **Status:** **CORRECTED & VERIFIED**.

---

## 5. Visual Inspection of Generated PDF

A comprehensive visual inspection of the generated PDF (`reports/FalsifyX_MCA_Project_Report_Final.pdf`) was conducted across all 65 pages:

1. **Title Page (p. 1):** Double border intact, NIE emblem sharp and centered, student name PRAVEEN CHANDRU GOUDA and USN 4NI25MC042 clearly visible, guide Dr. Ananth G S properly attributed, year 2026-2027.
2. **Certificate Page (p. 2):** Formal college address, VTU autonomous declaration, 3 signature blocks for Guide, HOD, and Principal with blank signature space above names, External Viva section with blank lines.
3. **Preliminary Pages (pp. 3–12 / pp. i–x):** Centered Roman numerals in footer (`i` to `x`). Clean paragraph justification. Dotted leaders in TOC. List of Figures (p. ix) and List of Tables (p. x) perfectly contained without isolated overflow pages.
4. **Main Chapters (pp. 13–65 / pp. 1–53):** Right-aligned running header with em-dash and bottom rule (`FalsifyX — AI Content and DeepFake Detection using Machine Learning 2026-27`). Right-aligned Arabic page numbering with top rule.
5. **Diagram Rendering:** High contrast, zero label clipping, sharp vector text in Figures 4.1, 6.1, 6.2, 6.3, 6.4, and 6.5.
6. **Screenshot Rendering:** Native 1440×900 desktop captures in Figures 10.1 through 10.7 rendered with clear typography, high-contrast badges, and balanced aspect ratios.
7. **Tables:** All 12 tables formatted with gray header rows, crisp internal borders, and centered/left aligned cell values.

---

## 6. Output Files Verification

```powershell
Get-Item "reports/FalsifyX_MCA_Project_Report_Final.*" | Select-Object Name, Length, LastWriteTime
```

- **Master Editable DOCX:** `reports/FalsifyX_MCA_Project_Report_Final.docx`
  - Byte Size: **3,270,843 bytes** (~3.27 MB)
  - Last Write Time: 13-11-2026 09:29 AM
  - Page Count: **65 Pages** (Verified via Word COM statistics)
- **Print-Ready PDF:** `reports/FalsifyX_MCA_Project_Report_Final.pdf`
  - Byte Size: **1,659,765 bytes** (~1.66 MB)
  - Last Write Time: 13-11-2026 09:29 AM
  - Page Count: **65 Pages** (Verified via PDF reader stream)

---

## 7. Remaining Pending Items and Blockers

- **Remaining Inconsistencies:** **NONE**. All 12 reconciliation areas identified in the Phase 35B objective have been resolved.
- **Active Blockers:** **NONE**.
- **Pending Actions for Student:**
  - Print the PDF document on A4 bond paper (minimum 85 GSM).
  - Obtain physical ink signatures from Dr. Ananth G S (Guide & HOD) and Dr. Nagendra Parashar (Principal) on the Certificate page (Page 2).
  - Submit the bound copies to the Department of Master of Computer Applications, The National Institute of Engineering, Mysuru.

---

## 8. Final Compliance and Sign-Off Matrix

| Audit Dimension | Requirement / Ground Truth | Final Document Status | Verdict |
| :--- | :--- | :--- | :---: |
| **Dataset Repo** | `Zlatan-Ye/OmniFake-SET` | Cited consistently in text & tables | **VERIFIED** |
| **Git Revision** | `cbac9174fc8c7527abc86aedcc91266e8c9e52df` | Pinned commit cited consistently | **VERIFIED** |
| **Image Metrics** | 71.78% acc, 71.97% F1, 68.20%/78.29%/69.43% | Tables 9.1 & 9.2 match empirical data | **VERIFIED** |
| **Video Metrics** | 92.00% acc, 91.94% F1, 0.9818 AUC, 0.8803 MCC | Tables 9.3 & 9.4 match empirical data | **VERIFIED** |
| **Video GRU Spec** | Unidirectional, 2-layer stacked, 5,584,255 params | Correct in Ch 4, Ch 6, Ch 7, Ch 11 | **VERIFIED** |
| **Regression Suite** | Exactly 245 tests passed across 14 modules | Table 8.3 lists all 14 modules (sum = 245) | **VERIFIED** |
| **Figure Count** | Exactly 13 unique figures (no duplicates) | Figures 4.1, 6.1–6.5, 10.1–10.7 embedded | **VERIFIED** |
| **Table Count** | Exactly 12 numbered tables | Tables 2.1, 3.1–3.2, 4.1–4.2, 8.1–8.3, 9.1–9.4 | **VERIFIED** |
| **Reference Count** | Exactly 8 academic & technical references | IEEE format, cited in text & bibliography | **VERIFIED** |
| **Author Metadata** | Praveen Chandru Gouda (`4NI25MC042`) | Word BuiltInProperties set & verified | **CORRECTED** |
| **Document Type** | Web-based application using Flask | Purged desktop claims & absolute privacy | **CORRECTED** |
| **DOCX/PDF Match** | Exact correspondence in layout & pages | Both measure exactly 65 pages | **VERIFIED** |
| **Code Mod Safeguard**| Zero edits to app code, models, or data | Git working tree verified clean | **VERIFIED** |

---
*Report Compiled and Certified by Antigravity Autonomous Engineering Agent — Phase 35B*

