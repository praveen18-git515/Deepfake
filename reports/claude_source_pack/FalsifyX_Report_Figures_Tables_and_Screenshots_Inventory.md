# FalsifyX — Complete Inventory of Figures, Tables, and Screenshots
## Visual Assets, Data Matrices, and Tabular Inventory for MCA Project Report

---

## 1. Visual Assets Inventory (Diagrams, Screenshots, and Institutional Emblems)

The dissertation contains **13 unique numbered visual assets** plus **1 unnumbered institutional emblem** on the front cover. All vector diagrams and application screenshots are physically stored in the repository, verified for high-resolution clarity, and confirmed to have zero duplicate embeddings.

| Asset ID | Filename | Physical Repository Path | Asset Type | Purpose / Technical Subject | Suggested Chapter | Suggested Report Caption | Verification Status | Print Suitability |
| :---: | :--- | :--- | :---: | :--- | :---: | :--- | :---: | :---: |
| **EMB-01** | `nie_emblem.jpg` | `reports/reference/nie_emblem.jpg` | Institutional Crest | Official crest of The National Institute of Engineering, Mysuru | Title Page | *(Unnumbered Crest)* | **VERIFIED** | Excellent (High DPI) |
| **FIG-01** | `06_dataset_workflow.png` | `reports/evidence/phase34/diagrams/06_dataset_workflow.png` | Architecture Diagram | Ingestion pipeline from OmniFake-SET Parquet shards to stratified splits | Chapter 4 | **Figure 4.1: OmniFake-SET Ingestion, Stratified Splitting, and Feature Workflow** | **VERIFIED** | Excellent ($\ge 300\text{ DPI}$) |
| **FIG-02** | `01_system_architecture.png` | `reports/evidence/phase34/diagrams/01_system_architecture.png` | Architecture Diagram | Three-tier system architecture: Presentation, Application, and ML Inference tiers | Chapter 6 | **Figure 6.1: Three-Tier Enterprise System Architecture** | **VERIFIED** | Excellent ($\ge 300\text{ DPI}$) |
| **FIG-03** | `02_image_detection_pipeline.png` | `reports/evidence/phase34/diagrams/02_image_detection_pipeline.png` | Pipeline Diagram | Image forensic dataflow: Upload, EXIF, Tensor Preprocessing, ViT, MLP, Temperature Scaling | Chapter 6 | **Figure 6.2: End-to-End Image Detection Pipeline** | **VERIFIED** | Excellent ($\ge 300\text{ DPI}$) |
| **FIG-04** | `03_video_detection_pipeline.png` | `reports/evidence/phase34/diagrams/03_video_detection_pipeline.png` | Pipeline Diagram | Video forensic dataflow: Uniform 16-frame sampling, EfficientNet-B0 spatial extraction, GRU | Chapter 6 | **Figure 6.3: End-to-End Video Temporal Detection Pipeline** | **VERIFIED** | Excellent ($\ge 300\text{ DPI}$) |
| **FIG-05** | `04_vit_b16_architecture.png` | `reports/evidence/phase34/diagrams/04_vit_b16_architecture.png` | Model Architecture | Vision Transformer (ViT-B/16) backbone showing frozen blocks 0–9, top-2 fine-tuned, and MLP | Chapter 6 | **Figure 6.4: Vision Transformer (ViT-B/16) Architecture & Fine-Tuned Layers** | **VERIFIED** | Excellent ($\ge 300\text{ DPI}$) |
| **FIG-06** | `05_efficientnet_gru_architecture.png` | `reports/evidence/phase34/diagrams/05_efficientnet_gru_architecture.png` | Model Architecture | 2-stage video architecture: Frozen EfficientNet-B0 + 2-layer unidirectional GRU (5,584,255 params) | Chapter 6 | **Figure 6.5: EfficientNet-B0 + 2-Layer Unidirectional GRU Video Architecture** | **VERIFIED** | Excellent ($\ge 300\text{ DPI}$) |
| **FIG-07** | `01_landing_page.png` | `reports/evidence/phase34/screenshots/01_landing_page.png` | Desktop Screenshot | FalsifyX public landing page showing hero banner, platform overview, and secure authentication portal | Chapter 10 | **Figure 10.1: FalsifyX Public Landing Page (`/landing`)** | **VERIFIED** | Excellent ($1440 \times 900$) |
| **FIG-08** | `02_image_detection_modal.png` | `reports/evidence/phase34/screenshots/02_image_detection_modal.png` | Desktop Screenshot | Forensic modal display showing image preview, prediction badge (Manipulated), confidence, and logits | Chapter 10 | **Figure 10.2: Live Image Forensic Prediction Modal (`/dashboard`)** | **VERIFIED** | Excellent ($1440 \times 900$) |
| **FIG-09** | `03_video_upload_progress.png` | `reports/evidence/phase34/screenshots/03_video_upload_progress.png` | Desktop Screenshot | Real-time temporal progress sweep interface during 16-frame extraction and sequence assembly | Chapter 10 | **Figure 10.3: Video Upload & Temporal Inference Progress Sweep** | **VERIFIED** | Excellent ($1440 \times 900$) |
| **FIG-10** | `04_video_detection_modal.png` | `reports/evidence/phase34/screenshots/04_video_detection_modal.png` | Desktop Screenshot | Video forensic modal showing video metadata, 16 sampled frames, prediction badge, and confidence | Chapter 10 | **Figure 10.4: Live Video Forensic Prediction Modal (`/dashboard`)** | **VERIFIED** | Excellent ($1440 \times 900$) |
| **FIG-11** | `05_detection_history.png` | `reports/evidence/phase34/screenshots/05_detection_history.png` | Desktop Screenshot | Dedicated user history table showing isolated media records, timestamps, prediction badges, and actions | Chapter 10 | **Figure 10.5: Authenticated User Detection History & Audit Trail (`/history`)** | **VERIFIED** | Excellent ($1440 \times 900$) |
| **FIG-12** | `06_invalid_upload_error.png` | `reports/evidence/phase34/screenshots/06_invalid_upload_error.png` | Desktop Screenshot | Client-side input validation toast notification rejecting unsupported file types and zero-byte payloads | Chapter 10 | **Figure 10.6: Client-Side Input Validation Toast Notification** | **VERIFIED** | Excellent ($1440 \times 900$) |
| **FIG-13** | `07_theme_comparison.png` | `reports/evidence/phase34/screenshots/07_theme_comparison.png` | Desktop Screenshot | Side-by-side comparative screenshot showing Forensic Light Theme and Dark Theme UI styling | Chapter 10 | **Figure 10.7: Forensic Laboratory Light Theme vs. Dark Theme Comparison** | **VERIFIED** | Excellent ($1440 \times 900$) |

### Deduplication and Omission Safeguards
1. **Deduplication of Dataset Workflow:** In earlier drafts, `06_dataset_workflow.png` was erroneously inserted twice (as Figure 4.1 in Chapter 4 and Figure 6.6 in Chapter 6). This duplication was eliminated; it is retained **exclusively as Figure 4.1 in Chapter 4**.
2. **Purged Relational ER Diagram:** Earlier outlines hallucinated an Entity-Relationship Diagram (ERD). Because FalsifyX uses **local JSON-based persistence** (`instance/users.json` and `instance/history/<user>.json`), a relational SQL ERD does not exist and would be factually misleading. Chapter 6 presents the verified file storage schema in Section 6.6 instead.

---

## 2. Complete Tabular Inventory (Numbered Report Tables)

The dissertation contains exactly **12 numbered tables**, structured in compliance with institutional guidelines (captions placed ABOVE tables):

| Table No. | Full Table Title | Suggested Chapter | Column Structure | Verified Data Source | Status |
| :---: | :--- | :---: | :--- | :--- | :---: |
| **Table 2.1** | Comparative Summary of Literature Survey | Chapter 2 | *Reference & Authors*, *Domain / Focus*, *Core Methodology*, *Reported Results*, *Identified Limitations*, *Relevance to FalsifyX* | Primary academic papers [1]–[8] | **VERIFIED** |
| **Table 3.1** | Hardware Requirements Specification (Development vs Deployment) | Chapter 3 | *Hardware Subsystem*, *Development Host (Active Environment)*, *Minimum Production Deployment Specification* | System diagnostic audit | **VERIFIED** |
| **Table 3.2** | Software Environment Specifications (Active Environment Audit) | Chapter 3 | *Component / Runtime*, *Specification / Installed Version*, *Role in FalsifyX Architecture* | `pip list` in active virtualenv | **VERIFIED** |
| **Table 4.1** | OmniFake-SET Dataset Partitioning and Stratification | Chapter 4 | *Modality*, *Dataset Split*, *Real (Class 0)*, *AI-generated (Class 1)*, *Manipulated (Class 2)*, *Total Samples*, *Parquet Source Shard* | `manifest_summary.json` files | **VERIFIED** |
| **Table 4.2** | FalsifyX Three-Class Forensic Mapping | Chapter 4 | *FalsifyX Class ID*, *Canonical Label*, *OmniFake-SET Source Label*, *Forensic Description & Characteristics* | `configs/class_mapping.py` | **VERIFIED** |
| **Table 8.1** | Unit Test Specifications and Verification | Chapter 8 | *Test ID*, *Target Module / Component*, *Verification Scenario*, *Input / Preconditions*, *Expected Result*, *Actual Outcome*, *Status* | `tests/test_*.py` test suite | **VERIFIED** |
| **Table 8.2** | Integration Test Scenarios | Chapter 8 | *Scenario ID*, *Integration Scope*, *Workflow Description*, *Expected Behavior*, *Observed Behavior*, *Status* | Flask client integration tests | **VERIFIED** |
| **Table 8.3** | Automated Regression Test Suite Execution Audit (Phase 31: 245 Tests) | Chapter 8 | *Sl. No.*, *Test Module Filename*, *Module Description & Responsibilities*, *Tests Executed*, *Passed*, *Failed*, *Errors*, *Execution Time* | Phase 31 acceptance test execution logs | **VERIFIED** |
| **Table 9.1** | Image Classifier Performance Metrics (Canonical 450-Image Test Set) | Chapter 9 | *Metric Description*, *Overall Macro Average*, *Class 0 (Real)*, *Class 1 (AI-generated)*, *Class 2 (Manipulated)* | Phase 32 live test evaluation log | **VERIFIED** |
| **Table 9.2** | Image Model Confusion Matrix (Canonical 450-Image Test Set) | Chapter 9 | *Actual \ Predicted Class*, *Pred: Real (Class 0)*, *Pred: AI-generated (Class 1)*, *Pred: Manipulated (Class 2)*, *Total Ground Truth* | Canonical 450 evaluation run | **VERIFIED** |
| **Table 9.3** | Video Classifier Performance Metrics (Canonical 300-Video Test Set) | Chapter 9 | *Metric Description*, *Overall Macro / Summary Value*, *Class 0 (Real)*, *Class 1 (AI-generated)*, *Class 2 (Manipulated)* | `video_test_metrics.json` | **VERIFIED** |
| **Table 9.4** | Video Model Confusion Matrix (Canonical 300-Video Test Set) | Chapter 9 | *Actual \ Predicted Class*, *Pred: Real (Class 0)*, *Pred: AI-generated (Class 1)*, *Pred: Manipulated (Class 2)*, *Total Ground Truth* | Canonical 300 evaluation run | **VERIFIED** |

---

## 3. Data Matrices and Confusion Matrix Verification

### 3.1 Canonical Image Confusion Matrix (Table 9.2)
* **Dataset:** Canonical 450-image held-out test split (`Zlatan-Ye/OmniFake-SET`, `test-00000.parquet`).
* **Active Model:** ViT-B/16 Top-2 Fine-Tuned (`models/experimental/phase9c2/vit_b16_top2_finetuned_candidate.pth`).
* **Calibration:** Temperature Scaling $T = 2.5969$.
* **Raw Matrix:**
  $$\begin{bmatrix} 104 & 13 & 33 \\ 18 & 110 & 22 \\ 33 & 8 & 109 \end{bmatrix}$$
* **Breakdown by Class:**
  - **Actual Class 0 (Real, $N=150$):** 104 Correct (Real), 13 Misclassified as AI-generated, 33 Misclassified as Manipulated. Recall = **69.33%**.
  - **Actual Class 1 (AI-generated, $N=150$):** 18 Misclassified as Real, 110 Correct (AI-generated), 22 Misclassified as Manipulated. Recall = **73.33%**.
  - **Actual Class 2 (Manipulated, $N=150$):** 33 Misclassified as Real, 8 Misclassified as AI-generated, 109 Correct (Manipulated). Recall = **72.67%**.
  - **Column Totals (Predicted):** Real = 155, AI-generated = 131, Manipulated = 164.
  - **Precision:** Real = $104/155 = \mathbf{67.10\%}$, AI-generated = $110/131 = \mathbf{83.97\%}$, Manipulated = $109/164 = \mathbf{66.46\%}$.
  - **Macro Metrics:** Accuracy = $\mathbf{71.78\%}$ ($323/450$), Macro Precision = $\mathbf{72.51\%}$, Macro Recall = $\mathbf{71.78\%}$, Macro F1 = $\mathbf{71.97\%}$.

### 3.2 Extended Image Benchmark Confusion Matrix (Phase 19 Comparison)
* **Dataset:** 3,000-sample held-out image set (`image_test_candidate.csv`, `test-00001.parquet`).
* **Raw Matrix:**
  $$\begin{bmatrix} 728 & 70 & 202 \\ 197 & 679 & 124 \\ 153 & 54 & 793 \end{bmatrix}$$
* **Breakdown:** Total Correct = 2,200 / 3,000. Accuracy = **73.33%**, Macro Precision = **74.32%**, Macro Recall = **73.33%**, Macro F1 = **73.41%**.

### 3.3 Canonical Video Confusion Matrix (Table 9.4)
* **Dataset:** Canonical 300-video held-out test split (`test-00001.parquet`).
* **Active Model:** EfficientNet-B0 + 2-Layer Unidirectional GRU (`models/trained/phase9b/video/best_video_temporal.pth`).
* **Calibration:** Baseline uncalibrated ($T = 1.0$).
* **Raw Matrix:**
  $$\begin{bmatrix} 87 & 8 & 5 \\ 9 & 90 & 1 \\ 0 & 1 & 99 \end{bmatrix}$$
* **Breakdown by Class:**
  - **Actual Class 0 (Real, $N=100$):** 87 Correct, 8 Misclassified as AI, 5 Misclassified as Manipulated. Recall = **87.00%**.
  - **Actual Class 1 (AI-generated, $N=100$):** 9 Misclassified as Real, 90 Correct, 1 Misclassified as Manipulated. Recall = **90.00%**.
  - **Actual Class 2 (Manipulated, $N=100$):** 0 Misclassified as Real, 1 Misclassified as AI, 99 Correct. Recall = **99.00%**.
  - **Column Totals (Predicted):** Real = 96, AI-generated = 99, Manipulated = 105.
  - **Precision:** Real = $87/96 = \mathbf{90.62\%}$, AI-generated = $90/99 = \mathbf{90.91\%}$, Manipulated = $99/105 = \mathbf{94.29\%}$.
  - **Macro Metrics:** Accuracy = $\mathbf{92.00\%}$ ($276/300$), Macro Precision = $\mathbf{91.94\%}$, Macro Recall = $\mathbf{92.00\%}$, Macro F1 = $\mathbf{91.94\%}$, ROC-AUC = $\mathbf{0.9818}$, MCC = $\mathbf{0.8803}$, PR-AUC = $\mathbf{0.9700}$.

---
*Document prepared for Claude Source Pack by Antigravity Autonomous Engineering Agent.*

