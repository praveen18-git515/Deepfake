# FalsifyX — MCA Dissertation Style & Structure Blueprint
## Based on Reference Report: *Edge-Optimized Vision Transformers for Integrated Banana Leaf Health and Ripeness Tracking* (NIE MCA 2026–2027)

---

## 1. Executive Summary & Purpose

This document provides a comprehensive structural, typographical, and architectural blueprint extracted directly from the completed MCA reference dissertation:
* **Reference Document:** [Project_Report.pdf](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/reports/reference/Project_Report.pdf)
* **Author (Student):** Anand Kumar S M (USN: `4NI25MC003`)
* **Project Guide:** Dr. K R Sumana, Assistant Professor
* **Department:** Department of Master of Computer Applications, The National Institute of Engineering, Mysuru
* **Academic Year:** 2026–2027
* **Total Length:** 44 Pages (8 Preliminary Pages + 34 Main Text Pages + Cover/Certificate)
* **Software Tool Used by Author:** Microsoft Word 2021 (Creator: `Microsoft® Word 2021`, Author: `Sandhya .`)

This blueprint serves as the **presentation and organizational benchmark** for the FalsifyX project report. While the FalsifyX report must follow the visual hierarchy, chapter sequence, captioning style, and academic tone of this reference report, **all technical content, code walkthroughs, datasets, architectures, and evaluation results must remain 100% unique to FalsifyX**.

---

## 2. Preliminary Pages Sequence & Presentation Pattern

The reference report organizes preliminary pages in the exact sequence mandated by VTU and NIE Mysuru:

| Page No. (Physical) | Displayed Page No. | Section Title | Layout & Formatting Conventions in Reference Report |
| :---: | :---: | :--- | :--- |
| **Page 1** | *None* | **Front Cover / Title Page** | Centered layout with double-line border. Title in Bold Uppercase/Title Case (16 pt). Sub-heading: *"A project report submitted for the partial fulfillment..."*. Degree: *"MASTER OF COMPUTER APPLICATIONS"*. Submitted by: Student Name & USN. Guide block: Guide Name & Designation. Institutional emblem centered (NIE logo). Institutional affiliation: Department of MCA, NIE Mysuru (Autonomous under VTU). Academic Year: 2026–2027. |
| **Page 2** | *None* | **Certificate of Approval** | Institutional header with NIE North Campus address (Koorgalli Village, Hootgalli Industrial Area, Mysuru - 570018). Bold title: **CERTIFICATE**. Formal certification paragraph: *"Certified that the project work entitled ... carried out by ... bearing USN ... in partial fulfillment..."*. Signature blocks for Guide, Head of Department, and Principal. Lower section: External Viva-Voce examination signature block with lines for Internal Examiner and External Examiner. |
| **Page 3** | **i** | **Acknowledgement** | Centered heading: **ACKNOWLEDGEMENT** (14 pt bold). Indented paragraphs expressing sincere gratitude to NIE Mysuru, beloved Principal Dr. Nagendra Parashar, Head of Department Dr. Ananth G S, Project Guide, teaching/non-teaching staff, and parents. Right-aligned student sign-off block with Name and USN. Roman numeral `i` centered at bottom. |
| **Page 4** | **ii** | **Declaration** | Centered heading: **DECLARATION** (14 pt bold). Solemn candidate statement: *"I, ... bearing USN: ... student of Department of Master of Computer Applications, The National Institute of Engineering, Mysuru hereby declare that the project work entitled ... has been carried out by me under the guidance of ... This report is submitted to NIE Mysuru..."*. Signature placeholder, candidate name, USN, and date. Roman numeral `ii` centered at bottom. |
| **Page 5** | **iii** | **Abstract** | Centered heading: **ABSTRACT** (14 pt bold). High-level overview of the problem, motivation, proposed deep learning methodology, key architectural components (Vision Transformers), experimental results, and practical impact. Spans 1 full page. Roman numeral `iii` centered at bottom. |
| **Pages 6–8** | **iv–vi** | **Table of Contents** | Centered heading: **TABLE OF CONTENTS** (14 pt bold). Two-column layout with headers *"Details"* (left) and *"Page No."* (right). Lists all preliminary sections (Roman numerals) followed by Chapter 1 through Chapter 11 with full decimal sub-sections (e.g., `1.1`, `2.6.1`, `5.2.4`) and References. Dotted leaders connect section names to page numbers. Roman numerals `iv`, `v`, `vi` centered at bottom. |
| **Page 9** | **vii** | **List of Figures** | Centered heading: **List of Figures** (14 pt bold). Table structure with columns: *"Fig. No."*, *"Title"*, *"Page No."*. Lists all system architecture diagrams, data flows, use case diagrams, and activity diagrams. Roman numeral `vii` centered at bottom. |
| **Page 10** | **viii** | **List of Tables** | Centered heading: **List of Tables** (14 pt bold). Table structure with columns: *"Table No."*, *"Title"*, *"Page No."*. Lists literature survey table, unit testing table, integration testing table, and test summary table. Roman numeral `viii` centered at bottom. |

---

## 3. Chapter Structure & Breakdown Analysis

The reference report follows an **eleven-chapter structure** followed by References. The breakdown below details the exact content, sub-headings, and page allocations observed in the friend's report:

```
Reference Report Chapter Map:
├── Chapter 1: Introduction (pp. 1–3) [Physical pp. 11–13]
├── Chapter 2: Literature Survey (pp. 4–9) [Physical pp. 14–19]
├── Chapter 3: Software Requirement Specifications (pp. 10–11) [Physical pp. 20–21]
├── Chapter 4: Methodology (pp. 12–13) [Physical pp. 22–23]
├── Chapter 5: System Analysis (pp. 14–15) [Physical pp. 24–25]
├── Chapter 6: System Design (pp. 16–20) [Physical pp. 26–30]
├── Chapter 7: System Implementation (pp. 21–22) [Physical pp. 31–32]
├── Chapter 8: System Testing (pp. 23–24) [Physical pp. 33–34]
├── Chapter 9: Result Analysis (pp. 25–26) [Physical pp. 35–36]
├── Chapter 10: Screen Shots of the Model (pp. 27–31) [Physical pp. 37–41]
├── Chapter 11: Conclusion and Future Enhancement (pp. 32–33) [Physical pp. 42–43]
└── References (p. 34) [Physical p. 44]
```

### Detailed Sub-Heading Inventory in Reference Report

#### Chapter 1 — Introduction (Report pp. 1–3)
* `1.1 Problem Statement` (p. 1) — Articulates the core agricultural challenge, manual inspection pitfalls, and food waste.
* `1.2 Objective` (p. 1) — Bulleted list of specific technical deliverables (model design, dual-head tracking, sub-50ms latency).
* `1.3 Scope` (p. 2) — Clear functional boundaries (focuses on banana leaves and fruits, deployed on edge hardware).
* `1.4 Organization of the Report` (pp. 2–3) — Explicit chapter-by-chapter roadmap summarizing Chapters 1 through 11.

#### Chapter 2 — Literature Survey (Report pp. 4–9)
* `2.1 Introduction` (p. 4) — Definition of literature survey and synthesis methodology.
* `2.2 Literature Review` (pp. 4–6) — Chronological narrative of 10 primary papers (Chuquimajo 2026, Charles 2025, Alarcon 2025, Wang 2025, Devi 2024, Barman 2024, IEEE 2024, Peng 2023, Li 2023, Dosovitskiy 2021).
* `Table 2.2: Literature review` (p. 6) — Multi-column summary table: *Sl. No.*, *Title / Author(s), Year*, *Objective*, *Methodology*, *Review (Reported Finding & Gap / Limitation)*.
* `2.3 Existing System` (p. 7) — Critical evaluation of traditional manual inspections and heavy laboratory CNNs.
* `2.4 Proposed System` (pp. 7–8) — Core novelty: MobileViT dual-head edge pipeline.
* `2.5 Benefits of the Proposed System` (p. 8) — High accuracy, real-time edge speed, offline usability.
* `2.6 Tools and Technologies Used` (pp. 8–9):
  - `2.6.1 Python` (p. 8)
  - `2.6.2 Data Preprocessing & Analysis Tools` (OpenCV, Albumentations, NumPy, Pandas) (p. 8)
  - `2.6.3 Deep Learning & Edge Frameworks` (PyTorch, ONNX, TFLite) (p. 9)
  - `2.6.4 Streamlit` (p. 9)
  - `2.6.5 Integrated Development Environments (Visual Studio Code)` (p. 9)

#### Chapter 3 — Software Requirement Specifications (Report pp. 10–11)
* `3.1 Functional and Non-Functional Requirements` (p. 10):
  - `3.1.1 Functional Requirements` (p. 10) — Image input, preprocessing, dual classification, agricultural advice.
  - `3.1.2 Non-Functional Requirements` (p. 10) — Latency (<50ms), portability, reliability, usability.
* `3.2 Hardware and Software Requirements` (p. 11):
  - `3.2.1 Hardware Requirements` (Table format: Storage $\ge 100\text{ GB}$, RAM $\ge 8\text{ GB}$, GPU NVIDIA RTX 3060).
  - `3.2.2 Software Requirements` (Table format: Windows 10/11, Python 3.10+, PyTorch, Streamlit, VS Code).

#### Chapter 4 — Methodology (Report pp. 12–13)
* `4.1 Data Collection and Dataset Preparation` (p. 12) — Sourcing Kaggle and Mendeley repositories.
  - `4.1.1 Preprocessing and Data Augmentation` (pp. 12–13) — HSV masking, resizing, normalization, affine flips.
  - `4.1.2 Model Training Procedure` (p. 13) — Multi-task loss formulation ($L_{total} = L_{disease} + L_{ripeness}$), AdamW optimizer.
  - `4.1.3 Edge Optimization and System Deployment` (p. 13) — Post-training INT8 quantization via ONNX.

#### Chapter 5 — System Analysis (Report pp. 14–15)
* `5.1 Social Concern` (p. 14) — Reducing agricultural chemical overuse and economic loss for smallholder farmers.
* `5.2 Feasibility Study` (pp. 14–15):
  - `5.2.1 Technical Feasibility` (p. 14) — Availability of PyTorch, MobileViT, and edge deployment runtimes.
  - `5.2.2 Economic Feasibility` (p. 15) — Open-source stack with zero commercial licensing cost.
  - `5.2.3 Operational Feasibility` (p. 15) — Intuitive browser UI requiring minimal technical literacy.
  - `5.2.4 Schedule Feasibility` (p. 15) — Phase-wise development timeline across semesters.

#### Chapter 6 — System Design (Report pp. 16–20)
* `6.1 Introduction to Design Document` (p. 16) — Purpose of architectural specification.
* `6.2 Data Flow Diagram` (p. 16) — Multi-stage data movement from raw image to prediction display (`Fig. No. 6.2 Data Flow`).
* `6.3 Activity Diagram` (p. 17) — User interaction swimlanes and decision branches (`Figure 6.3: Activity Diagram`).
* `6.4 Use Case Diagram` (p. 18) — Actor-system boundary definitions (`Figure 6.4: Use Case`).
* `6.5 System Architecture` (pp. 19–20) — End-to-end layered diagram showing User, Streamlit, and Quantized MobileViT Engine (`Figure 6.5: System Architecture`).

#### Chapter 7 — System Implementation (Report pp. 21–22)
* `7.1 Data Preparation` (p. 21) — Data loading pipeline and folder structure.
  - `7.1.1 Data Collection` (p. 21) — Aggregation of 5,800 leaf and fruit samples.
  - `7.1.2 Model Selection and Implementation` (p. 21) — Detailed class definition of Dual-Head MobileViT.
  - `7.1.3 Streamlit-based Web Application and Edge Deployment` (p. 22) — Frontend widget layout and inference loop.
  - `7.1.4 Training Procedure` (p. 22) — Cross-entropy loss, learning rate schedules, and epoch termination.

#### Chapter 8 — System Testing (Report pp. 23–24)
* `8.1 Unit Testing` (p. 23) — Component verification (`Table 8.1: Unit testing`: Test Case, Description, Expected, Actual, Status).
* `8.2 Integration Testing` (p. 23) — Pipeline integration verification (`Table 8.2: Integration testing`).
* `8.3 Test Reports` (p. 24) — Module test summary (`Table 8.3: Module Test report`: Module Name, Passed Tests, Defects, Coverage).

#### Chapter 9 — Result Analysis (Report pp. 25–26)
* `9.1 Confusion Matrix` (p. 25) — Multi-class confusion matrices for leaf disease and ripeness heads.
* `9.2 Practical Farmer and Supply-Chain Impact` (p. 26) — Macro F1 performance, zero false-negative healthy cases, and farm usability.

#### Chapter 10 — Screen Shots of the Model (Report pp. 27–31)
* High-resolution application screenshots spanning 5 full pages:
  - Streamlit dashboard upload interface.
  - Healthy leaf diagnosis with high confidence.
  - Black Sigatoka diseased leaf identification with precautionary advisory.
  - Green (Unripe) banana detection with harvesting guidelines.
  - Yellow (Ripe) banana detection with shelf-life prediction.

#### Chapter 11 — Conclusion and Future Enhancement (Report pp. 32–33)
* `11.1 Conclusion` (p. 32) — Summary of achievements (97.8% leaf accuracy, 96.4% ripeness accuracy, sub-45ms latency).
* `11.2 Future Enhancements` (p. 33) — Multi-crop expansion, drone camera integration, edge TPU accelerators.

#### References (Report p. 34)
* 15 Research Paper Citations (numbered `1` to `15`, citing ArXiv, MDPI, IEEE Xplore, and PubMed Central).
* 5 Dataset Citations (numbered `1` to `5`, citing Mendeley Data and Kaggle repositories).

---

## 4. Typography, Layout & Styling Specifications

| Dimension | Reference Report Implementation | Institutional NIE Standard Requirement | Applied FalsifyX Standard |
| :--- | :--- | :--- | :--- |
| **Paper Size** | Standard A4 ($210 \times 297\text{ mm}$ / $595.44 \times 841.68\text{ pt}$) | A4 ($210 \times 297\text{ mm}$) | **Standard A4** ($210 \times 297\text{ mm}$) |
| **Page Margins** | Left: $1.25\text{ in}$ ($31.75\text{ mm}$), Right: $1.0\text{ in}$ ($25.4\text{ mm}$), Top: $1.0\text{ in}$, Bottom: $1.0\text{ in}$ | Left: $1.25\text{ in}$ (for binding), Right: $1.0\text{ in}$, Top: $1.0\text{ in}$, Bottom: $1.0\text{ in}$ | **Left: 1.25 in, Right: 1.0 in, Top: 1.0 in, Bottom: 1.0 in** |
| **Primary Font** | Times New Roman | Times New Roman | **Times New Roman** |
| **Body Text** | 12 pt, Justified, 1.5 Line Spacing | 12 pt, Justified, 1.5 Line Spacing | **12 pt, Justified, 1.5 Line Spacing** |
| **Chapter Heading** | 14–16 pt Bold Uppercase, Centered or Left, with spacing before/after | 16 pt Bold Uppercase, Centered | **16 pt Bold Uppercase, Centered** |
| **Heading 1 (X.Y)** | 13–14 pt Bold Title Case, Left-aligned | 14 pt Bold Title Case, Left-aligned | **14 pt Bold Title Case, Left-aligned** |
| **Heading 2 (X.Y.Z)** | 12 pt Bold Title Case, Left-aligned | 12 pt Bold Title Case, Left-aligned | **12 pt Bold Title Case, Left-aligned** |
| **Paragraph Indent** | Block paragraphs without first-line indent, separated by $6\text{ pt}$ space | Block or $0.5\text{ in}$ indent, consistent | **Block paragraphs, 6 pt space after** |
| **Running Header** | Top line: Project Title + Academic Year (`2026-27`). Bottom line: `Dept. of MCA, NIE, Mysuru` (left) and Page No. (right). Separated by line rule. | Running title on top right with bottom border line rule | **Right-aligned Title + Year with bottom line rule** |
| **Running Footer** | Blank in main chapters (page number placed in header). Roman numerals centered in preliminary pages. | Page number centered or right-aligned | **Preliminaries: Centered Roman (`i` to `x`). Chapters: Right-aligned Arabic (`1` to `53`)** |
| **Table Style** | Header row shaded in light gray (`#D9D9D9` / `#E6E6E6`), centered bold headers, thin interior borders (`0.5 pt`), left/centered data cells. | Formal grid table, no vertical heavy lines | **Light gray shaded headers (`#E0E0E0`), solid borders (`0.5 pt`), 10 pt table text** |
| **Table Captions** | Placed **ABOVE** table (e.g., `Table No. 2.2 Literature review`) | Placed **ABOVE** table, bold title | **Placed ABOVE table, centered 11 pt bold** |
| **Figure Captions** | Placed **BELOW** figure (e.g., `Figure 6.5: System Architecture`) | Placed **BELOW** figure, centered bold title | **Placed BELOW figure, centered 11 pt bold** |
| **Diagram Sizing** | Scaled to page width ($5.5\text{ to }6.2\text{ in}$), centered, high contrast | Crisp, legible text, centered | **Centered, scaled to 5.8–6.0 inches, high DPI** |
| **Screenshots** | Native window captures, centered, with borders, 1 to 2 per page | Full width, crisp text, bordered | **Native desktop captures, bordered, 1–2 per page** |
| **Citation Style** | Numbered bracketed citations `[1]`, `[2]` linking to References | IEEE Standard Citation Format | **IEEE Standard Citation Format (`[1]` to `[8]`)** |

---

## 5. Adaptation Blueprint: Mapping Reference Report to FalsifyX

To ensure FalsifyX matches the exemplary presentation pattern of Anand Kumar's report while accurately presenting its own dual-pipeline machine learning framework, Claude should follow this direct structural mapping:

```
Reference Report Topic                   FalsifyX MCA Dissertation Equivalent
------------------------------------------------------------------------------------------------------------------
Title: Edge-Optimized ViT for Banana     -> FalsifyX — AI Content and DeepFake Detection using Machine Learning
Domain: Foliar Disease & Ripeness        -> Multi-Modal DeepFake & AI Media Detection (Image & Video)
Backbone: MobileViT (Dual Head)          -> ViT-B/16 (Image) & EfficientNet-B0 + 2-Layer GRU (Video)
Dataset: Kaggle / Mendeley (5,800 imgs)  -> OmniFake-SET (Zlatan-Ye/OmniFake-SET @ cbac9174...)
Classes: 6 classes (3 disease, 3 ripe)   -> 3 classes (0: Real, 1: AI-generated, 2: Manipulated)
Quantization: INT8 via ONNX/TFLite       -> Post-Hoc Temperature Scaling Calibration (T=2.5969 image, T=1.0 video)
Frontend: Streamlit Python App           -> Flask Web Application (HTML5, Tailwind/CSS, Modern JS)
Storage: Local Flat Folders              -> Local JSON Persistence with User History Isolation & EXIF Transpose
Testing: 3 Module Test Tables            -> 245 Automated Regression Tests across 14 Physical Test Modules
Screenshots: 5 Streamlit views           -> 7 Forensic Laboratory Views (Landing, Modals, Progress, History, Theme)
References: 15 papers + 5 datasets       -> 8 Verified Academic & Technical References (IEEE Style)
```

### Recommended FalsifyX Report Chapter Outline

1. **Chapter 1 — Introduction:**
   - 1.1 Problem Statement (Deepfake threats, generative AI proliferation, multi-modal synthesis).
   - 1.2 Objectives (Dual-pipeline visual detection, 3-class taxonomy, reliable confidence calibration, user history isolation).
   - 1.3 Scope & Boundaries (Image and video modality covered; audio and text excluded; local CPU inference prototype).
   - 1.4 Organization of the Report (Roadmap of Chapters 1 through 11).
2. **Chapter 2 — Literature Survey:**
   - 2.1 Introduction to Deepfake Detection & Synthetic Media.
   - 2.2 Literature Review (Survey of 8 foundational works: Dosovitskiy, Tan & Le, Cho, Guo, Ye, Rössler, Li, Grinberg).
   - Table 2.1: Comparative Summary of Literature Survey.
   - 2.3 Existing Systems & Industry Gaps (Binary classification limitation, black-box uncalibrated confidences).
   - 2.4 Proposed System (FalsifyX 3-class detection framework).
   - 2.5 Benefits of the Proposed System.
   - 2.6 Tools and Technologies Used (Python 3.11, PyTorch CPU, Flask 3.1, OpenCV, Pillow, TorchVision).
3. **Chapter 3 — Software Requirement Specifications:**
   - 3.1 Functional and Non-Functional Requirements.
   - 3.2 Hardware and Software Environment Specifications (AMD Ryzen 5 5500U, 8GB RAM, Windows 11, PyTorch CPU-only).
   - Table 3.1: Hardware Requirements Specification.
   - Table 3.2: Software Environment Specifications.
4. **Chapter 4 — Methodology:**
   - 4.1 OmniFake-SET Benchmark Acquisition & Stratification (`Zlatan-Ye/OmniFake-SET` @ `cbac9174fc8...`).
   - Table 4.1: Dataset Partitioning and Stratification.
   - Table 4.2: FalsifyX Three-Class Forensic Mapping.
   - Figure 4.1: OmniFake-SET Ingestion, Stratified Splitting, and Feature Workflow.
   - 4.2 Image Detection Methodology (ViT-B/16 Top-2 Fine-Tuning + Nonlinear MLP Head).
   - 4.3 Video Temporal Methodology (EfficientNet-B0 + 2-Layer Stacked Unidirectional GRU).
   - 4.4 Confidence Calibration Methodology (Post-hoc temperature scaling).
5. **Chapter 5 — System Analysis:**
   - 5.1 Social, Ethical, and Forensic Concerns.
   - 5.2 Feasibility Study (Technical, Economic, Operational, Schedule).
   - 5.3 User Roles & Interaction Workflows.
6. **Chapter 6 — System Design:**
   - 6.1 Architectural Overview (Three-Tier Enterprise Architecture).
   - Figure 6.1: Three-Tier Enterprise System Architecture.
   - 6.2 Image Forensic Pipeline Design (Figure 6.2).
   - 6.3 Video Forensic Pipeline Design (Figure 6.3).
   - 6.4 ViT-B/16 Architectural Specification (Figure 6.4).
   - 6.5 EfficientNet-B0 + Unidirectional GRU Specification (Figure 6.5).
   - 6.6 Data Persistence Schema (Local JSON user storage and media isolation).
7. **Chapter 7 — System Implementation:**
   - 7.1 Backend Web Architecture (`app/routes.py`, `app/__init__.py`).
   - 7.2 Core Inference Engines (`detection/image_inference.py`, `detection/video_inference.py`).
   - 7.3 Calibration & EXIF Correction (`configs/calibration.py`, `ImageOps.exif_transpose`).
   - 7.4 Session Security & History Isolation (`utils/media_storage.py`).
8. **Chapter 8 — System Testing:**
   - 8.1 Testing Philosophy & Framework.
   - Table 8.1: Unit Test Specifications and Verification.
   - Table 8.2: Integration Test Scenarios.
   - 8.2 Automated Regression Suite Audit (Phase 31: 245 Tests across 14 Modules).
   - Table 8.3: Automated Regression Test Suite Execution Audit.
9. **Chapter 9 — Result Analysis:**
   - 9.1 Image Classifier Performance Analysis (Canonical 450-Image Set: 71.78% acc, 71.97% F1).
   - Table 9.1: Image Classifier Performance Metrics.
   - Table 9.2: Image Model Confusion Matrix.
   - 9.2 Extended Image Benchmark (Phase 19: 3,000 samples, 73.33% acc, 73.41% F1).
   - 9.3 Video Classifier Performance Analysis (Canonical 300-Video Set: 92.00% acc, 91.94% F1, 0.9818 AUC).
   - Table 9.3: Video Classifier Performance Metrics.
   - Table 9.4: Video Model Confusion Matrix.
   - 9.4 Empirical Observations, Calibration Efficacy & Misclassification Analysis.
10. **Chapter 10 — Application Screenshots:**
    - Figures 10.1 to 10.7 (Landing page, prediction modals, progress sweeps, history audit trails, validation errors, themes).
11. **Chapter 11 — Conclusion and Future Enhancements:**
    - 11.1 Project Achievements & Empirical Findings.
    - 11.2 Limitations of Academic Prototype.
    - 11.3 Future Research Enhancements (Multi-modal audio/text fusion, GPU acceleration, temporal attention).
12. **References:**
    - Formatted references `[1]` to `[8]` in strict IEEE format.

---
*Document prepared for Claude Source Pack by Antigravity Autonomous Engineering Agent.*

