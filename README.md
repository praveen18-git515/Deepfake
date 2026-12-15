# FalsifyX — AI Content and DeepFake Detection System

**Master of Computer Applications (MCA) Final Capstone Project**  
*AI Content and DeepFake Detection using Deep Learning and Post-Hoc Temperature Calibration*

---

## Executive Overview

**FalsifyX** is a dual-modality deepfake detection web application designed to identify, categorize, and quantify manipulation across digital images and video sequences. Developed with an emphasis on rigorous empirical verification, model reliability, and statistical calibration, the system classifies media into a fine-grained three-class taxonomy:

1. **REAL (`0`)**: Pristine, unmanipulated biological photographs or natural video recordings.
2. **AI-GENERATED (`1`)**: Synthetic images generated from scratch using latent diffusion or generative adversarial architectures (e.g., Midjourney, DALL-E, Stable Diffusion).
3. **MANIPULATED (`2`)**: Real images or videos subjected to digital manipulation, deepfake face swapping, splicing, or localized attribute editing.

The system features an automated, post-hoc temperature-scaled calibration pipeline ($T^* = 2.5969$) that aligns model confidence with true posterior accuracy, reducing overconfidence on out-of-distribution and erroneous classifications.

---

## Academic Synopsis

- **Project Title:** FalsifyX — AI Content and DeepFake Detection using Machine Learning
- **Academic Degree:** Master of Computer Applications (MCA)
- **Primary Domain:** Computer Vision, Deep Learning, Digital Media Forensics
- **Core Architectures:** 
  - **Image Detection:** Vision Transformer (`ViT-B/16`) with Top-2 Transformer encoder blocks fine-tuned and a 3-class nonlinear MLP head.
  - **Video Detection:** `EfficientNet-B0` frame-level spatial feature extractor coupled with a recurrent `GRU` temporal aggregator.
- **Unbiased Test Accuracy:** **73.33%** on 3,000 reserved held-out images.
- **Macro-F1 Score:** **0.7341** (vs. 0.7039 baseline).
- **Expected Calibration Error (ECE):** **9.20%** (reduced from 19.66% uncalibrated).
- **Quality Assurance:** 208 automated unit and integration tests passing (100% pass rate).

---

## Problem Statement & Objectives

### Problem Statement
The proliferation of hyper-realistic generative AI models and face-swapping toolkits has introduced significant security, forensic, and misinformation challenges. Traditional binary deepfake detectors ("real vs fake") fail to distinguish completely synthesized AI imagery from localized spliced alterations, and neural networks frequently output overconfident probabilities on misclassified inputs.

### Project Objectives
1. **Three-Class Categorization:** Distinguish pristine assets (`Real`), fully synthesized generative content (`AI-generated`), and targeted alterations (`Manipulated`).
2. **Dual-Modality Processing:** Provide unified detection pipelines for both static images and temporal video sequences.
3. **Representation Adaptation:** Unfreeze and fine-tune higher-level Transformer representations (ViT-B/16 Top-2 blocks) to capture subtle digital synthesis artifacts.
4. **Calibrated Confidence Scoring:** Implement post-hoc temperature scaling to ensure reported confidence scores reflect true empirical likelihoods.
5. **Operational Reliability & Rollback:** Guarantee instantaneous, zero-downtime rollback to baseline models without retraining or modifying code.
6. **Academic Reproducibility:** Deliver a complete, self-contained implementation with audited test suites, strict anti-leakage manifests, and reproducible benchmarks.

---

## System Architecture

```
                                  +------------------------------------+
                                  |         Client Web Browser         |
                                  +------------------------------------+
                                                    |
                                      POST /upload (Image or Video)
                                                    v
                                  +------------------------------------+
                                  |       Flask Web Application        |
                                  |       (Authentication & Routes)    |
                                  +------------------------------------+
                                                    |
                         +--------------------------+--------------------------+
                         |                                                     |
                         v                                                     v
        +---------------------------------+                   +---------------------------------+
        |      Image Inference Pipeline   |                   |      Video Inference Pipeline   |
        |        (detection/image_*)      |                   |        (detection/video_*)      |
        +---------------------------------+                   +---------------------------------+
                         |                                                     |
        +---------------------------------+                   +---------------------------------+
        | Preprocessing: 256 Bilinear     |                   | Preprocessing: Uniform 16-Frame |
        | Resize -> 224 CenterCrop ->     |                   | Sampling -> EfficientNet-B0     |
        | ImageNet Normalization          |                   | Preprocessing per Frame         |
        +---------------------------------+                   +---------------------------------+
                         |                                                     |
                         v                                                     v
        +---------------------------------+                   +---------------------------------+
        |  Production ViT-B/16 Backbone   |                   |  EfficientNet-B0 Spatial Model  |
        |  - Blocks 0-9: Frozen           |                   |  - 1,280-dim feature per frame  |
        |  - Blocks 10-11: Fine-Tuned     |                   |  - 16 frame temporal sequence   |
        |  - 768-dim CLS Token            |                   +---------------------------------+
        +---------------------------------+                                    |
                         |                                                     v
                         v                                    +---------------------------------+
        +---------------------------------+                   | Temporal Aggregator: GRU        |
        | Nonlinear MLP Head              |                   | - hidden_size = 256             |
        | Linear(768, 256) -> LN -> GELU  |                   | - Linear(256, 3) Head           |
        | -> Dropout(0.3) -> Linear(256,3)|                   +---------------------------------+
        +---------------------------------+                                    |
                         |                                                     |
                         v                                                     v
        +---------------------------------+                   +---------------------------------+
        | Post-Hoc Temperature Scaling    |                   | Softmax Normalization           |
        | z_cal = z / 2.5969              |                   | Softmax(z)                      |
        | p = Softmax(z_cal)              |                   | Uncalibrated Confidence (T=1.0) |
        +---------------------------------+                   +---------------------------------+
                         |                                                     |
                         +--------------------------+--------------------------+
                                                    |
                                                    v
                                  +------------------------------------+
                                  |  JSON Result & Single Final Label  |
                                  |  - Predicted Class Label & ID      |
                                  |  - Calibrated Confidence Score     |
                                  |  - Provenance & Forensic Metadata  |
                                  +------------------------------------+
```

---

## Model Specifications & Checkpoint Integrity

All models are cryptographically verified using SHA-256 hashes prior to instantiation:

| Model Identity | Architecture | Checkpoint Path | Verified SHA-256 Hash | Parameter Count | Active Calibration |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Image Production Default** | ViT-B/16 + ImageMLP (Top-2 Blocks Fine-Tuned) | `models/experimental/phase9c2/vit_b16_top2_finetuned_candidate.pth` | `320059261e724bbf22a55ce1cafa9bbc3a20317e1a4d209c175946059910a88d` | 85,996,803 | **$T = 2.5969$ (Calibrated)** |
| **Image Rollback Option 1** | ViT-B/16 (Frozen) + ImageMLPClassifier | `models/trained/phase13a/image/best_image_mlp.pth` | `702ada2d932499f3768e22f4bc47ffe3c97b545dd1f9a1eca5271f20ad58b39c` | 198,147 | **$T = 1.7981$ (Calibrated)** |
| **Image Rollback Option 2** | ViT-B/16 (Frozen) + ImageLinearClassifier | `models/trained/phase9b/image/best_image_head.pth` | `75d3bfa99fdc2c1ebbae7290fe6e6800a9e50aab12e1f4462509049a7d6b1a57` | 2,307 | $T = 1.0000$ (Uncalibrated) |
| **Video Production Model** | EfficientNet-B0 + Temporal GRU (16 frames) | `models/trained/phase9b/video/best_video_temporal.pth` | `335287bdcd368ee81661bd6446b191a0b4c01d8ee3f3dd0d73823a651717aee6` | 1,181,955 | $T = 1.0000$ (Uncalibrated) |

---

## Dataset Description (OmniFake-SET)

The project utilizes the standardized OmniFake-SET dataset partitioned under strict zero-leakage constraints:

| Partition | Total Images | Real (`0`) | AI-Generated (`1`) | Manipulated (`2`) | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Training Partition** | 9,000 | 3,000 | 3,000 | 3,000 | Head training & backbone fine-tuning |
| **Validation Partition** | 1,500 | 500 | 500 | 500 | Model selection & calibration fitting (`Cal-Fit`: 750, `Cal-Assess`: 750) |
| **Held-Out Test Partition** | 3,000 | 1,000 | 1,000 | 1,000 | Unbiased benchmark evaluation (untouched during training & calibration) |
| **Total Images** | **13,500** | **4,500** | **4,500** | **4,500** | Perfectly balanced 3-class distribution |

---

## Empirical Evaluation & Results

### 1. Reserved Held-Out Test Evaluation (3,000 Images)
Evaluated exactly once on the untouched held-out test partition:

| Metric | Production Baseline (Phase 13A MLP) | Fine-Tuned ViT-B/16 (Phase 21 Default) | Net Improvement ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | 70.27% (2,108 / 3,000) | **73.33% (2,200 / 3,000)** | **+3.07% (+92 samples)** |
| **Macro Precision** | 71.11% | **74.32%** | **+3.21%** |
| **Macro Recall** | 70.27% | **73.33%** | **+3.07%** |
| **Macro F1-Score** | 0.7039 | **0.7341** | **+0.0303 (+3.03%)** |
| **Total Missed Deepfakes** | 418 / 2,000 | **350 / 2,000** | **-68 missed threats (-16.27%)** |
| **Manipulation Recall** | 71.60% (716 / 1,000) | **79.30% (793 / 1,000)** | **+7.70% (+77 samples)** |
| **AI-Generated Precision** | 79.64% | **84.56%** | **+4.92%** |
| **Expected Calibration Error (ECE)** | 12.18% | **9.20%** | **-2.98% lower error** |
| **Negative Log-Likelihood (NLL)** | 0.7928 | **0.6922** | **-0.1006 lower loss** |

### 2. Validation Split Calibration Impact (750 Held-Out Samples)
- **Uncalibrated Candidate ($T = 1.0$):** $\text{ECE} = 24.48\%$, $\text{NLL} = 1.6276$, Mean Confidence on Errors: $89.54\%$
- **Calibrated Candidate ($T = 2.5969$):** $\text{ECE} = 13.49\%$, $\text{NLL} = 0.8224$, Mean Confidence on Errors: $74.34\%$
- **Decision Invariance:** Monotonic scalar scaling produced **0 classification flips (100% decision preservation)**.

---

## Quick Start & Installation

### 1. Prerequisites
- **Operating System:** Windows 10/11, Ubuntu 20.04+, or macOS.
- **Python Version:** Python 3.11.x (tested on Python 3.11.7).
- **Hardware Requirement:** 4 GB RAM minimum (Standard CPU execution supported).

### 2. Installation
Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/your-username/Deepfake_Detection.git
cd Deepfake_Detection

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Running the Server
Launch the application using the PowerShell script or Python:

```powershell
# Option A: PowerShell Launcher
.\run_falsifyx.ps1

# Option B: Direct Python Execution
python app/main.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

### 4. Demonstration Credentials
- **Admin:** `admin` / `Admin123!`
- **Standard User:** `user` / `Demo123!`

---

## Operational Controls & Rollback Procedure

FalsifyX supports environment-variable-driven model switching without code modification or service downtime:

### Rollback to Phase 13A MLP
To switch from the default fine-tuned ViT-B/16 model back to the Phase 13A MLP model:
```powershell
$env:FALSIFYX_IMAGE_HEAD_TYPE = "mlp"
.\run_falsifyx.ps1
```

### Rollback to Phase 9B Linear Head
```powershell
$env:FALSIFYX_IMAGE_HEAD_TYPE = "linear"
.\run_falsifyx.ps1
```

### Restore Promoted Production Default
```powershell
Remove-Item Env:\FALSIFYX_IMAGE_HEAD_TYPE
.\run_falsifyx.ps1
```

---

## Quality Assurance & Automated Testing

The complete project test suite covers model architectures, checkpoint cryptographic integrity, post-hoc temperature scaling, Flask endpoints, persistent storage, and access control:

```powershell
# Run the complete 208-test regression suite
python -m unittest discover -s tests -p "test_*.py" -v
```

**Test Suite Coverage Summary:**
- [`tests/test_production_promotion.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/tests/test_production_promotion.py): 17 tests (Phase 21 default promotion & rollback)
- [`tests/test_candidate_integration.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/tests/test_candidate_integration.py): 12 tests (candidate model loading & switching)
- [`tests/test_model_architectures.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/tests/test_model_architectures.py): 17 tests (ViT-B/16 & EfficientNet-B0 architectures)
- [`tests/test_temperature_scaling.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/tests/test_temperature_scaling.py): 33 tests (calibration formulas & provenance)
- [`tests/test_confidence_and_details.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/tests/test_confidence_and_details.py): 27 tests (single winning confidence presentation)
- [`tests/test_flask_integration.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/tests/test_flask_integration.py): 31 tests (API endpoints & authentication)
- [`tests/test_inference_pipelines.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/tests/test_inference_pipelines.py): 27 tests (image & video inference pipelines)
- [`tests/test_media_storage.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/tests/test_media_storage.py): 21 tests (persistent storage & traversal security)
- [`tests/test_history_management.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/tests/test_history_management.py): 17 tests (JSON store & deletion lifecycle)
- [`tests/test_history_page.py`](file:///c:/MCA%201st%20Year/Deepfake_Detection_first/Deepfake_Detection/tests/test_history_page.py): 6 tests (dedicated history page rendering)
**Total: 208 Passed / 0 Failed (100% Pass Rate)**

---

## Project Repository Structure

```
Deepfake_Detection/
├── app/                        # Flask Web Application
│   ├── main.py                 # Application factory & CLI entry point
│   ├── routes.py               # HTTP routes, file processing & API handlers
│   ├── static/                 # Frontend assets (CSS stylesheets, JS modules)
│   └── templates/              # Jinja2 templates (dashboard, history, auth)
├── configs/                    # Configuration Modules
│   ├── calibration.py          # Post-hoc temperature calibration settings
│   ├── class_mapping.py        # Canonical 3-class taxonomy mappings
│   └── paths.py                # Portable repository paths
├── datasets/                   # Dataset manifests & feature caches
│   └── processed/omnifake_set/ # Stratified splits (train: 9k, val: 1.5k, test: 3k)
├── detection/                  # Inference Engines
│   ├── image_inference.py      # ViT-B/16 three-class image pipeline
│   ├── video_inference.py      # EfficientNet-B0 + GRU video pipeline
│   └── pipeline_manager.py     # Singleton manager & dynamic rollback router
├── evaluation/                 # Experimental evaluation & calibration artifacts
│   ├── phase19/                # Held-out test evaluation outputs
│   └── phase20/                # Temperature calibration logits & metrics
├── models/                     # Model weights & cryptographic checkpoints
│   ├── experimental/phase9c2/  # Fine-tuned ViT-B/16 candidate checkpoint
│   └── trained/                # Phase 9B & Phase 13A trained checkpoints
├── tests/                      # Automated test suites (208 tests)
├── training/                   # Model definition & training implementations
│   ├── image/                  # ViTImageClassifier & ImageMLPClassifier
│   └── video/                  # EfficientNetGRUVideoClassifier
├── config.py                   # Centralized application runtime configuration
├── requirements.txt            # Dependency specification
└── run_falsifyx.ps1            # PowerShell launcher
```

---

## Limitations & Future Scope

### Current Limitations
1. **CPU Latency:** On standard consumer laptop CPUs, full ViT-B/16 inference requires ~580ms per image.
2. **Video Temporal Granularity:** Video analysis samples 16 uniform frames across the clip; rapid sub-second manipulations may occasionally evade detection.
3. **Emerging Generative Models:** While the model exhibits strong cross-generator generalization on OmniFake-SET, brand-new proprietary diffusion engines (e.g. Sora, Flux) may introduce novel artifact distributions.

### Future Scope
1. **Audio-Visual Cross-Modal Fusion:** Integrate spectrogram audio analysis with video facial dynamics to detect lip-sync mismatch and audio cloning.
2. **Edge Deployment Optimization:** Export models to ONNX Runtime and TensorRT with INT8/FP16 quantization for real-time mobile and edge inference.
3. **Continuous Open-World Learning:** Integrate an active learning pipeline allowing authenticated analysts to flag novel deepfake variants for periodic retuning.

---

## Academic Declaration

This project was conceived, implemented, empirically evaluated, and documented as a capstone project for the **Master of Computer Applications (MCA)** degree. All results, evaluation metrics, and comparative analyses reported in this repository are verified from reproducible computational experiments on actual project assets.

# Deepfake
#   D e e p f a k e  
 