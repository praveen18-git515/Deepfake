<div align="center">

# FalsifyX — AI Content & DeepFake Detection System

**Master of Computer Applications (MCA) Capstone Project**  
*Three-Class Neural Media Forensics Using Vision Transformers, Recurrent Temporal Modeling, and Post-Hoc Temperature Calibration*

[![Python 3.11](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?logo=flask&logoColor=white)](app/main.py)
[![Image Model](https://img.shields.io/badge/Image%20Detector-ViT--B%2F16%20%2B%20MLP-6366F1)](#model-specifications--checkpoint-integrity)
[![Video Model](https://img.shields.io/badge/Video%20Detector-EfficientNet--B0%20%2B%20GRU-8B5CF6)](#model-specifications--checkpoint-integrity)
[![Tests](https://img.shields.io/badge/Unit%20Tests-259%20Cases-22C55E)](#quality-assurance--automated-testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

[Overview](#executive-overview) • [UI Preview](#application-preview) • [Architecture](#system-architecture) • [Benchmarks](#empirical-evaluation--results) • [Quick Start](#quick-start--installation) • [Tests](#quality-assurance--automated-testing)

</div>

---

## Executive Overview

**FalsifyX** is a dual-modality deepfake detection web application built with **Flask**, **PyTorch**, **TorchVision**, and **OpenCV**. Instead of reducing synthetic media detection to a coarse binary decision, FalsifyX classifies images and videos into a three-class forensic taxonomy:

| Class ID | Label | Description |
| :---: | :--- | :--- |
| **`0`** | **Real** | Authentic, unmanipulated camera photographs and natural video recordings. |
| **`1`** | **AI-generated** | Fully synthetic imagery or videos produced from scratch by generative models (diffusion/GAN pipelines). |
| **`2`** | **Manipulated** | Genuine media subjected to localized tampering, face-swapping, splicing, or facial reenactment. |

### Key Engineering Capabilities

- **Fine-Tuned Vision Transformer (Images):** Production `ViT-B/16` backbone (Top-2 encoder blocks adapted, nonlinear `MLP` classification head) calibrated via post-hoc temperature scaling ($T^* = 2.5969$) to reduce overconfidence on misclassified inputs.
- **Spatial-Temporal Recurrent Modeling (Videos):** Frozen `EfficientNet-B0` (`1,280`-dim frame features) paired with a `2`-layer unidirectional `GRU` (`hidden_size = 256`) evaluating `16` uniformly sampled frames per clip.
- **Dual-Sided Forensic Cross-Verification:** [`ImageCrossVerifier`](detection/cross_verification.py) and [`VideoCrossVerifier`](detection/cross_verification.py) reconcile browser-side SHA-256 hashes, image dimensions, container metadata, EXIF/ELA cues, and temporal consistency with server-side neural inference.
- **Cryptographic Model Verification & Zero-Downtime Rollback:** Every checkpoint is SHA-256 verified at load time via [`pipeline_manager.py`](detection/pipeline_manager.py), with instant runtime rollback across candidate, MLP, and linear heads through environment variables.
- **Authenticated Forensic Workspace:** User registration and hashed login, image/video upload portal, single verdict presentation, per-user isolated history tracking, media preview, individual record deletion, and light/dark UI themes.

---

## Application Preview

<table>
  <tr>
    <td width="50%" align="center">
      <img src="reports/exhibition_2026/screenshots/originals/R01_Landing_Page.png" alt="FalsifyX Landing Page" />
      <br /><sub><b>Landing Page</b> — Forensic workflow & taxonomy overview</sub>
    </td>
    <td width="50%" align="center">
      <img src="reports/exhibition_2026/screenshots/originals/R10_Theme_Comparison.png" alt="Light and Dark Theme Dashboard" />
      <br /><sub><b>Detection Lab Dashboard</b> — Light & Dark mode comparison</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="reports/exhibition_2026/screenshots/originals/R07_Video_Detection.png" alt="Video Detection Verdict Modal" />
      <br /><sub><b>Video Forensics Result</b> — Playback preview & verdict modal</sub>
    </td>
    <td width="50%" align="center">
      <img src="reports/exhibition_2026/screenshots/originals/R08_Detection_History.png" alt="Detection History Audit Trail" />
      <br /><sub><b>Detection History</b> — Search, filter & per-record audit trail</sub>
    </td>
  </tr>
</table>

---

## System Architecture

```mermaid
flowchart TB
    Browser["Client Web Browser\n(Client SHA-256, Dimensions, Duration, Metadata)"] -->|"POST /upload (Multipart)"| Flask["Flask Web Application\n(app/main.py & app/routes.py)"]

    Flask -->|"Image (.png, .jpg, .jpeg, .webp)"| ImgPre["Image Preprocessing\nResize(256, Bilinear) -> CenterCrop(224)\nImageNet Normalize"]
    Flask -->|"Video (.mp4, .avi, .mov, .webm)"| VidPre["Video Frame Sampling\nUniform 16 Frames -> Resize(256, Bicubic)\nCenterCrop(224) -> ImageNet Normalize"]

    ImgPre --> ViT["Production ViT-B/16 Backbone\nBlocks 0-9 Frozen | Blocks 10-11 Fine-Tuned\n768-d CLS -> Nonlinear MLP Head"]
    VidPre --> EffNet["EfficientNet-B0 Spatial Extractor (Frozen)\n1,280-d Frame Feature Sequence (16 x 1280)"]
    EffNet --> GRU["2-Layer Unidirectional GRU (256-d)\n+ Dropout(0.2) + Linear(256, 3)"]

    ViT -->|"Logits z / 2.5969 -> Softmax"| ImgCross["ImageCrossVerifier\nHash, EXIF, ELA & Forensic Fusion"]
    GRU -->|"Softmax (T = 1.0 Uncalibrated)"| VidCross["VideoCrossVerifier\nHash, Container & Temporal Continuity Fusion"]

    ImgCross --> Output["Final Single Class Verdict + Audit History\n(Real / AI-generated / Manipulated)"]
    VidCross --> Output
```

---

## Model Specifications & Checkpoint Integrity

All model weights are cryptographically validated against expected SHA-256 digests in [`detection/pipeline_manager.py`](detection/pipeline_manager.py) before instantiation:

| Role | Architecture | Local Checkpoint Path | Expected SHA-256 Digest | Parameters | Temperature |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Image Production Default** | ViT-B/16 (Top-2 Fine-Tuned) + `ImageMLPClassifier` | `models/experimental/phase9c2/vit_b16_top2_finetuned_candidate.pth` | `320059261e724bbf22a55ce1cafa9bbc3a20317e1a4d209c175946059910a88d` | 85,996,803 | **$T = 2.5969$** (Calibrated) |
| **Image Rollback 1** | ViT-B/16 (Frozen) + `ImageMLPClassifier` | `models/trained/phase13a/image/best_image_mlp.pth` | `702ada2d932499f3768e22f4bc47ffe3c97b545dd1f9a1eca5271f20ad58b39c` | 198,147 | **$T = 1.7981$** (Calibrated) |
| **Image Rollback 2** | ViT-B/16 (Frozen) + `ImageLinearClassifier` | `models/trained/phase9b/image/best_image_head.pth` | `75d3bfa99fdc2c1ebbae7290fe6e6800a9e50aab12e1f4462509049a7d6b1a57` | 2,307 | $T = 1.0000$ (Uncalibrated) |
| **Video Production Default** | EfficientNet-B0 (Frozen) + 2-Layer GRU (256-d) | `models/trained/phase9b/video/best_video_temporal.pth` | `335287bdcd368ee81661bd6446b191a0b4c01d8ee3f3dd0d73823a651717aee6` | 1,181,955 | $T = 1.0000$ (Uncalibrated) |

> **Repository Size Note:** Trained `.pth` checkpoints (such as the `328+ MB` ViT-B/16 fine-tuned checkpoint) and large OmniFake-SET datasets are intentionally excluded via [`.gitignore`](.gitignore) to stay within GitHub's `100 MiB` per-file limit. Place verified checkpoints at the local paths above before running live inference.

---

## Empirical Evaluation & Results

### 1. Production Image Model — Held-Out Test Split (`3,000` Images)

Evaluated once on the untouched `3,000`-image OmniFake-SET test split (`1,000` per class), comparing the active **Phase 21 / Phase 9C-2 Fine-Tuned ViT-B/16** against the earlier Phase 13A frozen MLP baseline:

| Metric | Phase 13A Frozen MLP | Active ViT-B/16 Default | Improvement ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | 70.27% (2,108 / 3,000) | **73.33% (2,200 / 3,000)** | **+3.07%** |
| **Macro Precision** | 71.11% | **74.32%** | **+3.21%** |
| **Macro Recall** | 70.27% | **73.33%** | **+3.07%** |
| **Macro F1-Score** | 0.7039 | **0.7341** | **+0.0302** |
| **Total Missed Deepfakes** | 418 / 2,000 | **350 / 2,000** | **-68 errors** |
| **Manipulated Recall** | 71.60% (716 / 1,000) | **79.30% (793 / 1,000)** | **+7.70%** |
| **Expected Calibration Error (ECE)** | 12.18% | **9.20%** | **-2.98%** |
| **Negative Log-Likelihood (NLL)** | 0.7928 | **0.6922** | **-0.1006** |

Validation-split calibration ($750$ calibration-assessment samples, $T = 2.5969$) reduced ECE from `24.48%` to `13.49%` and NLL from `1.6276` to `0.8224` with **0 decision flips (`100%` class preservation)**. See [`evaluation/phase19/`](evaluation/phase19/) and [`evaluation/phase20/`](evaluation/phase20/).

### 2. Production Video Model — Held-Out Test Split (`300` Videos)

Evaluated on `300` reserved OmniFake-SET test videos (`100` Real, `100` AI-generated, `100` Manipulated; [`video_evaluation_summary.md`](models/evaluation/phase9c/video/video_evaluation_summary.md)):

| Metric | Measured Result |
| :--- | :--- |
| **Test Accuracy** | **92.00%** (276 / 300; 95% CI: `[0.8867, 0.9467]`) |
| **Macro F1-Score** | **0.9194** (95% CI: `[0.8867, 0.9450]`) |
| **Matthews Correlation Coefficient (MCC)** | **0.8803** |
| **Macro ROC-AUC / PR-AUC (OvR)** | **0.9818** / **0.9700** |
| **Per-Class Test Correct** | Real: **87/100** • AI-generated: **90/100** • Manipulated: **99/100** |

### 3. Research Experiment E1 (Evaluated & Archived — Not Deployed)

An expanded research experiment (`ViT-B/16 + MLP`, Experiment E1) achieved **90.00%** on development validation and **75.94%** (Standard Argmax, Macro-F1 `0.7577`) / **75.72%** (Pre-registered Calibrated Policy B, Macro-F1 `0.7565`) on a `1,800`-image independent shard. E1 remains archived for academic comparison in [`evaluation/final_independent_shard_e1/`](evaluation/final_independent_shard_e1/) and is **not** active in production.

---

## Quick Start & Installation

### Prerequisites

- **OS:** Windows 10/11, Ubuntu 20.04+, or macOS
- **Python:** Python `3.11.x` (CPU execution supported; 4+ GB RAM recommended)

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/praveen18-git515/Deepfake.git
cd Deepfake

# Create & activate virtual environment
python -m venv .venv
```

```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# CPU-only PyTorch (recommended for local laptops) + project dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

```bash
# Linux / macOS
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Configure Environment & Model Weights

```powershell
Copy-Item .env.example .env
```

Place the verified model `.pth` checkpoints (plus TorchVision backbone cache for `ViT-B/16` / `EfficientNet-B0`) at the paths shown in [Model Specifications](#model-specifications--checkpoint-integrity).

### 3. Launch the Server

```powershell
# Option A: PowerShell launcher
.\run_falsifyx.ps1

# Option B: Direct Python execution
python app/main.py
```

Open **`http://127.0.0.1:5000`** in your browser. Default local development credentials defined in [`config.py`](config.py):

- **Admin:** `admin` / `Admin123!`
- **Standard User:** `user` / `Demo123!`

*(Registering new accounts via `/register` stores Werkzeug-hashed credentials locally inside `instance/users.json`.)*

---

## Operational Rollback Controls

Switch the active image classification head at startup via `FALSIFYX_IMAGE_HEAD_TYPE` without code edits:

```powershell
# Roll back to Phase 13A frozen MLP head (T = 1.7981)
$env:FALSIFYX_IMAGE_HEAD_TYPE = "mlp"
.\run_falsifyx.ps1

# Roll back to Phase 9B linear head (T = 1.0000)
$env:FALSIFYX_IMAGE_HEAD_TYPE = "linear"
.\run_falsifyx.ps1

# Restore promoted Phase 21 default (Phase 9C-2 fine-tuned ViT-B/16)
Remove-Item Env:\FALSIFYX_IMAGE_HEAD_TYPE -ErrorAction SilentlyContinue
.\run_falsifyx.ps1
```

---

## Quality Assurance & Automated Testing

The repository includes **259** `unittest` test cases across **16** modules covering architecture validation, SHA-256 checkpoint integrity, temperature calibration, EXIF orientation, dual-sided cross-verification, persistent storage security, and Flask routing:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

<details>
<summary><b>View all 16 test modules (259 test cases)</b></summary>

| Test Module | Cases | Scope |
| :--- | :---: | :--- |
| [tests/test_inference_pipelines.py](tests/test_inference_pipelines.py) | 59 | Image & video inference pipeline validation |
| [tests/test_model_architectures.py](tests/test_model_architectures.py) | 31 | ViT-B/16 & EfficientNet-B0+GRU structure checks |
| [tests/test_flask_integration.py](tests/test_flask_integration.py) | 25 | End-to-end API routes & auth flow |
| [tests/test_production_promotion.py](tests/test_production_promotion.py) | 17 | Phase 21 promotion & rollback routing |
| [tests/test_entry_routing.py](tests/test_entry_routing.py) | 15 | Public landing vs authenticated routes |
| [tests/test_media_storage.py](tests/test_media_storage.py) | 15 | Persistent media & path-traversal safety |
| [tests/test_user_history_isolation.py](tests/test_user_history_isolation.py) | 15 | Per-user detection history isolation |
| [tests/test_temperature_scaling.py](tests/test_temperature_scaling.py) | 13 | Post-hoc calibration math & validation |
| [tests/test_authentication_persistence.py](tests/test_authentication_persistence.py) | 12 | Registration & hashed credential storage |
| [tests/test_candidate_integration.py](tests/test_candidate_integration.py) | 12 | Candidate checkpoint verification & switching |
| [tests/test_exif_orientation.py](tests/test_exif_orientation.py) | 10 | EXIF orientation normalization checks |
| [tests/test_video_cross_verification.py](tests/test_video_cross_verification.py) | 9 | Video client-server metadata & temporal fusion |
| [tests/test_confidence_and_details.py](tests/test_confidence_and_details.py) | 8 | Single-label verdict & UI payload formatting |
| [tests/test_history_management.py](tests/test_history_management.py) | 8 | History persistence & individual deletion |
| [tests/test_cross_verification.py](tests/test_cross_verification.py) | 5 | Image dual-sided hash/EXIF verification |
| [tests/test_history_page.py](tests/test_history_page.py) | 5 | Dedicated history page template rendering |

</details>

---

## Repository Structure

```text
Deepfake_Detection/
├── app/                    # Flask factory, routes, Jinja2 templates & static CSS/JS
├── configs/                # Class taxonomy, calibration temperatures & portable paths
├── detection/              # Image/video inference pipelines, SHA-256 manager & cross-verification
├── evaluation/             # Logged benchmark CSVs, confusion matrices & JSON summaries
├── models/evaluation/      # Phase 9C image & video evaluation summaries
├── reports/                # Academic project reports (PDF/DOCX), QA audits & UI screenshots
├── tests/                  # 259 unit & integration test cases across 16 files
├── training/               # ViTImageClassifier & EfficientNetGRUVideoClassifier definitions
├── utils/                  # File upload validation & persistent media storage helpers
├── config.py               # Runtime Flask & security configuration
├── requirements.txt        # Python package dependencies
└── run_falsifyx.ps1        # PowerShell development server launcher
```

---

## Limitations & Future Work

- **CPU Inference Latency:** CPU forward passes take ~`0.6s–1.0s` per image or 16-frame clip depending on hardware.
- **Temporal Sampling Resolution:** Video classification samples `16` uniform frames per clip; brief sub-second edits outside sampled frames may receive lower sensitivity.
- **Emerging Generators:** Novel commercial diffusion video/image generators released after dataset curation can shift artifact distributions.
- **Future Directions:** Audio-visual spectrogram synchronization checking, ONNX/TensorRT INT8/FP16 export for edge inference, and analyst-feedback active learning loops.

---

## Academic Declaration & License

Developed as a capstone project for the **Master of Computer Applications (MCA)** degree. All architecture details, evaluation metrics, and test counts are traced directly to verified repository records. Released under the [MIT License](LICENSE).
