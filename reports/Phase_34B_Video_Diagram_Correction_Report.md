# FalsifyX — Phase 34B: Video Architecture Diagram Correction Report

**Project Title:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Phase:** 34B — Correct Video Architecture Diagram  
**Mode:** Controlled Documentation Asset Correction  
**Execution Timestamp:** 2026-11-12T22:56:00+05:30  
**Status:** COMPLETE (SVG Updated, PNG Rendered and Visually Verified)  
**Output Assets:**  
- `reports/evidence/phase34/diagrams/05_efficientnet_gru_architecture.svg`
- `reports/evidence/phase34/diagrams/05_efficientnet_gru_architecture.png`

---

## 1. Executive Summary

Phase 34B was commissioned to correct the visual architecture diagram for the video detection model following the empirical reconciliation established in **Phase 34A** (`reports/Phase_34A_Video_Architecture_Reconciliation_Report.md`). 

The original Phase 34 diagram erroneously depicted the temporal model as bidirectional and displayed historical parameter counts from Phase 14 (1,181,955 params, omitting Layer 1) instead of the genuine 2-layer stacked unidirectional GRU implemented in `training/video/video_model.py` and saved in `models/trained/phase9b/video/best_video_temporal.pth`.

Under strict controlled asset management rules:
1. Only the target diagram files (`05_efficientnet_gru_architecture.svg` and `05_efficientnet_gru_architecture.png`) and this phase report were modified.
2. Production code, model checkpoints, datasets, manifests, and previous phase reports remained strictly untouched.
3. The SVG source was authored first with exact parameter accounting and styling, and the raster PNG was rendered directly from the updated SVG using headless Google Chrome (`Chrome/157.0.8103.78`) at 1400 × 900 resolution.
4. Both vector and raster assets were programmatically and visually verified to ensure 100% agreement with the Phase 34A ground truth.

---

## 2. Pre-Correction Audit vs. Post-Correction Truth

| Architecture Property | Pre-Correction Diagram (Phase 34) | Post-Correction Verified Diagram (Phase 34B) | Empirical Ground Truth (Phase 34A) | Compliance Status |
| :--- | :--- | :--- | :--- | :---: |
| **Backbone Model** | EfficientNet-B0 (Frozen: 4.01M) | EfficientNet-B0 (Frozen: 4,007,548 params) | `models.efficientnet_b0(IMAGENET1K_V1)` (4,007,548 params, 0 trainable) | **VERIFIED** |
| **Input Sequence** | 16 Equidistant Frames | 16 Equidistant Frames (`[16, 3, 224, 224]`) | OpenCV uniform sampling, 16 frames | **VERIFIED** |
| **Spatial Output** | $S \in \mathbb{R}^{1 \times 16 \times 1280}$ | $S \in \mathbb{R}^{1 \times 16 \times 1280}$ | Cached in `efficientnet_b0_features.pt` | **VERIFIED** |
| **GRU Directionality** | **Bidirectional (`bidirectional=True`)** | **Unidirectional (`bidirectional=False`)** | `nn.GRU(..., bidirectional=False)` (Forward only) | **CORRECTED** |
| **GRU Stack Depth** | 2 Layers | 2 Stacked Layers (Dropout = 0.2) | `num_layers=2, dropout=0.2` | **VERIFIED** |
| **GRU Layer 0 Params** | 1,181,955 params (misleading label) | **1,181,184 parameters** | $3 \times (1280 \times 256 + 256^2 + 2 \times 256) = 1,181,184$ | **CORRECTED** |
| **GRU Layer 1 Params** | *Omitted from diagram* | **394,752 parameters** | $3 \times (256 \times 256 + 256^2 + 2 \times 256) = 394,752$ | **CORRECTED** |
| **Total GRU Params** | 1,181,955 params | **1,575,936 parameters** | $1,181,184 + 394,752 = 1,575,936$ | **CORRECTED** |
| **Temporal Pooling** | "Temporal Context Pooling" | **`gru_out[:, -1, :]` (Terminal State)** | Final timestep $t=16$ slice `gru_out[:, -1, :]` | **CORRECTED** |
| **Classification Head** | `Linear(256, 3)` (771 params) | `Dropout(0.2) + Linear(256, 3)` (771 params) | `nn.Sequential(Dropout(0.2), Linear(256, 3))` | **VERIFIED** |
| **Temperature Scaling**| $T = 1.0$ | $T = 1.0$ (Unscaled logits) | `calibrate_logits(..., temperature=1.0)` | **VERIFIED** |
| **Trained Temporal Params** | 1,182,726 params | **1,576,707 parameters** | Checkpoint state dict total: 1,576,707 weights | **CORRECTED** |
| **Total Model Params** | 5,189,503 params | **5,584,255 parameters** | $4,007,548 + 1,576,707 = 5,584,255$ | **CORRECTED** |
| **Active Checkpoint** | `models/best_video_model.pth` | `models/trained/phase9b/video/best_video_temporal.pth` | 18.06 MB, SHA-256: `335287bd...1717aee6` | **CORRECTED** |

---

## 3. Mathematical Parameter Ledger

Every parameter depicted in the corrected diagram is derived from exact PyTorch tensor equations:

### A. Spatial Feature Extractor (Backbone)
$$\text{Backbone} = \text{torchvision.models.efficientnet\_b0}(\text{weights}=\text{IMAGENET1K\_V1})$$
- All weights frozen via `param.requires_grad = False`.
- Total backbone parameters: **4,007,548** (0 trainable at runtime).

### B. Recurrent Sequential Model (2-Layer Unidirectional GRU)
Each GRU layer contains 3 reset, update, and new gate linear projections ($W_{ih}$, $W_{hh}$) plus corresponding input and hidden biases ($b_{ih}$, $b_{hh}$):
$$\text{Params}(\text{GRU Layer}) = 3 \times \left( d_{\text{in}} \cdot d_{\text{hidden}} + d_{\text{hidden}}^2 + d_{\text{hidden}} + d_{\text{hidden}} \right)$$

1. **Layer 0 ($d_{\text{in}} = 1280, d_{\text{hidden}} = 256$):**
   $$W_{ih}^{(0)}: 3 \times (256 \times 1280) = 983,040$$
   $$W_{hh}^{(0)}: 3 \times (256 \times 256) = 196,608$$
   $$b_{ih}^{(0)}: 3 \times 256 = 768$$
   $$b_{hh}^{(0)}: 3 \times 256 = 768$$
   $$\text{Total Layer 0} = 983,040 + 196,608 + 768 + 768 = \mathbf{1,181,184} \text{ parameters}$$

2. **Layer 1 ($d_{\text{in}} = 256, d_{\text{hidden}} = 256$):**
   $$W_{ih}^{(1)}: 3 \times (256 \times 256) = 196,608$$
   $$W_{hh}^{(1)}: 3 \times (256 \times 256) = 196,608$$
   $$b_{ih}^{(1)}: 3 \times 256 = 768$$
   $$b_{hh}^{(1)}: 3 \times 256 = 768$$
   $$\text{Total Layer 1} = 196,608 + 196,608 + 768 + 768 = \mathbf{394,752} \text{ parameters}$$

3. **Total GRU Parameters:**
   $$\text{Total GRU} = 1,181,184 + 394,752 = \mathbf{1,575,936} \text{ parameters}$$

### C. Classification Head
$$\text{Linear}(256, 3) = \text{weight}: [3, 256] + \text{bias}: [3] = 768 + 3 = \mathbf{771} \text{ parameters}$$
$$\text{Dropout}(p=0.2) = 0 \text{ parameters}$$

### D. System Totals
$$\text{Trained Temporal Parameters (Checkpoint)} = 1,575,936 + 771 = \mathbf{1,576,707} \text{ parameters}$$
$$\text{Total Video Model Parameters} = 4,007,548 + 1,576,707 = \mathbf{5,584,255} \text{ parameters}$$

---

## 4. Visual Layout and Design Features

The updated diagram maintains the established academic dark-mode palette and typography:

1. **Header Banner:**
   - Primary Title: `FalsifyX — EfficientNet-B0 + 2-Layer GRU Architecture`
   - Subtitle: `Spatial-Temporal Video Deepfake Detection: 4,007,548 Frozen Backbone + 1,576,707 Trained Parameters (Total: 5,584,255)`
2. **Left Panel — Spatial Feature Extractor (Sky Blue `#38bdf8` Accent):**
   - Video ingestion and 16 equidistant frame extraction via OpenCV.
   - EfficientNet-B0 compound scaling stages (Stage 1 to Stage 7) with Squeeze-and-Excitation (SE) attention.
   - Global Average Pooling (`nn.AdaptiveAvgPool2d((1, 1))`) yielding per-frame feature vectors $f_t \in \mathbb{R}^{1280}$.
   - Sequence output $S \in \mathbb{R}^{1 \times 16 \times 1280}$ matching precomputed feature cache `efficientnet_b0_features.pt`.
3. **Right Panel — Temporal Aggregator & Head (Purple `#c084fc` / Emerald `#34d399` Accents):**
   - Distinct sub-box for **Unidirectional GRU — Layer 0** (1,181,184 params, input 1280, hidden 256).
   - Distinct sub-box for **Unidirectional GRU — Layer 1** (394,752 params, input 256, hidden 256, dropout 0.2).
   - Prominent subtotal callout box: `Total GRU Parameters: 1,181,184 (L0) + 394,752 (L1) = 1,575,936 parameters`.
   - Distinct sub-box for **Temporal Terminal State Pooling** (`gru_out[:, -1, :]`).
   - Distinct sub-box for **Classification Head & Temperature Scaling** (`Dropout(0.2) + Linear(256, 3)`, 771 params, $T=1.0$).
   - Full Parameter & Metric Ledger displaying verified 92.00% canonical accuracy, 0.9818 ROC-AUC, 18.1 MB checkpoint size, and SHA-256 fingerprint.

---

## 5. Verification and Validation Results

All 8 Phase 34B verification criteria were tested and satisfied:

| # | Verification Criterion | Validation Mechanism | Result | Status |
|---|------------------------|----------------------|--------|:------:|
| 1 | **Pre-edit Inspection** | Full text and binary inspection of original SVG and PNG | Completed prior to modification | **PASS** |
| 2 | **SVG-First Workflow** | Authored XML SVG source, validated syntax, then invoked headless Chrome | Generated valid SVG (10,892 bytes) | **PASS** |
| 3 | **Visual Readability** | Rendered PNG viewed via direct image inspection tool | Clean text contrast, zero overlapping glyphs | **PASS** |
| 4 | **SVG / PNG Parity** | Chrome rendered PNG directly from SVG DOM at 1400 × 900 | 100% visual and semantic parity | **PASS** |
| 5 | **Parameter Sums** | Verified `1,181,184 + 394,752 = 1,575,936`, `+ 771 = 1,576,707`, `+ 4,007,548 = 5,584,255` | Exact match in SVG and PNG | **PASS** |
| 6 | **Zero Bidirectional Terms** | Automated case-insensitive regex search for `bidirectional`, `bigru`, `bi_gru` | Exactly 0 occurrences found | **PASS** |
| 7 | **Audit Recording** | File paths, sizes, dimensions, and cryptographic hashes logged | Fully documented in Section 6 | **PASS** |
| 8 | **Zero Failure Fallback** | Export succeeded cleanly (Chrome exit code 0); no stale PNG retained | New PNG successfully created | **PASS** |

---

## 6. Updated Deliverables Inventory

The corrected assets are saved in `reports/evidence/phase34/diagrams/`:

```text
reports/evidence/phase34/diagrams/
├── 05_efficientnet_gru_architecture.svg    (Vector SVG,     10,892 bytes)
└── 05_efficientnet_gru_architecture.png    (1400 × 900,    167,388 bytes)
```

### Exact Cryptographic Hashes:

| Deliverable Asset | File Format | Resolution / Geometry | Size | SHA-256 Checksum |
| :--- | :---: | :---: | :---: | :--- |
| `05_efficientnet_gru_architecture.svg` | Scalable Vector Graphics (XML) | Vector (`viewBox="0 0 1400 900"`) | 10,892 bytes | `5b65c72471bb73b274f3d6440aa2cd16edc824ed229e3400e3e7d4da988d2703` |
| `05_efficientnet_gru_architecture.png` | Raster Graphics (PNG) | 1400 × 900 pixels (TrueColor 24-bit) | 167,388 bytes | `f9e9ad689078cbb810070886bbc47a4c3e1609f1a58ae99e1203f38de313e8f5` |

---

## 7. Traceability Matrix Across Phases

| Phase | Asset / Report Reference | Video GRU Direction | Video Total Parameters | Trained Parameters | Status / Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 14** | `Phase_14_Production_Application_Validation_Report.md` | Bidirectional | 5,189,503 | 1,181,955 | Historical baseline (1-layer GRU count) |
| **Phase 32** | `Phase_32_Environment_and_Model_Performance_Verification_Report.md` | Bidirectional | 6,432,667 | 2,425,119 | Theoretical calculation error (Errata documented in 34A) |
| **Phase 34** | `Phase_34_Final_Visual_Evidence_Report.md` (Original Diagrams) | Bidirectional | 5,189,503 | 1,182,726 | Carried over Phase 14 label (Superseded by 34B) |
| **Phase 34A**| `Phase_34A_Video_Architecture_Reconciliation_Report.md` | **Unidirectional** | **5,584,255** | **1,576,707** | **Empirical ground truth establishing 100% parameter accuracy** |
| **Phase 34B**| `05_efficientnet_gru_architecture.svg` & `.png` | **Unidirectional** | **5,584,255** | **1,576,707** | **Final corrected academic visual evidence asset** |

---

## 8. Conclusion

Phase 34B is successfully concluded. The video architecture diagram is now 100% synchronized with the active PyTorch implementation, checkpoint weights, and Phase 34A audit findings. All bidirectional claims have been expunged, parameter calculations are fully transparent down to individual gate dimensions, and the resulting visual assets are verified ready for direct embedding into the final MCA project dissertation and academic presentation.

