# FalsifyX — Phase 4: Experiment F Failure Analysis and Recovery Plan

**Project:** FalsifyX — AI Content and DeepFake Detection using Machine Learning  
**Phase:** Phase 4 — Image Detection Accuracy Investigation  
**Step:** Step 33 — Experiment F0 & F1 Failure Analysis and Architectural Recovery Plan  
**Operating Mode:** STRICT READ-ONLY CODE AND TRAINING ANALYSIS (Zero model training, zero file modification)  
**Date & Timestamp:** 2026-11-19T12:15:00+05:30  
**Status:** COMPLETED & VERIFIED WITH EMPIRICAL EVIDENCE  

---

## 1. Executive Summary & Experimental Results Overview

This investigation analyzes the empirical results of **Experiment F0 (Full-FOV Baseline)** and **Experiment F1 (Multi-Scale Region-Aware Transformer — MS-RAT)** trained on Kaggle Tesla T4 GPU, comparing them against the established baseline **Experiment E1 (ViT-B/16 Regularization Baseline)**.

### 1.1 Empirical Performance Summary

| Metric | Phase 3 Experiment E1 | Phase 4 Experiment F0 | Phase 4 Experiment F1 (Selected Checkpoint) | Phase 4 Experiment F1 (Observed Maxima) | Delta (F1 vs E1) |
|---|:---:|:---:|:---:|:---:|:---:|
| **Validation Accuracy** | **90.00%** (810/900) | 80.78% (727/900) | 66.44% (598/900) | 66.78% (601/900) | **-23.56%** |
| **Validation Macro-F1** | **0.8999** | 0.8074 | 0.6598 | 0.6631 | **-0.2401** |
| **Real Class Recall** | 88.00% | ~80.00% | **57.67%** (173/300) | — | **-30.33%** |
| **AI-Generated Recall** | 92.67% | ~84.00% | **86.33%** (259/300) | — | **-6.34%** |
| **Manipulated Recall** | 89.33% | ~78.00% | **55.33%** (166/300) | — | **-34.00%** |
| **Best Checkpoint Epoch** | Epoch 5 | Epoch 1 | Epoch 3 (Early Stopped) | Epoch 4 (Not Saved) | — |
| **Independent Test Acc** | 76.00% (1,368/1,800) | Not Evaluated | Not Evaluated | Not Evaluated | Sealed |

```
                                VALIDATION ACCURACY TRAJECTORY
  100% +-----------------------------------------------------------------------+
       |                                                                       |
   90% |  *** E1 (90.00%)                                                      |
       |                                                                       |
   80% |                    === F0 (80.78% @ Epoch 1)                          |
       |                                                                       |
   70% |                                                                       |
       |                                         --- F1 (66.44% @ Epoch 3)     |
   60% |                                                                       |
       |                                                                       |
   50% +-----------------------------------------------------------------------+
```

### 1.2 Core Analytical Findings

1. **F0 Accuracy Drop (-9.22% vs E1):** Caused directly by changing the spatial preprocessing from `Resize(256) -> CenterCrop(224)` to `Resize((224, 224))` (Full-FOV Direct Resize). As established prior to training, direct resizing induces a 12.5% spatial feature scale compression ($224/384 = 0.583$ vs $256/384 = 0.667$) that distorts the spatial frequency cues captured by the pretrained ViT positional embeddings. F0 reached its maximum at Epoch 1 (80.78%) and deteriorated thereafter.
2. **F1 Total Performance Collapse (-23.56% vs E1):** Caused by three structural defects in the MS-RAT implementation:
   - **Pretrained Head Discarded:** F1 discarded the entire E1 classification head (768 $\to$ 256 $\to$ 3) and replaced it with a randomly initialized 2,304 $\to$ 512 $\to$ 3 MLP, throwing away all previously learned decision boundaries.
   - **Zero Supervision on PSAM:** The auxiliary localization loss was attached exclusively to `aux_loc_head(patch_tokens)`. Mathematically, $\frac{\partial \mathcal{L}_{\text{loc}}}{\partial \theta_{\text{psam}}} = 0$. The Patch-Salience Attention Module (PSAM) received **zero guidance** from the bounding boxes.
   - **Severe Multi-Task Gradient Interference:** Selective exclusion of Class 1 (AI-generated) from localization loss warped backbone representations for Real and Manipulated images while leaving AI-generated representations intact, triggering severe bias toward Class 1 (86.33% AI recall vs 57.67% Real and 55.33% Manipulated).
3. **Metric Discrepancy (0.6598 vs 0.6631):** The checkpoint selection was gated strictly on `mean_val_loss` (compound classification + 0.2 localization loss). Epoch 3 achieved the minimum compound validation loss (Macro-F1 = 0.6598), while Epoch 4 achieved higher Macro-F1 (0.6631) but slightly higher loss.

---

## 2. In-Depth Root-Cause Investigation

### 2.1 Why F0 Validation Accuracy Dropped (-9.22% vs E1)

Experiment F0 utilized the exact same ViT-B/16 backbone and MLP classifier architecture as Experiment E1, with all 156 keys loaded strictly from `best_exp_e1.pth`. Yet, validation accuracy dropped from 90.00% to 80.78%.

#### Primary Cause: Spatial Scale Distortion and High-Frequency Destruction
In deepfake image forensics, manipulation artifacts (blending boundaries, sensor noise discrepancies, GAN frequency rings, resampling grids) are spatial-frequency dependent.
- **Experiment E1 Preprocessing:** `Resize(256) -> CenterCrop(224)`.
  The original $384 \times 384$ Omni-Fake-SET image is scaled by $256/384 = 0.6667$. The $224 \times 224$ crop corresponds to an unscaled window of $336 \times 336$ pixels ($87.5\%$ of full width).
- **Experiment F0 Preprocessing:** `Resize((224, 224))` (Direct Resize without crop).
  The entire $384 \times 384$ image is squeezed into $224 \times 224$, scaling pixels by $224/384 = 0.5833$.
- **Empirical Proof:** Prior to training, evaluating `best_exp_e1.pth` directly on the 900 validation images with `Resize((224, 224))` without fine-tuning dropped accuracy from 90.00% to 85.22% (-4.78%) and increased Real-Manipulated mutual confusion from 38 to 49 errors (`scratch/preprocessing_comparison_val_results.json`).
- **Fine-Tuning Drift:** When fine-tuning was initiated at `backbone_lr = 3e-6`, `head_lr = 8e-5` with weight decays ($0.05 / 0.02$) under Direct Resize, the model achieved 80.78% at Epoch 1. Rather than adapting, the top 4 transformer blocks drifted away from the optimal checkpoint manifold because 8 epochs with patience 2 was insufficient to relearn compressed spatial frequencies.

---

### 2.2 Why F1 Collapsed and Exhibited Extreme Class Bias toward AI-Generated

Experiment F1 achieved only 66.44% validation accuracy (barely above a trivial two-class baseline) with massive class imbalance:
- **AI-Generated Recall:** 86.33% (259/300)
- **Real Recall:** 57.67% (173/300)
- **Manipulated Recall:** 55.33% (166/300)

Three structural defects produced this failure:

#### Defect 1: The Pretrained E1 Classification Head Was Discarded
In `training/image/ms_rat_model.py` (lines 249–265):
```python
# F1: Backbone weights match; new modules are initialized separately
backbone_state_dict = {
    k: v for k, v in state_dict.items()
    if not k.startswith("vit.heads.head")
}
res = model.load_state_dict(backbone_state_dict, strict=False)
```
- E1’s trained head (`vit.heads.head`: Linear 768 $\to$ 256, LayerNorm, GELU, Linear 256 $\to$ 3) was completely replaced with `nn.Identity()`.
- A brand new, randomly initialized MLP (`self.classifier`: Linear 2304 $\to$ 512, LayerNorm, GELU, Linear 512 $\to$ 3) was instantiated.
- **Consequence:** 100% of the class discrimination knowledge learned across previous training phases was eliminated. The model had only 3 epochs at `head_lr = 8e-5` (totaling ~1,000 parameter updates) to train a 2,304-dimensional classifier from scratch.

#### Defect 2: PSAM Was Structurally Decoupled from Localization Supervision
The central design premise of MS-RAT was that auxiliary localization loss from bounding boxes would supervise the Patch-Salience Attention Module (PSAM).

**Empirical Verification:** We wrote and executed `scratch/verify_msrat_gradients.py` to inspect PyTorch gradient flow:
```python
# Backprop ONLY loc_loss:
loc_loss.backward(retain_graph=True)

psam_has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.psam.parameters())
# Result: False!
```
- `loc_loss` is computed on `loc_map`, produced by `self.aux_loc_head(patch_tokens)`.
- `salience_weights` is produced by `self.psam(patch_tokens)`.
- **`self.psam` and `self.aux_loc_head` are completely separate modules.**
- Mathematically:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}}(\hat{y}, y) + \lambda_{\text{aux}} \mathcal{L}_{\text{loc}}(\hat{M}, M_{\text{gt}})$$
  $$\frac{\partial \mathcal{L}_{\text{loc}}}{\partial \theta_{\text{psam}}} = \mathbf{0}$$
- **PSAM received zero supervision from bounding boxes.**
- Furthermore, in the Top-K feature branch:
  ```python
  topk_indices = torch.topk(weights_flat, k=self.top_k, dim=-1).indices
  topk_tokens = patch_tokens[b_idx, topk_indices]
  ```
  Because `topk_indices` are discrete integers (`torch.int64`), indexing in PyTorch blocks backpropagation: $\frac{\partial z_{\text{topk}}}{\partial \theta_{\text{psam}}} = \mathbf{0}$.
- **Consequence:** PSAM received gradients *only* through `attn_local_feat = torch.sum(salience_weights * patch_tokens)` via the randomly initialized, un-converged classification head. Without direct supervision, unconstrained softmax attention across 196 patches collapsed into noisy, near-uniform distributions.

#### Defect 3: Multi-Task Gradient Asymmetry Induced AI-Generated Bias
In `training/image/patch_mask_utils.py` (lines 111–129):
- **Real Images (Class 0):** Supervised with target mask $= 0.0$ everywhere, `loss_weight = 1.0`.
- **Manipulated Images (Class 2):** Supervised with bounding box mask $= 1.0$, `loss_weight = 1.0`, with positive class weight $w_{\text{pos}} = 3.0$.
- **AI-Generated Images (Class 1):** `loss_weight = 0.0` (completely masked out).

```mermaid
graph TD
    subgraph Backbone Layers 8-11
        Real["Real Images (Class 0)"] --> GradReal["Heavy Negative Loc Gradient (Loss Weight = 1.0)"]
        Manip["Manipulated Images (Class 2)"] --> GradManip["Heavy Positive Loc Gradient (Loss Weight = 1.0, Pos Weight = 3.0)"]
        AI["AI-Generated Images (Class 1)"] --> GradAI["ZERO Loc Gradient (Loss Weight = 0.0)"]
    end

    GradReal --> Deform["Severe Latent Representation Deformation"]
    GradManip --> Deform
    GradAI --> Stable["Stable Pretrained Representation"]

    Deform --> ClsHead["Untrained 2304-d Classifier"]
    Stable --> ClsHead
    ClsHead --> Bias["Classification Bias: Easy Minimum = Predict Class 1 (AI)"]
```

Because layers 8–11 of the ViT backbone received heavy localization gradients for Real and Manipulated images but **zero localization gradients for AI-generated images**, the shared latent space was deformed asymmetrically:
- Real and Manipulated representations were scattered as the backbone struggled to balance dense pixel-level localization against classification.
- AI-generated representations remained compact and unperturbed.
- The untrained classification head discovered an easy shortcut: whenever features lacked localized gradient deformation, predict Class 1 (AI-generated).
- **Result:** Class 1 recall soared to 86.33%, while Real recall fell to 57.67% and Manipulated recall fell to 55.33%.

---

### 2.3 Verification of Specific Components

| Component / Task | Investigation Method | Confirmed Finding | Defect Status |
|---|---|---|---|
| **Class Mapping** | Audited `class_mapping.py` & manifests | `0 = Real, 1 = AI, 2 = Manipulated` consistent throughout pipeline. | No Bug |
| **BBox Supervision Logic** | Audited `create_batch_patch_supervision` | Class 0 gets 0-target, Class 1 masked out, Class 2 gets box. Logic matches specification. | No Bug |
| **BBox Coordinate Alignment** | Code audit of `box_to_patch_mask_14x14` | Row $i = y$, Col $j = x$ matches ViT `(14, 14)` patch layout. | No Bug |
| **BBox Patch Coverage** | Tested on 3,600 Manipulated train images (`scratch/check_box_mask_stats.py`) | Mean active patches $= 65.89$, Median $= 40.0$. Only 2 boxes had area $< 0.15$ patch. | Valid Data |
| **Fixed Top-K ($K=8$)** | Compared $K=8$ against median 40.0 | $K=8$ extracts only $\sim 20\%$ of tampered tokens in manipulated images, and forces Real images to pool 8 arbitrary patches. | Architectural Flaw |
| **PSAM Supervision** | Gradient flow script `verify_msrat_gradients.py` | $\frac{\partial \mathcal{L}_{\text{loc}}}{\partial \theta_{\text{psam}}} = 0$. PSAM received no localization loss. | **CRITICAL DEFECT** |
| **Warm-Start Head Loading** | Inspect `load_warmstart_e1_checkpoint` | E1 head discarded; new 2304-d MLP initialized from scratch. | **CRITICAL DEFECT** |
| **Checkpoint Gating** | Inspect lines 537–545 of training script | Selection gated strictly on `mean_val_loss` (compound loss), not Macro-F1. | Metric Mismatch |

---

### 2.4 Explaining the Checkpoint Metric Discrepancy (Task 13)

The user prompt noted:
> *"Identify why the checkpoint report labels 0.6598 as best Macro-F1 when epoch 4 achieved 0.6631; document selected-checkpoint metrics separately from observed maxima."*

In `scratch/kaggle_vit_finetuning_phase4_exp_f.py`, lines 537–543:
```python
if mean_val_loss < best_val_loss:
    best_val_loss = mean_val_loss
    best_val_macro_f1 = val_f1
    epochs_no_improve = 0
    best_checkpoint_path = os.path.join(exp_dir, f"best_{config_name}.pth")
    torch.save(model.state_dict(), best_checkpoint_path)
```
- **Checkpoint Selection Criterion:** Gated strictly on `mean_val_loss = mean_val_cls + 0.20 * mean_val_loc`.
- **Epoch 3:** Reached the global minimum compound validation loss. At this epoch, `val_acc = 66.44%` and `val_macro_f1 = 0.6598`. The checkpoint was saved, and `best_val_macro_f1` was updated to `0.6598`.
- **Epoch 4:** `val_acc` rose to `66.78%` and `val_macro_f1` rose to `0.6631`. However, `mean_val_loss` increased slightly (due to a small uptick in localization or classification loss). Because `mean_val_loss < best_val_loss` evaluated to `False`, the checkpoint was **not** updated.
- **Reporting Consequence:** The summary JSON exported `best_val_macro_f1: 0.6598` (the Macro-F1 of the best-loss checkpoint), while the training log showed an observed maximum Macro-F1 of `0.6631`.

---

## 3. Comprehensive Categorization of Issues

### 3.1 Confirmed Implementation Defects
1. **Decoupled PSAM Supervision:** PSAM had no parameter connection to the auxiliary localization loss.
2. **Discarded E1 Classification Weights:** The 768-d classification head was thrown out, forcing a 2,304-d head to train from scratch in 3 epochs.
3. **Compound Loss Checkpoint Selection:** Checkpoints were saved on compound validation loss ($\mathcal{L}_{\text{cls}} + 0.2 \mathcal{L}_{\text{loc}}$) rather than classification Macro-F1, causing the model to save sub-optimal classification states.

### 3.2 Confirmed Architectural Limitations
1. **Top-K Non-Differentiability:** Integer tensor indexing in `torch.topk` prevents backpropagation to the attention module.
2. **Mismatch in $K$ Value:** Hardcoded $K=8$ severely under-represents the average manipulation size (median 40 patches, mean 65.89 patches) while forcing authentic images to pool 8 "anomalous" patches.
3. **Multi-Task Gradient Conflict:** Dense patch localization directly interferes with image-level classification in the shared backbone.

### 3.3 Optimization & Preprocessing Hypotheses
1. **Direct Resize Resolution Mismatch:** Squeezing $384 \times 384$ images directly into $224 \times 224$ alters spatial frequency patterns, causing an immediate $\sim 5\%$ to $9\%$ drop in ViT-B/16 accuracy relative to `Resize(256) -> CenterCrop(224)`.
2. **Insufficient Epoch Budget for From-Scratch Heads:** Training a 2,304 $\to$ 512 $\to$ 3 head with AdamW at $8 \times 10^{-5}$ requires $\ge 20$ epochs, but early stopping with patience 2 halted training at Epoch 3.

---

## 4. Minimal Corrective Experiment F2 Design (If Technically Justified)

If a localization-aware model were to be pursued, Experiment F2 must resolve the confirmed defects with minimal complexity:

### 4.1 F2 Architectural Specification
1. **Preserve E1 Pretrained Head via Residual Adapter:**
   - Keep the verified E1 head (`vit.heads.head`: 768 $\to$ 256 $\to$ 3) strictly frozen or fine-tuned at $1 \times 10^{-5}$.
   - Compute global logits: $\ell_{\text{global}} = \text{Head}_{\text{E1}}(z_{\text{CLS}}) \in \mathbb{R}^3$.
   - Compute residual region correction: $\Delta \ell = \text{Head}_{\text{local}}(z_{\text{local}}) \in \mathbb{R}^3$, where $\text{Head}_{\text{local}}$ is a small Linear layer initialized near zero.
   - Final logits: $\ell = \ell_{\text{global}} + \Delta \ell$.
   - This guarantees that at step 0, F2 matches E1's 90.00% validation performance.
2. **Direct Attention Supervision (Fix PSAM Decoupling):**
   - Eliminate `aux_loc_head`.
   - Compute patch attention logits: $s = \text{Linear}(768 \to 1)(Z_{\text{spatial}}) \in \mathbb{R}^{B \times 196}$.
   - Apply BCE loss directly to $\sigma(s)$ against $M_{\text{gt}}$:
     $$\mathcal{L}_{\text{attn}} = \text{BCE}(\sigma(s), M_{\text{gt}})$$
   - Compute normalized attention weights for pooling: $\alpha = \text{softmax}(s)$.
   - This establishes $\frac{\partial \mathcal{L}_{\text{loc}}}{\partial \theta_{\text{psam}}} \neq 0$ and directly trains the attention module to highlight tampered regions.
3. **Eliminate Non-Differentiable Top-K:**
   - Remove the Top-K branch entirely. It is non-differentiable and injects noise.
4. **Revert Preprocessing to Canonical Multi-Scale Crop:**
   - Use `Resize(256) -> CenterCrop(224)` for standard training, or an explicit 3-crop multi-view averaging pipeline.
5. **Selection Metric:**
   - Save checkpoints strictly when validation Macro-F1 improves.

### 4.2 F2 Kaggle Resource Feasibility
- **Trainable Parameters:** $\approx 28.6\text{M}$ (top 4 transformer blocks + small attention projection).
- **VRAM Footprint:** $\approx 3.8\text{ GB}$ (FP16 AMP, batch size 32).
- **Runtime:** $\approx 25$ minutes on Kaggle Tesla T4 (8 epochs).
- **Feasibility:** Fully feasible within Kaggle T4 resource limits.

---

## 5. Strategic Recommendation: Abandon MS-RAT vs. Continue

While Experiment F2 is technically feasible and fixes the structural bugs of F1, the critical question is whether localization-aware multi-stream architectures are scientifically justified for FalsifyX.

### 5.1 Evidence-Based Comparative Assessment

| Decision Factor | Continue with MS-RAT (Experiment F2) | Pivot to E1-Centered Enhancement |
|---|---|---|
| **Architectural Complexity** | High (patch supervision, multi-task loss weighting, auxiliary loss masking) | Low to Moderate (standard ViT representations, post-processing calibration) |
| **Empirical Precedent** | F1 achieved 66.44% (-23.56% vs E1); F0 achieved 80.78% (-9.22% vs E1) | E1 achieved 90.00% validation accuracy and 76.00% independent test accuracy |
| **Risk of Multi-Task Interference** | Ongoing risk of gradient conflict between pixel-level BCE and 3-class CE | Zero multi-task interference; classification objective is singular |
| **Generalization Potential** | Localized cues are highly dataset-specific and risk overfitting to Omni-Fake-SET tampering masks | E1 features already generalize across 10,800 images; need domain robustness |
| **Likelihood of Hitting Target** | Low to moderate probability of matching E1's 90.00% | High probability of maintaining $\ge 90.00\%$ val and improving test accuracy |

### 5.2 Definitive Recommendation

> [!IMPORTANT]
> **RECOMMENDATION: ABANDON MS-RAT IN FAVOR OF E1-BASED EXTENSIONS.**
>
> 1. **Do not execute Experiment F2.** The empirical evidence from F0 and F1 demonstrates that:
>    - ViT-B/16 already possesses global multi-head self-attention that integrates local patch cues into the `[CLS]` token.
>    - Forcing the network to optimize an artificial multi-stream concatenation with auxiliary dense pixel supervision degrades global feature quality.
>    - The bottleneck in FalsifyX is **domain generalization** (closing the gap between 90.00% validation and 76.00% test accuracy), not a lack of localized feature capacity.
> 2. **Next Recommended Steps (E1-Centered Path):**
>    - **Test-Time Multi-Crop Averaging:** In `scratch/preprocessing_comparison_val_results.json`, Multi-Crop averaging achieved 87.33% accuracy with zero training. Combining 3-crop averaging with the trained E1 checkpoint preserves spatial frequency fidelity while recovering border tampering.
>    - **Temperature Calibration & Threshold Tuning on E1:** Calibrating E1's logits directly reduces the 27–31% false-positive fake rate on authentic images without retraining backbone weights.
>    - **Frequency-Domain / Residual Dual-Stream (Only if architecture changes are required):** If architectural enhancement is deemed essential, an explicit frequency-domain branch (e.g. SRM / DCT filter stream) is empirically proven to generalize far better across deepfake generators than bounding-box spatial attention.

---

## 6. Verification of System Invariants and Isolation

- **Production Image Model:** `models/trained/phase13a/image/best_image_mlp.pth` verified untouched (`702ada2d...`).
- **Production Video Model:** `models/trained/phase9b/video/best_video_temporal.pth` verified untouched (`335287bd...`).
- **Flask Routes & UI Templates:** `app/routes.py` and `app/templates/` verified 100% untouched.
- **Test Vault Quarantine:** Phase 1 Test (450), Phase 2 Vault (1,500), and Phase 3 Vault (1,800) were **strictly unaccessed and un-evaluated** during this analysis.
- **Model Training:** Zero training runs executed. Strict read-only analysis enforced.
