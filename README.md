# PixelPlay '27 — Leonida Blackout: Satellite Tile Restoration

**Final Selected Model:** `V4 Restormer` (5-channel Prefill + Blind FFT Gaussian Notch + Physics-Matched Synthetic Training + D4 8× TTA)  
**Kaggle Public Leaderboard Score:** **`0.84588`** (`+0.03988` over baseline `NAFNet-SIDD-w32` at `0.80600`)  
**Metric:** `0.60 × FSIMc + 0.40 × MS-SSIM (4-scale RGB)`  
**Model Checkpoint (`best_restormer.pt`, 99.8 MB):** `<PASTE_PUBLIC_GOOGLE_DRIVE_OR_HUGGINGFACE_LINK_HERE>`

---

## 1. Overview & Key Finding

PixelPlay '27 tasks participants with restoring `128×128` RGB corrupted satellite tiles (`train/stage2/`) back to clean references (`train/stage1/`), evaluated on `3,000` test tiles (`1,000` Public LB / `2,000` Private LB).

Early experiments revealed a severe **train-to-test domain shift**: a baseline `NAFNet-SIDD-w32` reached `0.900` on local validation (`stage2 → stage1`) but dropped to `0.80600` on the Public Leaderboard. Quantitative auditing of `test/` vs `train/stage2/` showed test tiles suffer from:
- Stronger cool-blue linear haze (`B − R = -5.6`, `sat = 41.3` vs `stage2` `-16.8`, `56.5`, clean `stage1` `-26.2`, `76.8`).
- Post-line blue-tinted veil lifting dead black rows above zero.
- **2.7× higher moiré frequency** (`r p50 = 36.6` vs `13.4`).
- Stronger directional/anisotropic blur, mild JPEG (`Q ≈ 72–90`), and per-tile R/B chromatic aberration (`±3.2 px`).

Closing that domain gap via **deterministic Stage-1 prefill + blind FFT notch filtering**, **physics-matched synthetic corruptions**, and a **5-channel Restormer backbone** jumped Public LB from **`0.80600` → `0.84588`**.

![Model Progression](assets/progression_chart.png)

---

## 2. Results Summary

| Version | Architecture & Setup | `REAL_VAL` (400) | `SYNTH_VAL` (200) | **Public LB** | Notes |
|---|---|---:|---:|---:|---|
| Raw Input | Unchanged `stage2` | `0.78019` | — | — | Baseline floor |
| **V1** | `NAFNet-SIDD-w32` (3-ch raw, `L1 + 0.4·(1-MS-SSIM)`, 30 ep) | `0.90005` | — | `0.80600` | Large domain shift gap |
| **V2** | `NAFNet-GoPro-w32` + `Scharr_L1` (FP32, 30 ep) | `0.87745` | — | `0.80600` | Ensemble picked 100% V1 |
| **V1+V4 avg** | Naive 50/50 CSV pixel blend | — | — | `0.83358` | Hurt by V1 haze/blur bias |
| **V5** | `NAFNet-SIDD-w64` + direct `FSIMc` loss (FP32, 30 ep) | `0.92152` | `0.90821` | `0.83995` | 4-px grid artifact (4.7× FFT spike) |
| **V4+V5 ENS** | Frequency-band blend (`w_low=0.25, w_high=1.0`) | `0.92302` | `0.90915` | `0.84459` | Inherited V5's 4-px grid |
| **V4 (FINAL)** | **`Restormer` (`real_denoising.pth`, 5-ch, D4 8× TTA, 40 ep)** | **`0.92267`** | **`0.91876`** | **`0.84588`** | **Best clean LB model** |

---

## 3. Final Pipeline (`V4 Restormer`)

```
Corrupted 128×128 RGB Tile
   │
   ├─► 1. Dead Row / Column Interpolation (LINE_DIFF_THRESH = 0.12)  ──► line_mask (1 ch)
   ├─► 2. Impulse / Salt-and-Pepper 3×3 Median Prefill               ──► impulse_mask (1 ch)
   ├─► 3. Blind FFT Gaussian Notch (min_r=18, SNR≥12.0, σ=2.0)       ──► skip_rgb (3 ch)
   │
   ▼
5-channel Tensor [skip_rgb, impulse_mask, line_mask]  (5 × 128 × 128)
   │
   ▼
Restormer (dim=48, blocks=[4,6,6,8], heads=[1,2,4,8], 26.1M params)
   • Pretrained: real_denoising.pth (406/406 matched; extra 2 input ch zero-init)
   • Residual Output: clamp(skip_rgb + Restormer(x5), 0, 1)
   • AMP-safe: BiasFree_LayerNorm & Attention softmax computed in FP32
   │
   ▼
D4 8× Test-Time Augmentation (2 flips × 4 rotations) ──► Lossless 128×128 RGB PNG
```

- **Training Loss (`MetricAlignedLoss`, FP32):**  
  `0.20 · Charbonnier + 0.35 · (1 − MS-SSIM_4) + 0.15 · Scharr_L1 + 0.10 · FocalFrequencyLoss`
- **Optimizer & Schedule:** AdamW (`lr=1e-4`, `wd=1e-4`), 1-epoch linear warmup + cosine decay, 40 epochs, batch size 8, EMA `decay=0.995`, gradient clip `1.0`.
- **Synthetic Degradation (`synth.py`):** Mix of isotropic/anisotropic motion blur, diagonal linear cool-blue haze, per-tile R/B chromatic aberration (`±3.2 px`), dual-wave high-freq moiré, band stripes, sensor noise, dead lines + S&P, post-line blue veil, and mild JPEG (`Q ∈ [72, 90]`).

![Training Curves](assets/v4_training_curve.png)

![Before and After](assets/before_after_v4.png)

### Key Diagnostic: Why We Chose V4 Over V5 (`NAFNet-w64`)
Although `V5 NAFNet64` slightly edged `V4` on synthetic validation, inspecting test outputs and 2D FFT spectra revealed a **4.7× periodic spike at `(±32, 0)` and `(0, ±32)`** (`4-px` checkerboard dots in flat regions), typical of `PixelShuffle` interacting with direct `FSIMc` gradient optimization. `V4 Restormer` stayed completely clean and beat `V5` by **`+0.00593`** on the Public Leaderboard.

![V4 vs V5 FFT Diagnostic](assets/v4_vs_v5_fft_grid.png)

---

## 4. Repository Structure

```text
.
├── model.py                     # 5-ch PixelPlayRestormer wrapper & pretrained loader
├── restormer_arch.py            # Pure-PyTorch Restormer (FP32 LayerNorm/Attention AMP fix)
├── nafnet_arch.py               # Vendored NAFNet backbone (used for V1 comparison / baselines)
├── dataset.py                   # Line/impulse prefill, FFT Gaussian notch, D4 aug, dataset
├── synth.py                     # Physics-matched synthetic degradation pipeline
├── train.py                     # V4 Restormer training loop, losses, EMA, validation
├── predict_v4.py                # D4 8× TTA inference & Base64 CSV export
├── metrics.py                   # Exact PixelPlay competition metric (0.60·FSIMc + 0.40·MS-SSIM)
├── splits.py / split.json       # Deterministic seed-42 90/10 train/val split
├── validate_submission.py       # Strict 3,000-row Base64 PNG CSV validator
├── kaggle_run_v4.md             # Reproducible single-cell Kaggle GPU notebook guide
├── logs/                        # Training logs (train_v2.csv, train_v4.csv, train_v5.csv)
├── assets/                      # Report & README figures
├── report/PixelPlay27_Report.pdf# Full technical report
├── experiments/                 # Reference scripts for V1 baseline & V2 GoPro
├── requirements.txt
└── README.md
```

---

## 5. How to Reproduce

### Setup
```bash
pip install -r requirements.txt
```

Download the approved official pretrained weights into `weights/`:
- `real_denoising.pth` from `https://huggingface.co/deepinv/Restormer/resolve/main/real_denoising.pth`

*(For inference only, download our trained `best_restormer.pt` checkpoint from the link at the top of this README and place it in `checkpoints/best_restormer.pt`.)*

### Train (Kaggle GPU Recommended — T4 ×2, `batch_size=8`)
```bash
export DATA_DIR=/path/to/dataset_PixelPlay27
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u train.py --epochs 40 --batch_size 8
```
See [`kaggle_run_v4.md`](kaggle_run_v4.md) for the exact single-cell Kaggle commit setup.

### Inference & Submission Validation
```bash
python -u predict_v4.py --batch_size 8
python -u validate_submission.py submission_v4.csv
```

---

## 6. Acknowledgements & References
- **Restormer:** Zamir et al., *"Restormer: Efficient Transformer for High-Resolution Image Restoration"*, CVPR 2022 (`arXiv:2111.09881`).
- **NAFNet:** Chen et al., *"Simple Baselines for Image Restoration"*, ECCV 2022 (`arXiv:2204.04676`).
- **Focal Frequency Loss:** Jiang et al., *"Focal Frequency Loss for Image Reconstruction and Synthesis"*, ICCV 2021.
- **FSIMc:** Zhang et al., *"FSIM: A Feature Similarity Index for Image Quality Assessment"*, IEEE TIP 2011.
