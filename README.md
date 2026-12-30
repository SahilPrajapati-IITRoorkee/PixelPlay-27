# <img src="https://vlgiitr.github.io/author/vision-and-language-group/avatar_hu43f6fc66ee37b2d34b9e25ca4bb1f67c_28828_270x270_fill_q90_lanczos_center.jpg" width="30"> PixelPlay '27: Leonida Blackout — Satellite Image Restoration [[Report PDF]](Assets/PixelPlay27_Report.pdf)

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/) [![Architecture](https://img.shields.io/badge/Architecture-Restormer%20(5--ch)-0F766E?style=for-the-badge)](https://arxiv.org/abs/2111.09881) [![Public LB](https://img.shields.io/badge/Public%20LB-0.84588-blue?style=for-the-badge)](https://www.kaggle.com/competitions/vlg-pixel-play-27) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

> **VLG Recruitment Challenge '27 Submission**
>
> **Author:** Sahil Prajapati (Enrollment No: `26112089`)
>
> **Department:** Chemical Engineering, IIT Roorkee
>
> **Date:** December 30, 2026
>
> **Model Checkpoint (`best_restormer.pt`, 99.8 MiB):** [Hugging Face — `Sahil-ChillGuy007/pixel-play-restormer`](https://huggingface.co/Sahil-ChillGuy007/pixel-play-restormer)

---

## Introduction

This repository presents a domain-adapted **Satellite Image Restoration** pipeline for the **PixelPlay '27 — Leonida Blackout** challenge (`vlg-pixel-play-27`). The goal is to restore corrupted `128×128` RGB satellite tiles (`stage2`) back to their aligned clean references (`stage1`), maximizing:

$$\text{Score}(P, T) = 0.60 \times \text{FSIMc}(P, T) + 0.40 \times \text{MS-SSIM}_4(P, T)$$

While a baseline **NAFNet-SIDD-width32** reached `0.90005` on local validation, it dropped sharply to **`0.80600`** on the Kaggle Public Leaderboard due to severe **train–test domain shift**. Combining **deterministic Stage-1 pre-cleaning** (dead-line interpolation, veil-lifted impulse prefill, and blind 2D FFT Gaussian notch filtering), **physics-matched synthetic training**, **Focal Frequency Loss**, a **5-channel pretrained Restormer**, and **D4 8× TTA** pushed Public LB to **`0.84588` (`+0.03988`)**.

![Restoration Wipe Showcase](Assets/restoration_showcase.gif)

---

## Key Features

* **Domain-Shift Forensics:** Quantified color washout (`HSV sat 41.3` test vs. `56.5` train / `76.8` clean), cool-blue haze cast (`B − R = -5.6` vs. `-26.2`), post-line veil, and **2.7× higher moiré frequency** on test tiles.
* **Deterministic Stage-1 Cleaning:** Interpolates dead rows/columns, prefills veil-lifted salt-and-pepper impulses via `3×3` median, and suppresses narrowband moiré peaks via smooth blind **2D FFT Gaussian notch filtering** (zero Gibbs ringing).
* **5-Channel Pretrained Restormer:** Zero-initializes two extra input mask channels (`impulse_mask`, `line_mask`) on official `real_denoising.pth` weights (`406/406` matched, `26.1M` params) with FP32-safe AMP stability.
* **Metric- & Frequency-Aligned Loss:** `Charbonnier + MS-SSIM_4 + Scharr_L1 + FocalFrequencyLoss` trained on a physics-matched synthetic mix derived strictly from `train/stage1/`.
* **Dihedral Group $D_4$ 8× TTA:** Averages predictions across all 8 flip/rotation symmetries for variance-free inference.

---

## Repository Structure

```text
.
├── 01_EDA_and_Preprocessing.ipynb          # Part A: Domain-shift audit, prefill, FFT notch & visuals
├── 02_Restormer_Train_and_Inference.ipynb  # Part B: 5-ch Restormer, loss, D4 8× TTA & validation
├── src/                                    # Modular Python source (model, restormer_arch, dataset, synth, train, predict_v4, metrics, splits)
├── Assets/                                 # PixelPlay27_Report.pdf, showcase GIF & report figures
├── logs/                                   # Recorded epoch logs (train_v2.csv, train_v4.csv, train_v5.csv)
├── experiments/                            # Reference scripts for V1 baseline & V2 GoPro
├── LICENSE                                 # MIT License
├── requirements.txt
└── README.md
```

---

## Methodology

### 1. Deterministic Preprocessing & 5-Channel Input
Every tile passes through three parameter-fixed steps (`src/dataset.py`) before entering the network:
1. **Dead Row/Column Interpolation:** Flags rows/cols whose luma median deviates from 4-neighbor medians by `> 0.12` and interpolates from nearest healthy lines (`line_mask`).
2. **Veil-Lifted Impulse Prefill:** Widens extreme bounds (`< 0.14` or `> 0.86`) to catch veiled dead pixels and prefills outliers with a `3×3` median (`impulse_mask`).
3. **Blind 2D FFT Gaussian Notch:** Suppresses up to 4 symmetric high-frequency moiré peak pairs (`r ≥ 18`, `SNR ≥ 12.0`, `σ = 2.0`, 90% attenuation) to produce `skip_rgb`.

### 2. Model Architecture: 5-Channel Restormer
We wrap pretrained **Restormer** (`dim=48`, `blocks=[4,6,6,8]`, `heads=[1,2,4,8]`, `BiasFree LayerNorm`, `26,112,532` params) with an external residual skip:

$$\hat{y} = \text{clamp}\big(x_{\text{skip\_rgb}} + \text{Restormer}(x_5),\; 0,\; 1\big)$$

Restormer's **MDTA** computes self-attention across feature channels rather than pixels ($O(C^2 HW)$), giving full-tile global receptive field for haze and moiré removal. Variance/normalization inside `BiasFree_LayerNorm`, attention softmax, and loss math run in **FP32** for NaN-free mixed-precision training.

### 3. Metric-Aligned Composite Loss
$$\mathcal{L}_{V4} = 0.20\,\mathcal{L}_{\text{Charb}} + 0.35\,(1 - \text{MS-SSIM}_4) + 0.15\,\mathcal{L}_{\text{Scharr}} + 0.10\,\mathcal{L}_{\text{FFL}}$$

---

## Experimental Results

| Version | Model & Key Setup | `REAL_VAL` (400) | `SYNTH_VAL` (200) | **Public LB** | Notes |
|---|---|---:|---:|---:|---|
| Raw Input | Unchanged `stage2` | `0.78019` | — | — | Floor baseline |
| **V1** | `NAFNet-SIDD-w32` (raw 3-ch, 30 ep) | `0.90005` | — | `0.80600` | Severe domain shift gap |
| **V2** | `NAFNet-GoPro-w32` + `Scharr` (FP32) | `0.87745` | — | `0.80600` | Ensemble picked 100% V1 |
| **V1+V4** | Naive 50/50 CSV pixel blend | — | — | `0.83358` | Hurt by V1 haze/blur bias |
| **V5** | `NAFNet-SIDD-w64` + direct `FSIMc` | `0.92152` | `0.90821` | `0.83995` | 4-px periodic grid (`4.7×` FFT spike) |
| **V4+V5** | Freq-band blend (`w_low=0.25, w_high=1.0`) | `0.92302` | `0.90915` | `0.84459` | Inherited V5's 4-px grid |
| **V4 (FINAL)** | **`Restormer-5ch` + Notch + D4 8× TTA** | **`0.92267`** | **`0.91876`** | **`0.84588`** | **Best & cleanest LB model** |

![Model Progression](Assets/progression_chart.png)

![Training Curves](Assets/v4_training_curve.png)

### Key Diagnostic: Why V4 Beat V5 on Real Test Data
Although **V5 (`NAFNet-SIDD-w64`)** scored slightly higher on synthetic validation, inspecting test tiles and 2D FFT spectra exposed a **4.7× periodic spike at `(±32, 0)` and `(0, ±32)`** (`4-px` grid dots in flat regions). **V4 Restormer** produced completely clean reconstructions and beat V5 by **`+0.00593`** on Public LB.

![V4 vs V5 FFT Diagnostic](Assets/v4_vs_v5_fft_grid.png)

---

## How to Run

```bash
pip install -r requirements.txt
# 1. Open 01_EDA_and_Preprocessing.ipynb for EDA & 5-channel visualization
# 2. Open 02_Restormer_Train_and_Inference.ipynb for training, D4 8x TTA & submission export
# Or run directly from CLI:
export DATA_DIR=/path/to/dataset_PixelPlay27
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u src/train.py --epochs 40 --batch_size 8
python -u src/predict_v4.py --batch_size 8
python -u src/validate_submission.py submission_v4.csv
```

---

## Future Scope

* De-gridded frequency-band blend suppressing V5's `(±32, 0)/(0, ±32)` spike while keeping V4 dominant.
* Short continuation fine-tune of `best_restormer.pt` with expanded vertical-banding and post-line veil augmentations.
* Conservative self-distillation using high-confidence restored test tiles.

---

## Acknowledgments & References

* **Restormer:** Zamir et al., *CVPR 2022* (`arXiv:2111.09881`).
* **NAFNet:** Chen et al., *ECCV 2022* (`arXiv:2204.04676`).
* **Focal Frequency Loss:** Jiang et al., *ICCV 2021*.
* **FSIMc:** Zhang et al., *IEEE TIP 2011*.
* **MS-SSIM:** Wang et al., *Asilomar Conf. 2003*.
