from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from synth import corrupt_tile

IMPULSE_EXTREME_LOW = 0.14
IMPULSE_EXTREME_HIGH = 0.86
IMPULSE_DIFF_EXTREME = 0.25
IMPULSE_DIFF_ANY = 0.35
LINE_DIFF_THRESH = 0.12

# Verified win-win threshold on BOTH REAL_VAL (+0.0012) and SYNTH_HARD (+0.0183)
NOTCH_MIN_R = 18
NOTCH_SNR = 12.0
NOTCH_SIGMA = 2.0


def _detect_and_fill_lines(arr, thresh=LINE_DIFF_THRESH):
    h, w, _ = arr.shape
    out = arr.copy()
    mask = np.zeros((h, w), dtype=np.float32)
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    rm = np.median(gray, axis=1)
    bad_rows = np.zeros(h, dtype=bool)
    for r in range(h):
        nbrs = [rm[k] for k in (r - 2, r - 1, r + 1, r + 2) if 0 <= k < h]
        med_nb = np.median(nbrs)
        if abs(rm[r] - med_nb) > thresh and np.median(np.abs(gray[r] - med_nb)) > thresh:
            bad_rows[r] = True

    cm = np.median(gray, axis=0)
    bad_cols = np.zeros(w, dtype=bool)
    for c in range(w):
        nbrs = [cm[k] for k in (c - 2, c - 1, c + 1, c + 2) if 0 <= k < w]
        med_nb = np.median(nbrs)
        if abs(cm[c] - med_nb) > thresh and np.median(np.abs(gray[:, c] - med_nb)) > thresh:
            bad_cols[c] = True

    if bad_rows.any():
        mask[bad_rows, :] = 1.0
        good_r = np.where(~bad_rows)[0]
        if len(good_r) > 0:
            for r in np.where(bad_rows)[0]:
                below = good_r[good_r < r]
                above = good_r[good_r > r]
                if len(below) > 0 and len(above) > 0:
                    out[r] = 0.5 * (arr[below[-1]] + arr[above[0]])
                elif len(below) > 0:
                    out[r] = arr[below[-1]]
                else:
                    out[r] = arr[above[0]]

    if bad_cols.any():
        mask[:, bad_cols] = 1.0
        good_c = np.where(~bad_cols)[0]
        if len(good_c) > 0:
            src = out.copy()
            for c in np.where(bad_cols)[0]:
                left = good_c[good_c < c]
                right = good_c[good_c > c]
                if len(left) > 0 and len(right) > 0:
                    out[:, c] = 0.5 * (src[:, left[-1]] + src[:, right[0]])
                elif len(left) > 0:
                    out[:, c] = src[:, left[-1]]
                else:
                    out[:, c] = src[:, right[0]]

    return out, mask


def fft_gaussian_notch(arr_f32_01, snr_thresh=NOTCH_SNR, notch_sigma=NOTCH_SIGMA, min_r=NOTCH_MIN_R):
    """Blind smooth Gaussian notch filter suppressing isolated high-freq periodic moire peaks."""
    arr = arr_f32_01 * 255.0
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    g0 = gray - cv2.GaussianBlur(gray, (0, 0), 4.0)
    F_g = np.abs(np.fft.fftshift(np.fft.fft2(g0)))
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(yy - h // 2, xx - w // 2)
    valid = (rr >= min_r) & (np.abs(yy - h // 2) > 2) & (np.abs(xx - w // 2) > 2)
    med = np.median(F_g[valid]) + 1e-6
    snr = F_g / med
    snr[~valid] = 0.0

    notch = np.ones((h, w), dtype=np.float32)
    idx_f = np.argsort(snr.ravel())[::-1]
    peaks = []
    for k in idx_f:
        y, x = divmod(int(k), w)
        if snr[y, x] < snr_thresh:
            break
        dy, dx = y - h // 2, x - w // 2
        if dy < 0 or (dy == 0 and dx < 0):
            continue
        if any(np.hypot(dy - py, dx - px) < 5 for py, px in peaks):
            continue
        peaks.append((dy, dx))
        for sy, sx in ((h // 2 + dy, w // 2 + dx), (h // 2 - dy, w // 2 - dx)):
            d2 = (yy - sy) ** 2 + (xx - sx) ** 2
            notch *= 1.0 - 0.90 * np.exp(-d2 / (2.0 * notch_sigma * notch_sigma))
        if len(peaks) >= 4:
            break

    if not peaks:
        return arr_f32_01

    notch_shift = np.fft.ifftshift(notch)
    out = np.empty_like(arr, dtype=np.float32)
    for c in range(3):
        out[..., c] = np.real(np.fft.ifft2(np.fft.fft2(arr[..., c]) * notch_shift))
    return np.clip(out / 255.0, 0.0, 1.0).astype(np.float32)


def compute_prefill_notch_and_masks(img_u8):
    """Returns x5 (5,128,128) = [pref_notch_RGB, impulse_mask, line_mask] and skip_rgb (3,128,128)."""
    arr = img_u8.astype(np.float32) / 255.0
    line_fixed, line_mask = _detect_and_fill_lines(arr)

    lf_u8 = np.clip(np.round(line_fixed * 255.0), 0, 255).astype(np.uint8)
    med = cv2.medianBlur(lf_u8, 3).astype(np.float32) / 255.0
    max_diff = np.max(np.abs(line_fixed - med), axis=-1)
    is_extreme = (np.min(line_fixed, axis=-1) < IMPULSE_EXTREME_LOW) | (
        np.max(line_fixed, axis=-1) > IMPULSE_EXTREME_HIGH
    )
    impulse_mask = ((is_extreme & (max_diff > IMPULSE_DIFF_EXTREME)) | (max_diff > IMPULSE_DIFF_ANY)).astype(np.float32)

    prefilled = line_fixed.copy()
    idx = impulse_mask > 0.5
    if idx.any():
        prefilled[idx] = med[idx]

    notched = fft_gaussian_notch(prefilled)
    skip_t = torch.from_numpy(notched).permute(2, 0, 1).contiguous().float()
    imp_t = torch.from_numpy(impulse_mask).unsqueeze(0).contiguous().float()
    line_t = torch.from_numpy(line_mask).unsqueeze(0).contiguous().float()
    return torch.cat([skip_t, imp_t, line_t], dim=0), skip_t


def _d4_augment(x5, skip_t, tgt, rng):
    if rng.random() < 0.5:
        x5 = torch.flip(x5, dims=[2])
        skip_t = torch.flip(skip_t, dims=[2])
        tgt = torch.flip(tgt, dims=[2])
    if rng.random() < 0.5:
        x5 = torch.flip(x5, dims=[1])
        skip_t = torch.flip(skip_t, dims=[1])
        tgt = torch.flip(tgt, dims=[1])
    k = rng.randrange(4)
    if k > 0:
        x5 = torch.rot90(x5, k, dims=[1, 2])
        skip_t = torch.rot90(skip_t, k, dims=[1, 2])
        tgt = torch.rot90(tgt, k, dims=[1, 2])
    return x5, skip_t, tgt


class FullResRestormerDataset(Dataset):
    """Full 128x128 dataset with notch+prefill, D4 augmentation, CutBlur, and physics-matched synthetic mix."""

    def __init__(self, stage2_paths, stage1_dir, mode="train", seed=42, real_prob=0.35, hard_prob=0.50, cutblur_prob=0.20):
        self.paths = [Path(p) for p in stage2_paths]
        self.stage1_dir = Path(stage1_dir) if stage1_dir is not None else None
        self.mode = mode
        self.seed = seed
        self.real_prob = real_prob
        self.hard_prob = hard_prob
        self.cutblur_prob = cutblur_prob

    def __len__(self):
        return len(self.paths)

    def _load_u8(self, path):
        with Image.open(path) as im:
            if im.size != (128, 128):
                raise ValueError(f"Expected 128x128 in {path}")
            return np.array(im.convert("RGB"), dtype=np.uint8)

    def __getitem__(self, index):
        path = self.paths[index]
        if self.mode == "test":
            inp_u8 = self._load_u8(path)
            x5, skip_t = compute_prefill_notch_and_masks(inp_u8)
            return x5, skip_t, path.stem

        clean_u8 = self._load_u8(self.stage1_dir / path.name)
        tgt_t = torch.from_numpy(clean_u8.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()

        if self.mode == "val_real":
            x5, skip_t = compute_prefill_notch_and_masks(self._load_u8(path))
            return x5, skip_t, tgt_t

        if self.mode == "val_synth_hard":
            x5, skip_t = compute_prefill_notch_and_masks(corrupt_tile(clean_u8, seed=10000 + index, hard=True))
            return x5, skip_t, tgt_t

        rng = random.Random()
        u = rng.random()
        if u < self.real_prob:
            inp_u8 = self._load_u8(path)
        elif u < self.real_prob + self.hard_prob:
            inp_u8 = corrupt_tile(clean_u8, seed=rng.randrange(1 << 30), hard=True)
        else:
            inp_u8 = corrupt_tile(clean_u8, seed=rng.randrange(1 << 30), hard=False)

        x5, skip_t = compute_prefill_notch_and_masks(inp_u8)
        x5, skip_t, tgt_t = _d4_augment(x5, skip_t, tgt_t, rng)

        # CutBlur (20%): paste clean patch into corrupted input so model preserves sharp clean regions
        if rng.random() < self.cutblur_prob:
            ph = rng.randint(24, 56)
            pw = rng.randint(24, 56)
            top = rng.randrange(128 - ph + 1)
            left = rng.randrange(128 - pw + 1)
            skip_t = skip_t.clone()
            x5 = x5.clone()
            skip_t[:, top : top + ph, left : left + pw] = tgt_t[:, top : top + ph, left : left + pw]
            x5[:3, top : top + ph, left : left + pw] = tgt_t[:, top : top + ph, left : left + pw]
            x5[3:, top : top + ph, left : left + pw] = 0.0

        return x5, skip_t, tgt_t
