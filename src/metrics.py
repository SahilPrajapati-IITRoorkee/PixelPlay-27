import base64
import io
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch


def find_data_dir():
    """Find the folder holding train/, test/ and sample_submission.csv.

    Order: the DATA_DIR environment variable, the current folder or one of its
    subfolders, then any dataset attached under /kaggle/input.
    """
    if os.environ.get("DATA_DIR"):
        return Path(os.environ["DATA_DIR"])
    candidates = [Path.cwd(), *sorted(p.parents[1] for p in Path.cwd().glob("*/train/stage2"))]
    for pattern in ("*/train/stage2", "*/*/train/stage2", "*/*/*/train/stage2"):
        candidates += sorted(p.parents[1] for p in Path("/kaggle/input").glob(pattern))
    for folder in candidates:
        if (folder / "train" / "stage2").is_dir():
            return folder
    raise FileNotFoundError(
        "Set DATA_DIR to the folder that contains train/, test/ and sample_submission.csv"
    )


def _build_log_gabor_bank(rows=128, cols=128, nscale=4, norient=4, min_wl=6.0, mult=2.0, sigma_onf=0.55, d_theta_on_sigma=1.2):
    y_grid, x_grid = np.mgrid[-(rows // 2):(rows - rows // 2), -(cols // 2):(cols - cols // 2)]
    radius = np.sqrt((x_grid / float(cols))**2 + (y_grid / float(rows))**2)
    radius[rows // 2, cols // 2] = 1.0
    theta = np.arctan2(-(y_grid / float(rows)), x_grid / float(cols))
    radius, theta = np.fft.ifftshift(radius), np.fft.ifftshift(theta)
    lg_list = []
    for s in range(nscale):
        fo = 1.0 / (min_wl * (mult ** s))
        lg = np.exp((-(np.log(radius / fo))**2) / (2.0 * (np.log(sigma_onf)**2)))
        lg[0, 0] = 0.0
        lg_list.append(lg)
    tsig = np.pi / norient / d_theta_on_sigma
    st, ct = np.sin(theta), np.cos(theta)
    filters = []
    for o in range(norient):
        ang = o * np.pi / norient
        dth = np.abs(np.arctan2(st * np.cos(ang) - ct * np.sin(ang), ct * np.cos(ang) + st * np.sin(ang)))
        sp = np.exp(-(dth**2) / (2.0 * tsig**2))
        filters.append([lg * sp for lg in lg_list])
    return filters


_BANK = _build_log_gabor_bank()


def _phase_congruency(gray_f):
    F_img = np.fft.fft2(gray_f)
    e_sum = np.zeros_like(gray_f, dtype=np.float64)
    a_sum = np.zeros_like(gray_f, dtype=np.float64)
    for o in range(len(_BANK)):
        se = np.zeros_like(gray_f, dtype=np.float64)
        so = np.zeros_like(gray_f, dtype=np.float64)
        sa = np.zeros_like(gray_f, dtype=np.float64)
        tau = 0.0
        for s in range(len(_BANK[0])):
            EO = np.fft.ifft2(F_img * _BANK[o][s])
            An = np.abs(EO)
            sa += An; se += EO.real; so += EO.imag
            if s == 0: tau = np.median(An) / np.sqrt(np.log(4.0))
        xe = np.sqrt(se**2 + so**2) + 1e-4
        tt = tau * (1.0 - 0.5**len(_BANK[0])) / 0.5
        T = tt * np.sqrt(np.pi / 2.0) + 2.0 * tt * np.sqrt((4.0 - np.pi) / 2.0)
        e_sum += np.maximum(xe - T, 0.0)
        a_sum += sa
    return e_sum / (a_sum + 1e-4)


def pixelplay_score_single(pred_u8, target_u8, lam=0.25):
    f1, f2 = pred_u8.astype(np.float64), target_u8.astype(np.float64)
    Y1 = 0.299*f1[...,0] + 0.587*f1[...,1] + 0.114*f1[...,2]
    I1 = 0.596*f1[...,0] - 0.274*f1[...,1] - 0.322*f1[...,2]
    Q1 = 0.211*f1[...,0] - 0.523*f1[...,1] + 0.312*f1[...,2]
    Y2 = 0.299*f2[...,0] + 0.587*f2[...,1] + 0.114*f2[...,2]
    I2 = 0.596*f2[...,0] - 0.274*f2[...,1] - 0.322*f2[...,2]
    Q2 = 0.211*f2[...,0] - 0.523*f2[...,1] + 0.312*f2[...,2]
    PC1, PC2 = _phase_congruency(Y1), _phase_congruency(Y2)
    G1 = np.sqrt((cv2.Scharr(Y1, cv2.CV_64F, 1, 0)/16.0)**2 + (cv2.Scharr(Y1, cv2.CV_64F, 0, 1)/16.0)**2)
    G2 = np.sqrt((cv2.Scharr(Y2, cv2.CV_64F, 1, 0)/16.0)**2 + (cv2.Scharr(Y2, cv2.CV_64F, 0, 1)/16.0)**2)
    S_l = ((2*PC1*PC2 + 0.85)/(PC1**2 + PC2**2 + 0.85)) * ((2*G1*G2 + 160.0)/(G1**2 + G2**2 + 160.0))
    S_c = ((2*I1*I2 + 200.0)/(I1**2 + I2**2 + 200.0)) * ((2*Q1*Q2 + 200.0)/(Q1**2 + Q2**2 + 200.0))
    PCm = np.maximum(PC1, PC2)
    fsimc = float(np.sum(S_l * (np.abs(S_c)**lam) * PCm) / (np.sum(PCm) + 1e-12))

    w = np.array([0.0448, 0.2856, 0.3001, 0.3695], dtype=np.float64); w /= w.sum()
    C1, C2 = (0.01*255.0)**2, (0.03*255.0)**2
    ch_scores = []
    for c in range(3):
        a, b = f1[..., c], f2[..., c]
        mcs = []
        for s in range(4):
            m1, m2 = gaussian_filter(a, 1.5, truncate=3.5), gaussian_filter(b, 1.5, truncate=3.5)
            s1 = np.maximum(gaussian_filter(a*a, 1.5, truncate=3.5) - m1*m1, 0.0)
            s2 = np.maximum(gaussian_filter(b*b, 1.5, truncate=3.5) - m2*m2, 0.0)
            s12 = gaussian_filter(a*b, 1.5, truncate=3.5) - m1*m2
            l_v = float(np.clip(np.mean((2*m1*m2 + C1)/(m1*m1 + m2*m2 + C1)), 1e-6, 1.0))
            cs_v = float(np.clip(np.mean((2*s12 + C2)/(s1 + s2 + C2)), 1e-6, 1.0))
            mcs.append(cs_v)
            if s < 3:
                h, wd = (a.shape[0]//2)*2, (a.shape[1]//2)*2
                a = a[:h,:wd].reshape(h//2, 2, wd//2, 2).mean(axis=(1,3))
                b = b[:h,:wd].reshape(h//2, 2, wd//2, 2).mean(axis=(1,3))
            else:
                last_l = l_v
        ch_scores.append(float(np.prod(np.array(mcs)**w) * (last_l**w[-1])))
    msssim = float(np.mean(ch_scores))
    return 0.60 * fsimc + 0.40 * msssim


def encode_image_b64(img_u8):
    assert img_u8.dtype == np.uint8 and img_u8.shape == (128, 128, 3)
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def load_rgb(path):
    with Image.open(path) as image:
        if image.size != (128, 128):
            raise ValueError(f"Expected a 128 × 128 image in {path}")
        pixels = np.array(image.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0


def to_rgb_u8(tile):
    return (
        tile.detach().clamp(0.0, 1.0).mul(255).round().to(torch.uint8)
        .permute(1, 2, 0).cpu().numpy()
    )


def submission_row(image_id, prediction):
    return {
        "image_id": image_id,
        "image_b64": encode_image_b64(to_rgb_u8(prediction)),
    }
