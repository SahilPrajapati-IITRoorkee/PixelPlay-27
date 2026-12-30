import io
import math
import random

import cv2
import numpy as np
from PIL import Image


def _add_blur(img, rng, hard=True):
    """Mix of isotropic Gaussian blur and directional/anisotropic motion blur (matches TEST anisotropy p90=1.78)."""
    if rng.random() > (0.90 if hard else 0.75):
        return img
    if rng.random() < (0.45 if hard else 0.30):
        # Anisotropic / directional motion blur kernel
        ksize = rng.choice([3, 5, 7]) if hard else rng.choice([3, 5])
        ang = rng.uniform(0.0, math.pi)
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        cx = ksize // 2
        dx, dy = math.cos(ang), math.sin(ang)
        for t in np.linspace(-cx, cx, ksize * 3):
            x = int(round(cx + t * dx))
            y = int(round(cx + t * dy))
            if 0 <= x < ksize and 0 <= y < ksize:
                kernel[y, x] += 1.0
        if kernel.sum() > 0:
            kernel /= kernel.sum()
            return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    # Isotropic Gaussian defocus blur
    sx = rng.uniform(0.6, 1.9) if hard else rng.uniform(0.4, 1.4)
    sy = sx * rng.uniform(0.65, 1.35) if rng.random() < 0.4 else sx
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sx, sigmaY=sy)


def _add_chromatic_aberration(img, rng, max_shift):
    out = img.copy()
    for ch in (0, 2):
        if rng.random() < 0.85:
            dx = rng.uniform(-max_shift, max_shift)
            dy = rng.uniform(-max_shift, max_shift)
            M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            out[..., ch] = cv2.warpAffine(
                out[..., ch], M, (128, 128), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
    return out


def _add_moire(img, rng, hard=True):
    """Exact TEST_PUB moire match: 86% strong peaks, r in [16, 54] (p50 ~ 36.6) vs STAGE2 p50 ~ 13.4."""
    if rng.random() > (0.90 if hard else 0.80):
        return img
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = img.astype(np.float32)

    n_waves = 2 if rng.random() < (0.78 if hard else 0.55) else 1
    base_angle = rng.uniform(0.0, math.pi)
    base_freq = rng.uniform(16.0, 54.0) if hard else rng.uniform(10.0, 42.0)

    for k in range(n_waves):
        ang = base_angle if k == 0 else base_angle + math.pi * 0.5 + rng.uniform(-0.35, 0.35)
        freq = base_freq if k == 0 else base_freq * rng.uniform(0.85, 1.15)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        amp = rng.uniform(5.0, 18.0) if hard else rng.uniform(3.5, 13.0)
        wave = np.sin(2.0 * math.pi * freq * (xx * math.cos(ang) + yy * math.sin(ang)) / 128.0 + phase)
        if rng.random() < 0.35:
            for ch in range(3):
                cp = phase + rng.uniform(-0.5, 0.5)
                cw = np.sin(2.0 * math.pi * freq * (xx * math.cos(ang) + yy * math.sin(ang)) / 128.0 + cp)
                out[..., ch] += amp * cw
        else:
            out += amp * wave[..., None]
    return np.clip(out, 0.0, 255.0)


def _apply_linear_haze(img, alpha, veil):
    return np.clip(alpha * img.astype(np.float32) + (1.0 - alpha) * veil[None, None, :], 0.0, 255.0)


def _add_dead_lines(img, rng, hard=True):
    out = img.copy()
    h, w = out.shape[:2]
    n_lines = rng.choices([0, 1, 2, 3], weights=[0.18, 0.52, 0.24, 0.06] if hard else [0.28, 0.50, 0.18, 0.04])[0]
    for _ in range(n_lines):
        val = 255.0 if rng.random() < 0.52 else 0.0
        if rng.random() < 0.5:
            out[rng.randrange(h), :, :] = val
        else:
            out[:, rng.randrange(w), :] = val
    return out


def _add_band_stripes(img, rng, hard=True):
    if rng.random() > (0.55 if hard else 0.30):
        return img
    out = img.astype(np.float32)
    axis = 1 if rng.random() < 0.6 else 0
    size = out.shape[axis]
    amp = rng.uniform(3.0, 10.0) if hard else rng.uniform(2.0, 6.0)
    band = np.array([rng.uniform(-1.0, 1.0) for _ in range(size)], dtype=np.float32) * amp
    if axis == 0:
        out += band[:, None, None]
    else:
        out += band[None, :, None]
    return np.clip(out, 0.0, 255.0)


def _add_salt_pepper(img, rng, hard=True):
    out = img.copy()
    h, w = out.shape[:2]
    density = rng.uniform(0.002, 0.012) if hard else rng.uniform(0.002, 0.014)
    n_px = int(h * w * density)
    for _ in range(n_px):
        out[rng.randrange(h), rng.randrange(w), :] = 255.0 if rng.random() < 0.52 else 0.0
    return out


def _jpeg_compress(img_u8, rng, hard=True):
    quality = rng.randint(72, 90) if hard else rng.randint(72, 92)
    buf = io.BytesIO()
    Image.fromarray(img_u8).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)


def corrupt_tile(clean_u8, seed=None, hard=True):
    """Exact-physics synthetic stage1 -> test-matched degradation with mild BSRGAN-style ordering variation."""
    rng = random.Random(seed)
    img = clean_u8.astype(np.float32)

    # 1. Defocus / anisotropic motion blur
    img = _add_blur(img, rng, hard=hard)

    # 2. Diagonal linear cool-blue haze
    if hard:
        alpha_pre = rng.uniform(0.56, 0.86)
        veil_val = rng.uniform(120.0, 190.0)
        veil = np.array(
            [
                veil_val + rng.uniform(-10.0, 10.0),
                veil_val + rng.uniform(-6.0, 10.0),
                veil_val + rng.uniform(10.0, 32.0),
            ],
            dtype=np.float32,
        )
    else:
        alpha_pre = rng.uniform(0.68, 0.94)
        veil_val = rng.uniform(115.0, 185.0)
        veil = np.array(
            [
                veil_val + rng.uniform(-10.0, 10.0),
                veil_val + rng.uniform(-6.0, 10.0),
                veil_val + rng.uniform(0.0, 22.0),
            ],
            dtype=np.float32,
        )

    # Mild BSRGAN-style order randomization between haze, CA, and moire
    ops = [
        lambda x: _apply_linear_haze(x, alpha_pre, veil),
        lambda x: _add_chromatic_aberration(x, rng, max_shift=3.2 if hard else 2.2),
        lambda x: _add_band_stripes(_add_moire(x, rng, hard=hard), rng, hard=hard),
    ]
    if rng.random() < 0.35:
        rng.shuffle(ops)
    for op in ops:
        img = op(img)

    # 3. Mild sensor noise
    if rng.random() < 0.80:
        n_std = rng.uniform(1.5, 5.5) if hard else rng.uniform(1.0, 4.0)
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        img = np.clip(img + np_rng.normal(0.0, n_std, img.shape).astype(np.float32), 0.0, 255.0)

    # 4. Dead white/black lines + salt & pepper
    img = _add_dead_lines(img, rng, hard=hard)
    img = _add_salt_pepper(img, rng, hard=hard)

    # 5. Post-line partial blue-tinted veil (lifts black dead lines to ~[11, 13, 14]..[22, 21, 28])
    if hard and rng.random() < 0.85:
        alpha_post = rng.uniform(0.84, 0.97)
        post_val = rng.uniform(115.0, 180.0)
        post_veil = np.array(
            [
                post_val + rng.uniform(-12.0, 8.0),
                post_val + rng.uniform(-6.0, 10.0),
                post_val + rng.uniform(12.0, 38.0),
            ],
            dtype=np.float32,
        )
        img = _apply_linear_haze(img, alpha_post, post_veil)

    # 6. Mild JPEG matching real 8x8 blockiness ~1.12
    img_u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
    if rng.random() < 0.85:
        img_u8 = _jpeg_compress(img_u8, rng, hard=hard)
    return img_u8
