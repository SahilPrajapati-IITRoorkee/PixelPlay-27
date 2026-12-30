import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch.utils.data import DataLoader

from dataset import FullResRestormerDataset
from metrics import _phase_congruency, find_data_dir, submission_row, to_rgb_u8
from model import PixelPlayRestormer, build_restormer
from nafnet_arch import NAFNet
from splits import get_splits


def fsim_msssim_split(pred_u8, target_u8, lam=0.25):
    f1, f2 = pred_u8.astype(np.float64), target_u8.astype(np.float64)
    Y1 = 0.299 * f1[..., 0] + 0.587 * f1[..., 1] + 0.114 * f1[..., 2]
    I1 = 0.596 * f1[..., 0] - 0.274 * f1[..., 1] - 0.322 * f1[..., 2]
    Q1 = 0.211 * f1[..., 0] - 0.523 * f1[..., 1] + 0.312 * f1[..., 2]
    Y2 = 0.299 * f2[..., 0] + 0.587 * f2[..., 1] + 0.114 * f2[..., 2]
    I2 = 0.596 * f2[..., 0] - 0.274 * f2[..., 1] - 0.322 * f2[..., 2]
    Q2 = 0.211 * f2[..., 0] - 0.523 * f2[..., 1] + 0.312 * f2[..., 2]
    PC1, PC2 = _phase_congruency(Y1), _phase_congruency(Y2)
    G1 = np.sqrt((cv2.Scharr(Y1, cv2.CV_64F, 1, 0) / 16.0) ** 2 + (cv2.Scharr(Y1, cv2.CV_64F, 0, 1) / 16.0) ** 2)
    G2 = np.sqrt((cv2.Scharr(Y2, cv2.CV_64F, 1, 0) / 16.0) ** 2 + (cv2.Scharr(Y2, cv2.CV_64F, 0, 1) / 16.0) ** 2)
    S_l = ((2 * PC1 * PC2 + 0.85) / (PC1 ** 2 + PC2 ** 2 + 0.85)) * ((2 * G1 * G2 + 160.0) / (G1 ** 2 + G2 ** 2 + 160.0))
    S_c = ((2 * I1 * I2 + 200.0) / (I1 ** 2 + I2 ** 2 + 200.0)) * ((2 * Q1 * Q2 + 200.0) / (Q1 ** 2 + Q2 ** 2 + 200.0))
    PCm = np.maximum(PC1, PC2)
    fsimc = float(np.sum(S_l * (np.abs(S_c) ** lam) * PCm) / (np.sum(PCm) + 1e-12))

    w = np.array([0.0448, 0.2856, 0.3001, 0.3695], dtype=np.float64)
    w /= w.sum()
    C1, C2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ch_scores = []
    for c in range(3):
        a, b = f1[..., c], f2[..., c]
        mcs = []
        for s in range(4):
            m1, m2 = gaussian_filter(a, 1.5, truncate=3.5), gaussian_filter(b, 1.5, truncate=3.5)
            s1 = np.maximum(gaussian_filter(a * a, 1.5, truncate=3.5) - m1 * m1, 0.0)
            s2 = np.maximum(gaussian_filter(b * b, 1.5, truncate=3.5) - m2 * m2, 0.0)
            s12 = gaussian_filter(a * b, 1.5, truncate=3.5) - m1 * m2
            l_v = float(np.clip(np.mean((2 * m1 * m2 + C1) / (m1 * m1 + m2 * m2 + C1)), 1e-6, 1.0))
            cs_v = float(np.clip(np.mean((2 * s12 + C2) / (s1 + s2 + C2)), 1e-6, 1.0))
            mcs.append(cs_v)
            if s < 3:
                h, wd = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
                a = a[:h, :wd].reshape(h // 2, 2, wd // 2, 2).mean(axis=(1, 3))
                b = b[:h, :wd].reshape(h // 2, 2, wd // 2, 2).mean(axis=(1, 3))
            else:
                last_l = l_v
        ch_scores.append(float(np.prod(np.array(mcs) ** w) * (last_l ** w[-1])))
    msssim = float(np.mean(ch_scores))
    return fsimc, msssim, 0.60 * fsimc + 0.40 * msssim


def load_v4(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = PixelPlayRestormer(build_restormer(in_channels=int(ckpt.get("in_channels", 5))))
    m.load_state_dict(ckpt["ema_state_dict"], strict=True)
    return m.to(device).eval()


def load_v1(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net = NAFNet(img_channel=3, out_channel=3, width=32, middle_blk_num=12, enc_blk_nums=[2, 2, 4, 8], dec_blk_nums=[2, 2, 2, 2])
    m = PixelPlayRestormer(net)
    m.load_state_dict(ckpt["ema_state_dict"], strict=True)
    return m.to(device).eval()


def predict_d4_tta(model, x_in, skip_rgb):
    acc = torch.zeros_like(skip_rgb)
    for flip in (False, True):
        xf = torch.flip(x_in, dims=[3]) if flip else x_in
        sf = torch.flip(skip_rgb, dims=[3]) if flip else skip_rgb
        for k in range(4):
            xr = torch.rot90(xf, k, dims=[2, 3]) if k > 0 else xf
            sr = torch.rot90(sf, k, dims=[2, 3]) if k > 0 else sf
            out = model(xr, sr)
            if k > 0:
                out = torch.rot90(out, -k, dims=[2, 3])
            if flip:
                out = torch.flip(out, dims=[3])
            acc += out
    return torch.clamp(acc / 8.0, 0.0, 1.0)


def score_list(preds, tgt_u8_list):
    res = [fsim_msssim_split(to_rgb_u8(p), t) for p, t in zip(preds, tgt_u8_list)]
    m = np.mean(res, axis=0)
    return float(m[0]), float(m[1]), float(m[2])


def freq_blend(p_rest, p_naf, w_low, w_high, sigma=2.5):
    """Frequency-band blend: separate weight for low-freq haze/color vs high-freq texture/edges."""
    out = torch.empty_like(p_rest)
    for i in range(p_rest.shape[0]):
        a = p_rest[i].permute(1, 2, 0).numpy()
        b = p_naf[i].permute(1, 2, 0).numpy()
        a_low = cv2.GaussianBlur(a, (0, 0), sigma)
        b_low = cv2.GaussianBlur(b, (0, 0), sigma)
        low = w_low * a_low + (1.0 - w_low) * b_low
        high = w_high * (a - a_low) + (1.0 - w_high) * (b - b_low)
        out[i] = torch.from_numpy(np.clip(low + high, 0.0, 1.0)).permute(2, 0, 1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4_ckpt", type=str, default="checkpoints/best_restormer.pt")
    parser.add_argument("--v1_ckpt", type=str, default="checkpoints/v1_best.pt")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m4 = load_v4(args.v4_ckpt, device)
    m1 = load_v1(args.v1_ckpt, device)

    data_dir = find_data_dir()
    _, val_paths = get_splits(data_dir, save_json=False)
    stage1_dir = data_dir / "train" / "stage1"

    # Evaluate on BOTH REAL_VAL and SYNTH_TEST_VAL
    synth_p1, synth_p4, synth_tgt = None, None, None
    for label, mode, paths in [
        ("REAL_VAL (400)", "val_real", val_paths),
        ("SYNTH_TEST_VAL (200)", "val_synth_hard", val_paths[:200]),
    ]:
        ds = FullResRestormerDataset(paths, stage1_dir, mode=mode)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        sk_l, p1_l, p4_l, tg_l = [], [], [], []
        with torch.inference_mode():
            for x5, sk, tgt in loader:
                x5d, skd = x5.to(device), sk.to(device)
                sk_l.append(sk)
                p1_l.append(predict_d4_tta(m1, skd, skd).cpu())
                p4_l.append(predict_d4_tta(m4, x5d, skd).cpu())
                tg_l.append(tgt)
        sk_t, p1_t, p4_t, tg_t = torch.cat(sk_l), torch.cat(p1_l), torch.cat(p4_l), torch.cat(tg_l)
        tu = [to_rgb_u8(t) for t in tg_t]
        f0, m0, t0 = score_list(sk_t, tu)
        f1, m1s, t1 = score_list(p1_t, tu)
        f4, m4s, t4 = score_list(p4_t, tu)
        print(f"{label}:", flush=True)
        print(f"  PREF+NOTCH        : FSIMc={f0:.5f} MS-SSIM={m0:.5f} Total={t0:.5f}", flush=True)
        print(f"  V1 (pref+notch+D4): FSIMc={f1:.5f} MS-SSIM={m1s:.5f} Total={t1:.5f}", flush=True)
        print(f"  V4 Restormer (+D4): FSIMc={f4:.5f} MS-SSIM={m4s:.5f} Total={t4:.5f}", flush=True)
        if mode == "val_synth_hard":
            synth_p1, synth_p4, synth_tgt = p1_t, p4_t, tu

    # Tune linear + frequency-band blend on SYNTH_TEST_VAL (includes 0.0 so ENS >= max(V1, V4))
    best_wl, best_wh, best_stats = 1.0, 1.0, score_list(synth_p4, synth_tgt)
    for wl in (0.0, 0.3, 0.5, 0.7, 0.85, 1.0):
        for wh in (0.0, 0.3, 0.5, 0.7, 0.85, 1.0):
            if wl == 1.0 and wh == 1.0:
                continue
            b = freq_blend(synth_p4, synth_p1, wl, wh)
            st = score_list(b, synth_tgt)
            if st[2] > best_stats[2]:
                best_wl, best_wh, best_stats = wl, wh, st
    print(f"BEST ENS (w_low={best_wl}, w_high={best_wh}): FSIMc={best_stats[0]:.5f} MS-SSIM={best_stats[1]:.5f} Total={best_stats[2]:.5f}", flush=True)

    # Export submission_v4.csv
    test_dir = Path(os.environ.get("TEST_DIR", data_dir / "test"))
    test_paths = sorted(test_dir.glob("*.png"))
    test_loader = DataLoader(FullResRestormerDataset(test_paths, None, mode="test"), batch_size=args.batch_size, shuffle=False, num_workers=0)

    rows = []
    with torch.inference_mode():
        for x5, sk, image_ids in test_loader:
            x5d, skd = x5.to(device), sk.to(device)
            p4 = predict_d4_tta(m4, x5d, skd).cpu()
            if best_wl == 1.0 and best_wh == 1.0:
                final_pred = p4
            else:
                p1 = predict_d4_tta(m1, skd, skd).cpu()
                final_pred = freq_blend(p4, p1, best_wl, best_wh)
            for image_id, tile in zip(image_ids, final_pred):
                rows.append(submission_row(image_id, tile))

    out_path = Path("submission_v4.csv")
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("image_id", "image_b64"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_path}", flush=True)


if __name__ == "__main__":
    main()
