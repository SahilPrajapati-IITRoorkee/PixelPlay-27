import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import RestorationDataset
from metrics import find_data_dir, pixelplay_score_single, submission_row, to_rgb_u8
from model import PixelPlayNAFNet
from nafnet_arch import NAFNet
from splits import get_splits


def load_trained_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    in_channels = int(ckpt.get("in_channels", 3))
    net = NAFNet(
        img_channel=in_channels,
        out_channel=3,
        width=32,
        middle_blk_num=12,
        enc_blk_nums=[2, 2, 4, 8],
        dec_blk_nums=[2, 2, 2, 2],
    )
    model = PixelPlayNAFNet(net)
    state = ckpt["ema_state_dict"] if "ema_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def predict_tta(model, x_in, raw_rgb):
    pred_norm = model(x_in, raw_rgb)
    x_flip = torch.flip(x_in, dims=[3])
    r_flip = torch.flip(raw_rgb, dims=[3])
    pred_flip = torch.flip(model(x_flip, r_flip), dims=[3])
    return torch.clamp(0.5 * (pred_norm + pred_flip), 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output", type=str, default="submission.csv")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model(ckpt_path, device)

    data_dir = find_data_dir()
    _, val_paths = get_splits(data_dir, save_json=False)
    val_ds = RestorationDataset(val_paths, target_dir=data_dir / "train" / "stage1", train=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    val_raw = []
    val_restored = []
    val_target = []
    with torch.inference_mode():
        for x_in, raw_rgb, target in val_loader:
            pred = predict_tta(model, x_in.to(device), raw_rgb.to(device)).cpu()
            val_raw.append(raw_rgb)
            val_restored.append(pred)
            val_target.append(target)

    val_raw = torch.cat(val_raw, dim=0)
    val_restored = torch.cat(val_restored, dim=0)
    val_target = torch.cat(val_target, dim=0)

    raw_u8_list = [to_rgb_u8(t) for t in val_raw]
    tgt_u8_list = [to_rgb_u8(t) for t in val_target]
    raw_scores = [pixelplay_score_single(r, t) for r, t in zip(raw_u8_list, tgt_u8_list)]
    raw_mean = float(np.mean(raw_scores))

    alphas = [round(i * 0.05, 2) for i in range(21)]
    best_alpha = 0.0
    best_mean = raw_mean
    best_scores = raw_scores
    restored_mean = None

    for alpha in alphas:
        if alpha == 0.0:
            continue
        blended = alpha * val_restored + (1.0 - alpha) * val_raw
        scores = [pixelplay_score_single(to_rgb_u8(b), t) for b, t in zip(blended, tgt_u8_list)]
        mean_score = float(np.mean(scores))
        if alpha == 1.0:
            restored_mean = mean_score
        if mean_score > best_mean:
            best_mean = mean_score
            best_alpha = alpha
            best_scores = scores

    print(f"Validation raw score:      {raw_mean:.6f}")
    print(f"Validation restored score: {restored_mean:.6f}")
    print(f"Validation blended score:  {best_mean:.6f} (alpha={best_alpha:.2f})")

    worse = [
        (val_paths[i].stem, raw_scores[i], best_scores[i])
        for i in range(len(val_paths))
        if best_scores[i] < raw_scores[i]
    ]
    print(f"Validation tiles scoring below raw input: {len(worse)}/{len(val_paths)}")
    for stem, rs, bs in worse[:20]:
        print(f"  {stem}: raw={rs:.6f} -> blended={bs:.6f}")
    if len(worse) > 20:
        print(f"  ... and {len(worse) - 20} more")

    test_dir = Path(os.environ.get("TEST_DIR", data_dir / "test"))
    test_paths = sorted(test_dir.glob("*.png"))
    if not test_paths:
        raise ValueError(f"No test PNGs found in {test_dir}")

    test_ds = RestorationDataset(test_paths, target_dir=None, train=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    rows = []
    with torch.inference_mode():
        for x_in, raw_rgb, image_ids in test_loader:
            pred = predict_tta(model, x_in.to(device), raw_rgb.to(device)).cpu()
            final_pred = best_alpha * pred + (1.0 - best_alpha) * raw_rgb
            for image_id, tile in zip(image_ids, final_pred):
                rows.append(submission_row(image_id, tile))

    out_path = Path(args.output)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("image_id", "image_b64"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_path} (alpha={best_alpha:.2f})")


if __name__ == "__main__":
    main()
