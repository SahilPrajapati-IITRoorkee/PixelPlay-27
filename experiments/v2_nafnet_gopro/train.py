import argparse
import copy
import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import RestorationDataset
from metrics import find_data_dir, pixelplay_score_single, to_rgb_u8
from model import DEFAULT_WEIGHTS, build_model
from splits import SEED, get_splits


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DifferentiableMSSSIM(nn.Module):
    """Differentiable 4-scale RGB MS-SSIM (Gaussian sigma=1.5)."""

    def __init__(self, sigma=1.5, truncate=3.5):
        super().__init__()
        weights = torch.tensor([0.0448, 0.2856, 0.3001, 0.3695], dtype=torch.float32)
        self.register_buffer("weights", weights / weights.sum())
        radius = int(truncate * sigma + 0.5)
        coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
        g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g1d = g1d / g1d.sum()
        g2d = torch.outer(g1d, g1d)
        self.register_buffer("window", g2d.view(1, 1, g2d.shape[0], g2d.shape[1]).repeat(3, 1, 1, 1))
        self.pad = radius

    def _ssim_components(self, x, y):
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        mu_x = F.conv2d(x, self.window, padding=self.pad, groups=3)
        mu_y = F.conv2d(y, self.window, padding=self.pad, groups=3)
        mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
        sigma_x2 = torch.clamp(F.conv2d(x * x, self.window, padding=self.pad, groups=3) - mu_x2, min=0.0)
        sigma_y2 = torch.clamp(F.conv2d(y * y, self.window, padding=self.pad, groups=3) - mu_y2, min=0.0)
        sigma_xy = F.conv2d(x * y, self.window, padding=self.pad, groups=3) - mu_xy
        l_val = torch.clamp(((2.0 * mu_xy + c1) / (mu_x2 + mu_y2 + c1)).mean(dim=(2, 3)), min=1e-6, max=1.0)
        cs_val = torch.clamp(((2.0 * sigma_xy + c2) / (sigma_x2 + sigma_y2 + c2)).mean(dim=(2, 3)), min=1e-6, max=1.0)
        return l_val, cs_val

    def forward(self, pred, target):
        a, b = pred.float(), target.float()
        mcs, last_l = [], None
        for s in range(4):
            l_val, cs_val = self._ssim_components(a, b)
            mcs.append(cs_val)
            if s < 3:
                a = F.avg_pool2d(a, kernel_size=2, stride=2)
                b = F.avg_pool2d(b, kernel_size=2, stride=2)
            else:
                last_l = l_val
        ch_scores = torch.prod(torch.stack(mcs, dim=-1) ** self.weights, dim=-1) * (last_l ** self.weights[-1])
        return ch_scores.mean()


class ScharrGradientLoss(nn.Module):
    """L1 loss on Scharr gradient magnitude of luma Y (aligned with FSIMc)."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=torch.float32) / 16.0
        ky = kx.t().contiguous()
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))
        self.register_buffer("rgb_w", torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1))

    def _grad_mag(self, img):
        y = (img * self.rgb_w).sum(dim=1, keepdim=True)
        y_pad = F.pad(y, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(y_pad, self.kx)
        gy = F.conv2d(y_pad, self.ky)
        return torch.sqrt(gx * gx + gy * gy + 1e-8)

    def forward(self, pred, target):
        return F.l1_loss(self._grad_mag(pred.float()), self._grad_mag(target.float()))


class RestorationLoss(nn.Module):
    def __init__(self, scharr_weight=0.15):
        super().__init__()
        self.msssim = DifferentiableMSSSIM()
        self.scharr = ScharrGradientLoss()
        self.scharr_weight = scharr_weight

    def forward(self, pred, target):
        l1 = F.l1_loss(pred.float(), target.float())
        ms_term = 0.4 * (1.0 - self.msssim(pred, target))
        scharr_term = self.scharr_weight * self.scharr(pred, target)
        return l1 + ms_term + scharr_term


class EMA:
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        for ema_b, b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)


def evaluate(ema_model, val_loader, device):
    ema_model.eval()
    raw_scores, ema_scores = [], []
    with torch.inference_mode():
        for x_in, raw_rgb, target in val_loader:
            pred = ema_model(x_in.to(device), raw_rgb.to(device))
            for i in range(pred.shape[0]):
                tgt_u8 = to_rgb_u8(target[i])
                raw_scores.append(pixelplay_score_single(to_rgb_u8(raw_rgb[i]), tgt_u8))
                ema_scores.append(pixelplay_score_single(to_rgb_u8(pred[i]), tgt_u8))
    return float(np.mean(raw_scores)), float(np.mean(ema_scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scharr_weight", type=float, default=0.15)
    parser.add_argument("--max_train", type=int, default=None)
    parser.add_argument("--max_val", type=int, default=None)
    parser.add_argument("--val_every", type=int, default=2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--ckpt_path", type=str, default="checkpoints/best_v2.pt")
    parser.add_argument("--force_overwrite", action="store_true")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    workers = 2 if device.type == "cuda" else 0
    print(f"Device: {device}, AMP: {use_amp}, num_workers: {workers}, scharr_weight: {args.scharr_weight}")

    data_dir = find_data_dir()
    print(f"DATA_DIR = {data_dir}")
    train_paths, val_paths = get_splits(data_dir, save_json=False)
    if args.max_train is not None:
        train_paths = train_paths[: args.max_train]
    if args.max_val is not None:
        val_paths = val_paths[: args.max_val]

    target_dir = data_dir / "train" / "stage1"
    train_ds = RestorationDataset(train_paths, target_dir=target_dir, train=True, seed=SEED)
    val_ds = RestorationDataset(val_paths, target_dir=target_dir, train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=workers, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=workers, pin_memory=use_amp)

    model = build_model(args.weights, arch="gopro", in_channels=3).to(device)
    ema = EMA(model, decay=0.99)
    criterion = RestorationLoss(scharr_weight=args.scharr_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = min(steps_per_epoch, total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = Path(args.ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_path.exists() and not args.force_overwrite:
        raise FileExistsError(f"{ckpt_path} already exists. Refusing to overwrite without --force_overwrite.")

    log_path = Path("logs/train_v2.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "raw_val_score", "ema_val_score", "best_val_score", "lr"])

    best_score, raw_score_ref, non_improving = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, num_batches = 0.0, 0
        for x_in, raw_rgb, target in train_loader:
            x_in = x_in.to(device, non_blocking=True)
            raw_rgb = raw_rgb.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(x_in, raw_rgb), target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}: {loss.item()}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)
            running_loss += float(loss.item())
            num_batches += 1

        avg_loss = running_loss / max(1, num_batches)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        if (epoch % args.val_every == 0) or (epoch == args.epochs):
            raw_score, ema_score = evaluate(ema.ema_model, val_loader, device)
            raw_score_ref = raw_score
            if ema_score > best_score:
                best_score = ema_score
                non_improving = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "arch": "gopro",
                        "ema_state_dict": ema.ema_model.state_dict(),
                        "best_val_score": best_score,
                        "raw_val_score": raw_score,
                        "in_channels": 3,
                    },
                    ckpt_path,
                )
            else:
                non_improving += 1

            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | loss={avg_loss:.5f} | "
                f"raw_val={raw_score:.6f} | ema_val={ema_score:.6f} | best={best_score:.6f} | lr={cur_lr:.2e}",
                flush=True,
            )
            with log_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, f"{avg_loss:.6f}", f"{raw_score:.6f}", f"{ema_score:.6f}", f"{best_score:.6f}", f"{cur_lr:.6e}"])
            if non_improving >= args.patience:
                print(f"Early stopping after {non_improving} non-improving validations.", flush=True)
                break

    print(f"Final summary: raw_val={raw_score_ref:.6f} vs best_val={best_score:.6f}", flush=True)
    if args.epochs > 1:
        assert best_score > raw_score_ref, f"Expected best ({best_score:.6f}) > raw ({raw_score_ref:.6f})"


if __name__ == "__main__":
    main()
