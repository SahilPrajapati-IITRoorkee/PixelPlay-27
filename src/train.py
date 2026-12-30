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

from dataset import FullResRestormerDataset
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
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=torch.float32) / 16.0
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", kx.t().contiguous().view(1, 1, 3, 3))
        self.register_buffer("rgb_w", torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1))

    def _grad_mag(self, img):
        y = (img * self.rgb_w).sum(dim=1, keepdim=True)
        yp = F.pad(y, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(yp, self.kx)
        gy = F.conv2d(yp, self.ky)
        return torch.sqrt(gx * gx + gy * gy + 1e-8)

    def forward(self, pred, target):
        return F.l1_loss(self._grad_mag(pred.float()), self._grad_mag(target.float()))


class FocalFrequencyLoss(nn.Module):
    """Jiang et al., ICCV 2021 — combats spectral bias & sharpens phase congruency + removes moire."""

    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, pred, target):
        pf = torch.fft.rfft2(pred.float(), norm="ortho")
        tf = torch.fft.rfft2(target.float(), norm="ortho")
        diff_sq = (pf.real - tf.real) ** 2 + (pf.imag - tf.imag) ** 2
        with torch.no_grad():
            amp = torch.sqrt(diff_sq + 1e-12) ** self.alpha
            w = amp / (amp.amax(dim=(-2, -1), keepdim=True) + 1e-8)
        return (w * diff_sq).mean()


class MetricAlignedLoss(nn.Module):
    """0.20*Charbonnier + 0.35*(1 - MS-SSIM_4) + 0.15*Scharr_L1 + 0.10*FFL (all float32)."""

    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps
        self.msssim = DifferentiableMSSSIM()
        self.scharr = ScharrGradientLoss()
        self.ffl = FocalFrequencyLoss(alpha=1.0)

    def forward(self, pred, target):
        pf, tf = pred.float(), target.float()
        charb = torch.sqrt((pf - tf) ** 2 + self.eps * self.eps).mean()
        ms = 1.0 - self.msssim(pf, tf)
        sc = self.scharr(pf, tf)
        fl = self.ffl(pf, tf)
        return 0.20 * charb + 0.35 * ms + 0.15 * sc + 0.10 * fl


class EMA:
    def __init__(self, model, decay=0.995):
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


def evaluate(ema_model, loader, device):
    ema_model.eval()
    scores = []
    with torch.inference_mode():
        for x5, skip_rgb, target in loader:
            pred = ema_model(x5.to(device), skip_rgb.to(device))
            for i in range(pred.shape[0]):
                scores.append(pixelplay_score_single(to_rgb_u8(pred[i]), to_rgb_u8(target[i])))
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_train", type=int, default=None)
    parser.add_argument("--max_val", type=int, default=None)
    parser.add_argument("--val_every", type=int, default=2)
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--ckpt_path", type=str, default="checkpoints/best_restormer.pt")
    parser.add_argument("--force_overwrite", action="store_true")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    workers = 4 if device.type == "cuda" else 0
    print(f"Device: {device}, AMP: {use_amp}, workers: {workers}, epochs: {args.epochs}, lr: {args.lr}", flush=True)

    data_dir = find_data_dir()
    print(f"DATA_DIR = {data_dir}", flush=True)
    train_paths, val_paths = get_splits(data_dir, save_json=False)
    if args.max_train is not None:
        train_paths = train_paths[: args.max_train]
    val_real_paths = val_paths[: args.max_val] if args.max_val is not None else val_paths
    val_synth_paths = val_paths[: args.max_val] if args.max_val is not None else val_paths[:200]

    stage1_dir = data_dir / "train" / "stage1"
    train_ds = FullResRestormerDataset(train_paths, stage1_dir, mode="train", seed=SEED)
    val_real_ds = FullResRestormerDataset(val_real_paths, stage1_dir, mode="val_real")
    val_synth_ds = FullResRestormerDataset(val_synth_paths, stage1_dir, mode="val_synth_hard")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=workers, pin_memory=use_amp)
    val_real_loader = DataLoader(val_real_ds, batch_size=args.batch_size, shuffle=False, num_workers=workers, pin_memory=use_amp)
    val_synth_loader = DataLoader(val_synth_ds, batch_size=args.batch_size, shuffle=False, num_workers=workers, pin_memory=use_amp)

    model = build_model(args.weights, in_channels=5).to(device)
    ema = EMA(model, decay=0.995)
    criterion = MetricAlignedLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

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
        raise FileExistsError(f"{ckpt_path} already exists.")

    log_path = Path("logs/train_v4.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "real_val", "synth_test_val", "best_synth", "lr"])

    best_synth = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, num_batches = 0.0, 0
        for x5, skip_rgb, target in train_loader:
            x5 = x5.to(device, non_blocking=True)
            skip_rgb = skip_rgb.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(x5, skip_rgb)
            loss = criterion(pred, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}: {loss.item()}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            running_loss += float(loss.item())
            num_batches += 1

        avg_loss = running_loss / max(1, num_batches)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        if (epoch % args.val_every == 0) or (epoch == args.epochs):
            real_sc = evaluate(ema.ema_model, val_real_loader, device)
            synth_sc = evaluate(ema.ema_model, val_synth_loader, device)
            if synth_sc > best_synth:
                best_synth = synth_sc
                torch.save(
                    {
                        "epoch": epoch,
                        "ema_state_dict": ema.ema_model.state_dict(),
                        "real_val": real_sc,
                        "synth_test_val": synth_sc,
                        "in_channels": 5,
                    },
                    ckpt_path,
                )
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | loss={avg_loss:.5f} | "
                f"real_val={real_sc:.6f} | synth_test_val={synth_sc:.6f} | best_synth={best_synth:.6f} | lr={cur_lr:.2e}",
                flush=True,
            )
            with log_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([epoch, f"{avg_loss:.6f}", f"{real_sc:.6f}", f"{synth_sc:.6f}", f"{best_synth:.6f}", f"{cur_lr:.6e}"])


if __name__ == "__main__":
    main()
