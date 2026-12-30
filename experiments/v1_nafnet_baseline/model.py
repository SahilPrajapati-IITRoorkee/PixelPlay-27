from pathlib import Path

import torch
import torch.nn as nn

from nafnet_arch import NAFNet

DEFAULT_WEIGHTS = Path("weights/NAFNet-SIDD-width32.pth")


class PixelPlayNAFNet(nn.Module):
    """Wraps NAFNet residual backbone with external raw-RGB skip and [0, 1] clamp."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x_in, raw_rgb):
        residual = self.net(x_in)
        return torch.clamp(raw_rgb + residual, 0.0, 1.0)


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ("params", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def build_model(pretrained_path=DEFAULT_WEIGHTS, in_channels=3):
    """Build width-32 NAFNet and load official pretrained weights (never random init)."""
    weights_path = Path(pretrained_path)
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Pretrained weights not found at {weights_path}. "
            "Never train from random initialization."
        )

    net = NAFNet(
        img_channel=in_channels,
        out_channel=3,
        width=32,
        middle_blk_num=12,
        enc_blk_nums=[2, 2, 4, 8],
        dec_blk_nums=[2, 2, 2, 2],
    )

    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    src_state = _extract_state_dict(ckpt)
    dst_state = net.state_dict()

    matched = []
    skipped = []
    new_state = {}
    for k, v in src_state.items():
        clean_k = k[7:] if k.startswith("module.") else k
        if clean_k not in dst_state:
            skipped.append((clean_k, "missing_in_model"))
            continue
        if v.shape == dst_state[clean_k].shape:
            new_state[clean_k] = v
            matched.append(clean_k)
        elif clean_k == "intro.weight" and in_channels > v.shape[1] and v.shape[0] == dst_state[clean_k].shape[0]:
            # Zero-init any extra channels beyond pretrained RGB
            padded = torch.zeros_like(dst_state[clean_k])
            padded[:, : v.shape[1]] = v
            new_state[clean_k] = padded
            matched.append(f"{clean_k} (padded 3->{in_channels})")
        else:
            skipped.append((clean_k, f"shape {tuple(v.shape)} != {tuple(dst_state[clean_k].shape)}"))

    missing_keys = [k for k in dst_state if k not in new_state]
    if not matched or missing_keys:
        raise RuntimeError(
            f"Incomplete pretrained load from {weights_path}: "
            f"matched={len(matched)}, missing={missing_keys}, skipped={skipped}"
        )

    net.load_state_dict(new_state, strict=True)
    print(f"Loaded pretrained weights from {weights_path}: matched={len(matched)}, skipped={len(skipped)}")
    if skipped:
        print(f"Skipped tensors: {skipped}")

    return PixelPlayNAFNet(net)
