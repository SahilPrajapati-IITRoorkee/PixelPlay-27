from pathlib import Path

import torch
import torch.nn as nn

from restormer_arch import Restormer

DEFAULT_WEIGHTS = Path("weights/real_denoising.pth")


class PixelPlayRestormer(nn.Module):
    """Wraps 5-channel Restormer residual backbone with external skip to cleaned RGB and [0, 1] clamp."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x5, skip_rgb):
        return torch.clamp(skip_rgb + self.net(x5), 0.0, 1.0)


def build_restormer(in_channels=5):
    return Restormer(
        inp_channels=in_channels,
        out_channels=3,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type="BiasFree",
    )


def build_model(pretrained_path=DEFAULT_WEIGHTS, in_channels=5):
    wp = Path(pretrained_path)
    if not wp.is_file():
        raise FileNotFoundError(f"Pretrained weights not found at {wp}")

    net = build_restormer(in_channels=in_channels)
    ckpt = torch.load(wp, map_location="cpu", weights_only=True)
    src = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
    dst = net.state_dict()

    new_state = {}
    matched = 0
    for k, target_t in dst.items():
        ck = k
        if ck not in src:
            raise RuntimeError(f"Missing key {ck} in {wp}")
        v = src[ck]
        if v.shape == target_t.shape:
            new_state[k] = v
            matched += 1
        elif k == "patch_embed.proj.weight" and in_channels > v.shape[1] and v.shape[0] == target_t.shape[0]:
            padded = torch.zeros_like(target_t)
            padded[:, : v.shape[1]] = v
            new_state[k] = padded
            matched += 1
            print(f"Restormer patch_embed.proj.weight: copied RGB 3ch, zero-init channels 3..{in_channels-1}")
        else:
            raise RuntimeError(f"Shape mismatch for {k}: {tuple(v.shape)} vs {tuple(target_t.shape)}")

    net.load_state_dict(new_state, strict=True)
    params = sum(p.numel() for p in net.parameters())
    print(f"Loaded Restormer from {wp}: matched={matched}/{len(dst)}, params={params:,}")
    return PixelPlayRestormer(net)
