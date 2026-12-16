"""Shared PNG restoration with a learned mixture of sky, nebula and star corrections."""
import torch
from torch import nn
from torch.nn import functional as F

from .model import bounded_residual

JOINT = "joint-naf-unet-rgb-priors-context-v1"


class _GatedResidual(nn.Module):
    def __init__(self, channels: int, *, spatial: bool):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        expanded = 2 * channels
        self.expand = nn.Conv2d(channels, expanded, 1)
        self.mix = (nn.Conv2d(expanded, expanded, 3, padding=1, groups=expanded)
                    if spatial else nn.Identity())
        self.project = nn.Conv2d(channels, channels, 1)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize channels per pixel, never across the current tile.
        features = self.norm(x.movedim(1, -1)).movedim(-1, 1)
        a, b = self.mix(self.expand(features)).chunk(2, dim=1)
        return x + self.scale.to(x.dtype) * self.project(a * b)


def _block(channels: int) -> nn.Sequential:
    """NAF-style spatial mixing followed by a gated pointwise feed-forward layer."""
    return nn.Sequential(_GatedResidual(channels, spatial=True), _GatedResidual(channels, spatial=False))


def _down(source: int, dest: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(source, dest, 2, stride=2), _block(dest))


class _Up(nn.Module):
    def __init__(self, source: int, dest: int):
        super().__init__()
        self.reduce = nn.Conv2d(source, dest, 1)
        self.mix = _block(dest)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(self.reduce(x), size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.mix(x + skip)


def _zero_head(width: int) -> nn.Conv2d:
    head = nn.Conv2d(width, 3, 1)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


class JointRestorer(nn.Module):
    """Input: RGB, sky/nebula/star priors, then aligned low-resolution scene RGB."""

    architecture = JOINT

    def __init__(self, width: int = 32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(6, width, 3, padding=1), _block(width))
        self.half_res = _down(width, 2 * width)
        self.quarter_res = _down(2 * width, 3 * width)
        self.context = nn.Sequential(nn.AvgPool2d(4), nn.Conv2d(3, 3 * width, 3, padding=1), _block(3 * width))
        self.bottleneck = nn.Sequential(_down(3 * width, 4 * width), _block(4 * width))
        self.up = nn.ModuleList(_Up((i + 1) * width, i * width) for i in (3, 2, 1))

        # Broader sampling for diffuse backgrounds, compact support for stellar cores.
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, 3, padding=d, dilation=d, groups=width),
                          nn.SiLU(), _zero_head(width))
            for d in (3, 2, 1)
        )
        self.gate = _zero_head(width)

    def forward(self, x: torch.Tensor, *, return_proposal: bool = False):
        """Train on the final blend, retaining the pre-shoulder proposal for clipping loss."""
        full = self.stem(x[:, :6])
        half = self.half_res(full)
        quarter = self.quarter_res(half) + self.context(x[:, 6:])
        features = self.bottleneck(quarter)
        for up, skip in zip(self.up, (quarter, half, full)):
            features = up(features, skip)

        # Keep routing and the final small RGB corrections in FP32 under autocast.
        # A little prior mass lets the gate recover even from a zero-valued mask.
        prior_logits = (x[:, 3:6].float() + 0.01).log()
        weights = (prior_logits + self.gate(features).float()).softmax(dim=1)
        deltas = torch.stack([expert(features) for expert in self.experts], dim=1).float()
        correction = (weights.unsqueeze(2) * deltas).sum(dim=1)
        rgb = x[:, :3].float()
        prediction = bounded_residual(rgb, correction).clamp(0, 1)
        if return_proposal:
            return prediction, rgb + correction
        return prediction
