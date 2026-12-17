"""Shared PNG restoration with a learned mixture of sky, nebula and star corrections."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import bounded_residual
from .tone import FrameTone, apply_tone
from .wavelet import WaveletGains

LEGACY_JOINT = "joint-naf-unet-rgb-priors-context-v1"
ASTRO_JOINT = "joint-naf-unet-rgb-astro-v2"
WAVELET_JOINT = "joint-naf-unet-rgb-wavelet-v3"
JOINT = "joint-naf-unet-rgb-tone-v4"
JOINT_VERSIONS = (LEGACY_JOINT, ASTRO_JOINT, WAVELET_JOINT, JOINT)
_STEP = 16


def _tone_grid(delta):
    """Overlapping averages form a smooth field, not independent patch exposures."""
    grid = F.avg_pool2d(delta, _STEP, ceil_mode=True, count_include_pad=False)
    for _ in range(2):
        grid = F.avg_pool2d(grid, 15, stride=1, padding=7, count_include_pad=False)
    return grid


def _project(rgb, delta, grid):
    # The fourth plane is a signed luminance detail change, not a tone estimate.
    detail = delta[:, 3:4] if delta.size(1) == 4 else 0
    delta = delta[:, :3]
    # Smooth the proposed adjustment, never the original stars or nebulosity.
    tone = F.interpolate(grid, scale_factor=_STEP, mode="bilinear", align_corners=False)
    tone = tone[..., :rgb.size(2), :rgb.size(3)]
    # Confine subtraction protection to near-white cores. Applying it to
    # midtones steepens stellar profiles whenever the background is darkened.
    tone = tone + (-tone).relu() * rgb.pow(8)

    def highpass(x):
        return x - F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)

    # Constrain detail by evidence in the source, not by the learned mask boundary.
    limit = 0.001 + 0.65 * highpass(rgb).abs()
    return tone + limit * torch.tanh(highpass(delta) / limit) + detail


def _render(rgb, correction):
    # Reserve 10% of the source slope even deep in the saturation shoulder.
    bounded = bounded_residual(rgb, correction / 0.9)
    return torch.lerp(rgb, bounded, 0.9).clamp(0, 1)


@torch.inference_mode()
def render_frame(source: np.ndarray, delta: np.ndarray, device: torch.device, *, controls=None) -> np.ndarray:
    """Build one tone grid after stitching the raw residuals. Bound GPU memory by rows."""
    residual = torch.from_numpy(delta).permute(2, 0, 1)[None]
    grid = _tone_grid(residual[:, :3]).to(device)
    h, w = source.shape[:2]
    result = np.empty((h, w, 3), dtype=np.float32)
    maximum = np.iinfo(source.dtype).max
    # Align stripes to grid cells and include a cell for interpolation and the 5x5 filter.
    rows = max(1, 1024 * 1024 // (w * _STEP)) * _STEP
    for y in range(0, h, rows):
        start, end = max(y - _STEP, 0), min(y + rows + _STEP, h)
        rgb = np.divide(source[start:end], maximum, dtype=np.float32, order="C")
        rgb = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device)
        section = grid[:, :, start // _STEP:(end + _STEP - 1) // _STEP]
        correction = _project(rgb, residual[:, :, start:end].to(device), section)
        base = rgb if controls is None else apply_tone(rgb, controls)
        pixels = _render(base, correction)[0, :, y-start:y-start+rows]
        result[y:y+rows] = pixels.permute(1, 2, 0).cpu().numpy()
    return result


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
    """Joint RGB restoration with optional astronomy priors and wavelet gains."""

    def __init__(self, width: int = 32, *, architecture: str = JOINT):
        super().__init__()
        self.architecture = architecture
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
        # Append after the v1 parameters to preserve their AdamW parameter order.
        self.astro = None
        if architecture != LEGACY_JOINT:
            self.astro = nn.Conv2d(6, width, 1, bias=False)
            nn.init.zeros_(self.astro.weight)
        self.wavelet = WaveletGains(width) if architecture in (WAVELET_JOINT, JOINT) else None
        self.tone = FrameTone() if architecture == JOINT else None

    def correction(self, x: torch.Tensor) -> torch.Tensor:
        full = self.stem(x[:, :6])
        if self.astro is not None:
            full = full + self.astro(x[:, 9:])
        half = self.half_res(full)
        quarter = self.quarter_res(half) + self.context(x[:, 6:9])
        features = self.bottleneck(quarter)
        for up, skip in zip(self.up, (quarter, half, full)):
            features = up(features, skip)

        # Keep routing and the final small RGB corrections in FP32 under autocast.
        # A little prior mass lets the gate recover even from a zero-valued mask.
        prior_logits = (x[:, 3:6].float() + 0.01).log()
        weights = (prior_logits + self.gate(features).float()).softmax(dim=1)
        deltas = torch.stack([expert(features) for expert in self.experts], dim=1).float()
        delta = (weights.unsqueeze(2) * deltas).sum(dim=1)
        if self.wavelet is None:
            return delta
        return torch.cat((delta, self.wavelet(features, x[:, :3].float())), dim=1)

    def forward(self, x: torch.Tensor, *, controls=None, return_proposal: bool = False):
        rgb = x[:, :3].float()
        delta = self.correction(x)
        correction = _project(rgb, delta, _tone_grid(delta[:, :3]))
        if self.tone is not None:
            # Standalone forward treats x as a full frame. Crops must share controls.
            if controls is None:
                controls = self.tone(F.adaptive_avg_pool2d(rgb, 16))
            rgb = apply_tone(rgb, controls)
        prediction = _render(rgb, correction)
        if return_proposal:
            return prediction, rgb + correction
        return prediction
