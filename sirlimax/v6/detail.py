"""Source-supported detail changes on top of the migrated V4 corrections."""
import torch
from torch import nn
from torch.nn import functional as F

from ..v5.isp import _BANDS, _luma, _mean, _stars
from ..wavelet import _smooth, decompose


def _footprint(x):
    stars = _stars(x)
    wings = _mean(F.max_pool2d(stars, 7, 1, 3), 3)
    return torch.maximum(stars, wings)


class DetailHeads(nn.Conv2d):
    """Five adaptive wavelet adjustments, four contrast gains and four stellar gains."""

    def __init__(self, width):
        super().__init__(width, len(_BANDS) + 8, 1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, features, x):
        wave, contrast, stars = super().forward(features).float().split((len(_BANDS), 4, 4), dim=1)
        snr, dust, _, coherence = x[:, 15:19].split(1, dim=1)
        structure = torch.maximum(dust, coherence)
        footprint = _footprint(x)
        # Remove compact positive peaks before filtering, not just at the output:
        # otherwise a bright core contributes negative coefficients in nearby sky.
        light = _luma(x[:, :3])
        light = light - footprint * (light - _mean(light, 7)).relu()
        detail = 0
        for i, ((step, cut, boost), band) in enumerate(zip(_BANDS, decompose(light))):
            gain = wave[:, i:i+1]
            if step > 1:
                gain = _mean(gain, step - 1)
            gain = gain.tanh()
            # Require more structural evidence at fine scales. Opposite half-waves
            # share their slope at zero, so even SNR=0 and SNR=1 can train the head.
            trust = snr - (1 - i / (len(_BANDS) - 1)) * snr * (1 - snr) * (1 - structure)
            up, down = boost * trust, cut * (1 - trust)
            adjustment = 0.5 * ((up + down) * gain + (up - down) * gain.abs())
            detail = detail + band * adjustment
        # V4 already permits +/- 50% per band. Keep room for that entire range.
        detail = 0.5 * detail * (1 - footprint)
        contrast = contrast * ((0.2 + 0.8 * torch.maximum(snr, dust)) * (1 - footprint))
        return torch.cat((detail, contrast, stars), dim=1)


_GRID = 4


def _pool_frame(x):
    # Stitched HWC views can be strided slices of a much wider tensor. Bound the
    # contiguous copy made internally by pooling to one aligned stripe.
    rows = _GRID * max(1, 1024 * 1024 // (_GRID * x.size(3)))
    grids = [F.avg_pool2d(stripe, _GRID, ceil_mode=True, count_include_pad=False)
             for stripe in x.split(rows, dim=2)]
    return grids[0] if len(grids) == 1 else torch.cat(grids, dim=2)


def contrast_delta(rgb, gains):
    """Apply 16/32/64/128 px contrast once, in coordinates of the stitched frame."""
    light = _luma(_pool_frame(rgb))
    maps = _pool_frame(gains)
    detail = 0
    # The five B3 taps span four intervals. Work entirely on a quarter-size
    # grid; only the summed luminance adjustment returns to full resolution.
    for i, span in enumerate((16, 32, 64, 128)):
        step = span // (4 * _GRID)
        surround = _smooth(light, step)
        gain = maps[:, i:i+1]
        if step > 1:
            gain = _mean(gain, step - 1)
        detail = detail + gain.tanh() * (light - surround)
        light = surround
    change = F.interpolate(0.3 * detail, scale_factor=_GRID, mode='bilinear', align_corners=False)
    return change[..., :rgb.size(2), :rgb.size(3)]


def star_delta(x, gains, shrink=1., star_color=1.):
    """Adjust only the stellar excess above the local RGB surround, never the sky."""
    rgb = x[:, :3]
    excess = (rgb - _mean(rgb, 7)).relu()
    light = _luma(excess)
    peak = F.max_pool2d(light, 9, 1, 4)
    profile = light / peak.clamp_min(1e-6)
    size, flux, halo, color = gains.tanh().split(1, dim=1)
    # Narrow the profile by taking more from the wings than the core. A separate
    # flux gain acts more on faint stars (apparent density) than on bright anchors.
    shape = (0.4 * size * (profile - 0.75) + 0.35 * flux * (1 - 0.65 * peak)
             - 0.25 * halo * (1 - profile).square())
    change = shrink * shape * excess + 0.4 * star_color * color * (excess - light)
    # Limit subtraction per channel even when shape and chroma reinforce one
    # another. No negative annulus can be painted outside the measured excess.
    return (_footprint(x) * change).clamp(min=-0.8 * excess, max=1 - rgb)
