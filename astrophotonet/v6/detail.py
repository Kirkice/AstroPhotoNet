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


def guard_wavelet(x, detail, strength, preserve=0.):
    """Attenuate locally amplified steps, not ordinary noise suppression."""
    light = _luma(x[:, :3].float())
    changed = light + detail
    support = x[:, 15:16] * torch.maximum(x[:, 16:17], x[:, 18:19])
    footprint = _footprint(x)
    weak = (1 - footprint) * (1 - support)
    if preserve:
        # Fade in across the subject boundary. Raw sky slopes are mostly noise.
        subject = ((x[:, 4:5] - .1) / .3).clamp(0, 1)
        protection = preserve * torch.maximum(subject, footprint)
    # Estimate amplification over a neighbourhood: per-pixel gain changes can
    # themselves cause steps. Diffuse only where wavelets introduced contrast.
    guarded = detail
    for axis, before, after in ((2, (0, 0, 1, 0), (0, 0, 0, 1)), (3, (1, 0, 0, 0), (0, 1, 0, 0))):
        slope = changed.diff(dim=axis)
        added = (slope.abs() - light.diff(dim=axis).abs()).relu()
        risk = _mean(F.max_pool2d(added, 3, 1, 1), 2)
        # Leave the gentle slopes of faint nebulosity intact even immediately
        # beside a strong step. Half response at 1.5% display luminance.
        power = slope.square()
        gain = (risk / (risk + .003)) * (power / (power + .015 ** 2))
        # Opposite endpoint changes conserve flux. Each pixel has at most
        # four neighbours; the centre weight stays nonnegative.
        # At full preservation only diffuse excess contrast on this particular
        # edge. A nearby jump must not cause diffusion of the source texture.
        if preserve:
            amount = protection.unfold(axis, 2, 1).amax(-1)
            slope = torch.lerp(slope, slope.sign() * added, amount)
        transfer = (.25 * strength) * weak.unfold(axis, 2, 1).amin(-1) * gain * slope
        guarded = guarded + (F.pad(transfer, after) - F.pad(transfer, before))
    return guarded


def _faint(peak):
    """Full protection up to 10% excess luminance, fading to bright anchors at 25%."""
    return ((0.25 - peak) / 0.15).clamp(0, 1)


class DetailHeads(nn.Conv2d):
    """Five adaptive wavelet adjustments, four contrast gains and four stellar gains."""

    def __init__(self, width):
        super().__init__(width, len(_BANDS) + 8, 1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, features, x, *, legacy=False):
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
            if not legacy:
                up = up * snr
            adjustment = 0.5 * ((up + down) * gain + (up - down) * gain.abs())
            detail = detail + band * adjustment
        # V4 already permits +/- 50% per band. Keep room for that entire range.
        detail = 0.5 * detail * (1 - footprint)
        contrast = contrast * ((0.2 + 0.8 * torch.maximum(snr, dust)) * (1 - footprint))
        if not legacy:
            # Bound positive contrast even if a large logit would saturate tanh.
            # Negative gains can still suppress noise where no signal is supported.
            contrast = torch.minimum(contrast, snr / (1 - snr).clamp_min(1e-3))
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


def star_delta(x, gains, shrink=1., star_color=1., protect=1.):
    """Adjust only the stellar excess above the local RGB surround, never the sky."""
    rgb = x[:, :3]
    excess = (rgb - _mean(rgb, 7)).relu()
    light = _luma(excess)
    peak = F.max_pool2d(light, 9, 1, 4)
    profile = light / peak.clamp_min(1e-6)
    size, flux, halo, color = gains.tanh().split(1, dim=1)
    if protect:
        # Narrowing and halo removal both sharpen; broadening does not.
        uncertain = protect * (1 - x[:, 15:16])
        size = size - uncertain * size.relu()
        halo = halo - uncertain * halo.relu()
    # Narrow the profile by taking more from the wings than the core. A separate
    # flux gain acts more on faint stars (apparent density) than on bright anchors.
    shape = (0.4 * size * (profile - 0.75) + 0.35 * flux * (1 - 0.65 * peak)
             - 0.25 * halo * (1 - profile).square())
    if protect:
        # Protect faint stars against subtraction, but give bright stars room
        # to shrink and guard their already bright cores against extra gain.
        faint = _faint(peak)
        shape = shape + protect * (0.75 * faint * (-shape).relu()
                                   - 0.5 * (1 - faint) * profile * shape.relu())
    change = shrink * shape * excess + 0.4 * star_color * color * (excess - light)
    # Limit subtraction per channel even when shape and chroma reinforce one
    # another. No negative annulus can be painted outside the measured excess.
    return (_footprint(x) * change).clamp(min=-0.8 * excess, max=1 - rgb)
