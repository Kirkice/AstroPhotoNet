"""Bounded adjustments of the starless plate; original stellar light bypasses the ISP."""
import torch
from torch import nn
from torch.nn import functional as F

from ..images import LUMA
from ..model import bounded_residual
from ..tone import apply_tone
from ..wavelet import decompose


# B3 dilation, maximum suppression and maximum boost relative to unit gain.
_BANDS = ((1, 0.60, 0.05), (2, 0.45, 0.15), (4, 0.25, 0.35),
          (8, 0.15, 0.45), (16, 0.10, 0.35))


def _luma(rgb):
    return sum(weight * rgb[:, i:i+1] for i, weight in enumerate(LUMA))


def _mean(x, radius):
    for padding in ((0, radius), (radius, 0)):
        kernel = (2 * padding[0] + 1, 2 * padding[1] + 1)
        x = F.avg_pool2d(x, kernel, stride=1, padding=padding, count_include_pad=False)
    return x


def _stars(x):
    return torch.maximum(x[:, 5:6], x[:, 14:15])


class WaveletGains(nn.Conv2d):
    """Change only measured starless coefficients, not the low-pass residual."""
    def __init__(self, width):
        super().__init__(width + len(_BANDS) + 1, len(_BANDS), 1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, features, x):
        planes = tuple(decompose(_luma(x[:, 15:18].float())))
        inputs = torch.cat((features, *(p.to(features.dtype) for p in planes)), dim=1)
        logits = super().forward(inputs).float()
        snr = x[:, 20:21]
        structure = torch.maximum(x[:, 21:22], x[:, 23:24])
        # Demand corroborating structure most strongly on the finest levels.
        ambiguous = snr * (1 - snr) * (1 - structure)
        detail = 0
        for i, (step, cut, boost) in enumerate(_BANDS):
            confidence = snr - (1 - i / (len(_BANDS) - 1)) * ambiguous
            gain = logits[:, i:i+1]
            if step > 1:
                gain = _mean(gain, step - 1)
            signed = gain.tanh()
            up, down = boost * confidence, cut * (1 - confidence)
            # Two half-waves with the mean of their slopes at zero. Unlike a
            # pair of ReLUs both extremes of SNR can train the zero-init head.
            change = 0.5 * ((up + down) * signed + (up - down) * signed.abs())
            detail = detail + planes[i] * change
        return detail * (1 - _stars(x))


def _tone_delta(rgb, fine, controls, strengths, *, field=None, signal=1., noise=1.):
    _, denoise, nebula, detail, color, background = strengths.split(1, dim=1)
    (black, exposure, stretch, saturation, red, blue, shadows, highlights,
     midtone, vibrance, contrast, chroma) = controls.split(1, dim=1)
    curve = torch.cat((black * background, exposure * nebula, stretch * nebula,
                       saturation * color, red * color, blue * color), dim=1)
    toned = apply_tone(rgb, curve)
    peak = toned.amax(dim=1, keepdim=True)
    gap = (peak - toned) / peak.clamp_min(1e-7)
    # Endpoint-preserving curves: lift shadows, compress highlights and pivot
    # contrast at half brightness. Vibrance favors weakly saturated colors.
    # The three light terms, including field exposure, can reduce the slope
    # by at most 0.30 + 0.35 + 0.30, even at extreme signed settings.
    light = nebula * (0.30 * (shadows * (1 - peak).square() - highlights * peak.square())
                      + 0.35 * midtone * (2 * peak - 1))
    vivid = 0.5 * color * vibrance * (1 - gap.amax(dim=1, keepdim=True))
    local = 0.4 * contrast
    if field is not None:
        exposure_map, contrast_map, saturation_map, noise_map = field.split(1, dim=1)
        light = light + 0.30 * nebula * exposure_map
        local = local + 0.3 * contrast_map
        vivid = vivid + 0.35 * color * saturation_map
    result = toned * (1 + light * (1 - peak)) * (1 - vivid * gap) - rgb

    # Only source-supported detail. A negative noise setting can return a
    # little texture in coherent regions but cannot amplify low-SNR grain.
    def smoothing(amount):
        return denoise * amount * torch.where(amount >= 0, 0.45 * noise, 0.1 * signal)

    luminance = _luma(fine)
    result = result + detail * local * signal * luminance - smoothing(chroma) * (fine - luminance)
    if field is not None:
        result = result - smoothing(noise_map) * fine
    return result


def global_tone(rgb, controls, strengths):
    """Apply the twelve shared controls to the full-frame RGB thumbnail."""
    change = _tone_delta(rgb, rgb - _mean(rgb, 2), controls, strengths)
    return torch.lerp(rgb, bounded_residual(rgb, change * strengths[:, :1] / 0.9), 0.9)


def _star_guard(x, change):
    # Spread uncertainty from the core itself, not from the confidence at an
    # adjacent sky pixel. A broader measured PSF needs a stronger wing guard.
    stars = _stars(x)
    masks = torch.cat((stars, stars * (1 - x[:, 19:20])), dim=1)
    wings = F.max_pool2d(masks * (0.65 + 0.35 * x[:, 18:19]), 7, 1, 3)
    cores = F.max_pool2d(masks, 3, 1, 1)
    footprint, uncertain = torch.maximum(cores, _mean(wings, 3)).split(1, dim=1)
    # Smooth the correction, never the PSF. Reliable separation still permits
    # a constant background shift; dubious cores retain the original pixel.
    smooth = torch.lerp(change, _mean(change, 3), footprint)
    return smooth * (1 - uncertain), footprint


def render(x, delta, controls, field, strengths):
    """Return protected RGB and the pre-shoulder proposal for the range loss.

    The spatial filters here have combined radius <= 7. The wavelet head
    supplies the signed luminance correction in delta[:, 3:4].
    """
    rgb, base = x[:, :3].float(), x[:, 15:18].float()
    fine = base - _mean(base, 2)
    signal = x[:, 20:21] * torch.maximum(x[:, 21:22], x[:, 23:24])
    tone = _tone_delta(base, fine, controls, strengths, field=field,
                       signal=signal, noise=1 - 0.8 * signal)

    # Permit smooth expert corrections anywhere. High frequencies must exist
    # in the plate: removal of noise is allowed even without coherent signal.
    low = _mean(_mean(delta[:, :3], 2), 2)
    high = delta[:, :3] - low
    limit = fine.abs() * torch.where(high * fine > 0, 0.65 * signal, 0.8)
    expert = low + limit * torch.tanh(high / limit.clamp_min(1e-6))
    change = tone + expert + strengths[:, 3:4] * delta[:, 3:4]
    change, footprint = _star_guard(x, change)
    change = strengths[:, :1] * change

    # I + (B' - B) = B' + S without ever subtracting and adding S back.
    # Downward room is B, not I; upward room near stars is shared across RGB
    # so a near-clipped red core cannot acquire a bright cyan center.
    peak = 1 - x[:, 22:23]
    ceiling = torch.lerp(rgb, torch.maximum(peak, rgb), footprint)
    origin = torch.where(change >= 0, ceiling, base)
    bounded = bounded_residual(origin, change / 0.9) - origin
    prediction = (rgb + 0.9 * bounded).clamp(0, 1)
    return prediction, rgb + change
