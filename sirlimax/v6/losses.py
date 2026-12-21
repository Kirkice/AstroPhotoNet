"""Per-pair aesthetic supervision. Only pooled RGB and scene tone reach tier C."""
import torch
from torch.nn import functional as F

from ..images import LUMA
from ..wavelet import decompose
from .color import rgb_to_oklab

_DIMS = (1, 2, 3)
_MS_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _luma(rgb):
    return sum(w * rgb[:, i:i+1] for i, w in enumerate(LUMA))


def _region(error, weight):
    return (error.mean(1, keepdim=True) * weight).sum(_DIMS) / weight.sum(_DIMS).clamp_min(1)


def _ms_ssim(x, y, confidence):
    # Contrast-structure at every resolution, luminance at the coarsest.
    # Use normalized moments so untrusted neighbors cannot affect a trusted center.
    levels = min(len(_MS_WEIGHTS), min(x.shape[-2:]).bit_length())
    powers = _MS_WEIGHTS[:levels]
    score = 1
    for level, power in enumerate(powers):
        moments = torch.cat((confidence, confidence * x, confidence * y,
                             confidence * x.square(), confidence * y.square(), confidence * x * y), 1)
        mass, *sums = F.avg_pool2d(moments, 7, 1, 3, count_include_pad=False).chunk(6, 1)
        scale = mass.clamp_min(1e-8).reciprocal()
        mx, my, xx, yy, xy = (s * scale for s in sums)
        variance = (xx - mx.square()).clamp_min(0) + (yy - my.square()).clamp_min(0)
        residual = (xx + yy - 2 * xy - (mx - my).square()).clamp_min(0)
        similarity = 1 - residual / (variance + 0.03 ** 2)
        if level == levels - 1:
            similarity = similarity * (2 * mx * my + 0.01 ** 2) / (mx.square() + my.square() + 0.01 ** 2)
        mean = _region(similarity, confidence)
        score = score * mean.clamp(1e-6, 1).pow(power / sum(powers))
        if level + 1 < levels:
            confidence, sx, sy = F.avg_pool2d(moments[:, :3], 2).chunk(3, 1)
            denom = confidence.clamp_min(1e-8)
            x, y = sx / denom, sy / denom
    return 1 - score


def _background(lab, delta, sky):
    # Compare slopes of sky-only block averages, not raw pixel gradients.
    size = max(1, min(16, min(sky.shape[-2:]) // 2))
    weight = F.avg_pool2d(sky, size)
    coarse = F.avg_pool2d(delta * sky, size) / weight.clamp_min(1e-8)
    gradient = 0
    for axis in (2, 3):
        left, right = weight.narrow(axis, 0, weight.size(axis)-1), weight.narrow(axis, 1, weight.size(axis)-1)
        gradient = gradient + _region(coarse.diff(dim=axis).abs(), torch.minimum(left, right))
    chroma = lab[:, 1:]
    local = F.avg_pool2d(chroma * sky, 5, 1, 2) / F.avg_pool2d(sky, 5, 1, 2).clamp_min(1e-8)
    return gradient * 0.5, _region((chroma - local).abs(), sky)


def objective(source, target, prediction, confidence, mapped, reference, args):
    """Return unreduced sample vectors, retaining absolute regional agreement."""
    prediction = prediction.float()
    delta = prediction - target
    size = min(16, *delta.shape[-2:])
    # Tier B retains its spatial mask even on the coarse grid. All-zero
    # confidence denotes tier C, where only block averages are comparable.
    coarse_weight = torch.where(confidence.amax(_DIMS, keepdim=True) > 0, confidence, 1.0)
    low_freq = F.avg_pool2d(delta * coarse_weight, size, ceil_mode=True).abs().mean(_DIMS)
    tone = (mapped.float() - reference).abs().mean(_DIMS)
    charbonnier = (((delta.square() + 1e-6).sqrt() - 1e-3) * confidence).mean(_DIMS)
    lab = rgb_to_oklab(prediction)
    color_error = (lab[:, 1:] - rgb_to_oklab(target)[:, 1:]).abs()
    chroma = (color_error * confidence).mean(_DIMS)
    y, ref_y = _luma(prediction), _luma(target)
    agreement = confidence.mean(_DIMS)
    ms_ssim = _ms_ssim(y, ref_y, confidence) * agreement
    error = (y - ref_y) * confidence
    wavelet = sum((band.abs() * confidence).mean(_DIMS)
                  for i, band in enumerate(decompose(error)) if i < 5)
    # Signed center-surround differences preserve the direction of local contrast.
    contrast = 0
    for k in (5, 15):
        local = F.avg_pool2d(error, k, 1, k//2) / F.avg_pool2d(confidence, k, 1, k//2).clamp_min(1e-8)
        contrast = contrast + (error - local * confidence).abs().mean(_DIMS) * 0.5

    stars = source[:, 5:6]
    sky = source[:, 3:4] * (1 - stars) * (1 - source[:, 16:17]) * (1 - source[:, 18:19])
    sky_gradient, chroma_noise = _background(lab, delta, sky * confidence)
    sky_gradient = sky_gradient * agreement
    chroma_noise = chroma_noise * agreement
    # Favor reference star colors and avoid burnt cores and dark ringing. No
    # comparison to the input aperture, radius or point spread function.
    clipping = (prediction - 0.98).relu().mean(1, keepdim=True)
    surround = F.avg_pool2d(y * confidence, 9, 1, 4) / F.avg_pool2d(confidence, 9, 1, 4).clamp_min(1e-8)
    star = _region(color_error + clipping + (surround - y).relu(), stars * confidence) * agreement
    loss = (charbonnier + 0.5 * ms_ssim + args.chroma_weight * chroma + args.tone_weight * tone
            + args.low_freq_weight * low_freq + args.wavelet_weight * wavelet + 0.3 * contrast
            + 0.4 * sky_gradient + 0.25 * chroma_noise + args.star_weight * star)
    return dict(loss=loss, charbonnier=charbonnier, ms_ssim=ms_ssim, chroma=chroma, tone=tone,
                low_freq=low_freq, wavelet=wavelet, contrast=contrast, sky_gradient=sky_gradient,
                chroma_noise=chroma_noise, star=star)
