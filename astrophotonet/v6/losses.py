"""Per-pair aesthetic supervision. Only pooled RGB and scene tone reach tier C."""
from functools import lru_cache
from math import hypot

import torch
from torch.nn import functional as F

from ..images import LUMA
from ..joint import proposal_penalty
from ..psf import aperture_signals, psf_geometry
from ..v5.isp import _mean, _stars
from ..wavelet import decompose
from .color import rgb_to_oklab
from .detail import _faint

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


def loss_weights(args):
    """Multipliers shared by the optimized objective and gradient attribution."""
    return dict(charbonnier=1., ms_ssim=0.5, chroma=args.chroma_weight, tone=args.tone_weight,
                low_freq=args.low_freq_weight, wavelet=args.wavelet_weight, contrast=0.3,
                sky_gradient=0.4, chroma_noise=0.25, star=args.star_weight,
                psf=getattr(args, 'psf_weight', 0.05), faint=getattr(args, 'faint_weight', 0.1),
                sky_bias=getattr(args, 'sky_bias_weight', 0.), ring=getattr(args, 'ring_weight', 0.),
                nebula=getattr(args, 'nebula_weight', 0.),
                continuity=getattr(args, 'continuity_weight', 0.), clipping=getattr(args, 'clipping_weight', 0.))


def _nebula_structure(source, error, target, confidence):
    # Match the signed 5–17 px band measured by Diagnostics. Use the same
    # trusted pixels for each local mean, including at the edge of a B mask.
    planes = torch.cat((error, target * confidence, confidence), 1)

    def band_mean(radius):
        residual, guide, mass = _mean(planes, radius).split(1, dim=1)
        denom = mass.clamp_min(1e-8)
        return residual / denom, guide / denom

    fine, local = band_mean(2)
    broad, surround = band_mean(8)
    amplitude = (local - surround).abs()
    clear = F.max_pool2d(_stars(source), 17, 1, 8) < .1
    weak = clear & (source[:, 4:5] >= .3) & (amplitude >= .001) & (amplitude < .05)
    return _region((fine - broad).abs(), confidence * weak)


def _continuity(delta, target, trust, max_scale):
    # Match signed RGB slopes, not their magnitude: a plateau and a reversed
    # gradient must both cost more than a faithful ramp. Never mask by prediction.
    loss = delta.new_zeros(delta.size(0))
    scales = 0
    for size in ((2, 4, 8, 16, 32, 64, 128) if max_scale else (2, 8)):
        if (max_scale and size > max_scale) or min(delta.shape[-2:]) < 2 * size:
            break
        scales += 1
        if scales == 1:
            residual, reference = delta * trust, target * trust
            mass = trust
            previous = 1
        stride = size // previous
        previous = size
        mass = F.avg_pool2d(mass, stride)
        residual = F.avg_pool2d(residual, stride)
        reference = F.avg_pool2d(reference, stride)
        denom = mass.clamp_min(1e-8)
        slopes, guide = residual / denom, reference / denom
        for axis in (2, 3):
            shared = mass.unfold(axis, 2, 1).amin(-1)
            contrast = guide.diff(dim=axis).abs().amax(1, keepdim=True)
            # Fade out real boundaries over a 2% change in any reference channel.
            weight = shared * (1 - contrast / .02).relu()
            loss = loss + _region(slopes.diff(dim=axis).abs(), weight)
    return loss / max(1, 2 * scales)


def _sky_bias(delta, sky):
    # Pool signed RGB errors before taking absolute values. Weight by sky
    # coverage, so neither a sparse edge nor an empty block dominates the crop.
    size = min(64, *delta.shape[-2:])
    error = F.avg_pool2d(delta * sky, size, ceil_mode=True, divisor_override=1)
    return error.abs().mean(1).sum((1, 2)) / sky.sum(_DIMS).clamp_min(1)


@lru_cache(maxsize=16)
def _ring_offsets(width, device):
    rings = [[y * width + x for y in range(-9, 10) for x in range(-9, 10)
              if round(hypot(y, x)) == r] for r in (3, 4, 5, 6, 7, 9)]
    return torch.tensor(sum(rings, []), device=device), tuple(map(len, rings))


def _dark_rings(light, baseline, centers, confidence):
    """Penalize new negative stellar wings, not intentional positive halo reduction."""
    width = light.size(-1)
    if min(light.shape[-2:]) < 19:
        return light.new_zeros(light.size(0))
    trust, pos = F.max_pool2d((centers * confidence)[..., 9:-9, 9:-9], 9,
                              ceil_mode=True, return_indices=True)
    pos = pos.flatten(1)
    offsets, lengths = _ring_offsets(width, light.device)
    indices = (pos + 18 * (pos // (width - 18)) + 9 * (width + 1))[..., None] + offsets

    def gather(plane):
        return plane.flatten(1).gather(1, indices.flatten(1)).view_as(indices)

    weights = gather(confidence)
    mass = torch.stack([r.sum(-1) for r in weights.split(lengths, -1)], -1)

    def deficits(plane):
        rings = (gather(plane) * weights).split(lengths, -1)
        levels = torch.stack([r.sum(-1) for r in rings], -1) / mass.clamp_min(1e-6)
        return (levels[..., -1:] - levels[..., :-1]).relu()

    excess = (deficits(light) - deficits(baseline) - 0.001).relu()
    valid = (mass[..., :-1] > 0) & (mass[..., -1:] > 0)
    score = (excess * valid).amax(-1)
    trust = trust.flatten(1) * valid.any(-1)
    return (score * trust).sum(1) / trust.sum(1).clamp_min(1)


def _stellar(light, baseline, centers, confidence, agreement, weights, floor):
    # No incomplete sky rings. Tier C and locally untrusted centers carry no weight.
    if min(light.shape[-2:]) < 7 or not (weights['psf'] or (weights['faint'] and floor)):
        zero = torch.zeros_like(agreement)
        return zero, zero
    trust, signal, ref = aperture_signals(light, _luma(baseline.detach().float()), centers * confidence)
    flux, original = signal.mean(-1), ref.mean(-1)
    dim = _faint(ref.amax(-1))
    if weights['psf']:
        # Preserve the geometry of measurable stars. Only bright anchors have
        # a symmetric flux cost; faint stars may be brightened or gently shrunk.
        error = psf_geometry(signal, ref) + (1 - dim) * (flux - original).abs()
        psf = (trust * error).sum(1) / trust.sum(1).clamp_min(1) * agreement
    else:
        psf = torch.zeros_like(agreement)
    if weights['faint'] and floor:
        trust = trust * dim * (original > 0)
        shortfall = (floor * original - flux).relu()
        faint = (trust * shortfall).sum(1) / trust.sum(1).clamp_min(1) * agreement
    else:
        faint = torch.zeros_like(agreement)
    return psf, faint


def objective(source, target, prediction, confidence, mapped, reference, args, *, baseline=None, proposal=None):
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
    # The reference guides color, not the shape or brightness of a source star.
    clipping = (prediction - 0.98).relu().mean(1, keepdim=True)
    surround = F.avg_pool2d(y * confidence, 9, 1, 4) / F.avg_pool2d(confidence, 9, 1, 4).clamp_min(1e-8)
    star = _region(color_error + clipping + (surround - y).relu(), stars * confidence) * agreement
    weights = loss_weights(args)
    # Compare in the same tone and grade as the rendered crop, before residuals.
    base = source[:, :3] if baseline is None else baseline
    psf, faint = _stellar(y, base, source[:, 14:15], confidence, agreement, weights,
                          getattr(args, 'faint_floor', 0.75))
    sky_bias = ring = continuity = clipping = structure = torch.zeros_like(agreement)
    if weights['nebula']:
        structure = _nebula_structure(source, error, ref_y, confidence) * agreement
    if weights['clipping']:
        if proposal is None:
            raise ValueError('clipping_weight requires a pre-limit RGB proposal')
        clipping = (proposal_penalty(proposal.float(), target) * confidence).mean(_DIMS)
    if weights['continuity']:
        nebula = torch.maximum(source[:, 4:5], torch.maximum(source[:, 16:17], source[:, 18:19]))
        trust = nebula * (1 - stars) * confidence
        continuity = _continuity(delta, target, trust, getattr(args, 'continuity_max_scale', 0)) * agreement
    if weights['sky_bias']:
        sky_bias = _sky_bias(delta, sky * confidence) * agreement
    if weights['ring']:
        ring = _dark_rings(y, _luma(base.detach().float()), source[:, 14:15], confidence) * agreement
    terms = dict(charbonnier=charbonnier, ms_ssim=ms_ssim, chroma=chroma, tone=tone,
                 low_freq=low_freq, wavelet=wavelet, contrast=contrast, sky_gradient=sky_gradient,
                 chroma_noise=chroma_noise, star=star, psf=psf, faint=faint, sky_bias=sky_bias, ring=ring,
                 nebula=structure, continuity=continuity, clipping=clipping)
    terms['loss'] = sum(weight * terms[name] for name, weight in weights.items() if weight)
    return terms
