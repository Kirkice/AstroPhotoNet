"""Reference style supervises broad changes only. Stellar geometry always comes from light."""
import torch
from torch.nn import functional as F

from ..images import LUMA
from ..psf import psf_loss
from ..wavelet import band_errors
from .isp import global_tone

_DIMS = (1, 2, 3)


def strengths_for(x, seed):
    if seed is None:
        return x.new_ones(len(x), 6, 1, 1)
    # Index by epoch and step rather than consuming the optimizer's RNG on resume.
    gen = torch.Generator().manual_seed(seed)
    values = torch.rand((len(x), 6, 1, 1), generator=gen)
    values[torch.rand(len(x), generator=gen) < 0.5] = 1
    return values.to(x.device)


def _luma(rgb):
    return sum(w * rgb[:, i:i+1] for i, w in enumerate(LUMA))


def _target(light, target, knobs, sky):
    overall, noise, gas, detail, color, background = knobs.split(1, 1)
    diff = target - light
    broad = F.avg_pool2d(diff, 9, 1, 4, count_include_pad=False)
    gain = gas + sky * (background - gas)
    y = _luma(broad)
    fine = diff - broad
    return light + overall * (gain * (y + color * (broad - y)) + (detail + noise) * 0.5 * fine)


def objective(source, target, prediction, proposal, auxiliary, scene, knobs, args, style_only):
    from ..denoise import _joint_stars, _low_frequency, _transition_error

    thumb, reference, _, style = auxiliary
    _, controls, field = scene
    light = source[:, :3]
    style = style.reshape(-1)
    # Pool before applying spatial strengths: pseudo-label texture cannot teach a new PSF.
    coarse = F.avg_pool2d(prediction, 16) - _target(
        F.avg_pool2d(light, 16), F.avg_pool2d(target, 16), knobs, F.avg_pool2d(source[:, 3:4], 16))
    coarse_y = _luma(coarse)
    luma = coarse_y.abs().mean(_DIMS)
    chroma = (coarse - coarse_y).abs().mean(_DIMS)
    low = coarse.abs().mean(_DIMS)
    if style_only:
        transition = texture = wavelet = torch.zeros_like(luma)
    else:
        actual = _target(light, target, knobs, source[:, 3:4])
        diff = prediction - actual
        y = _luma(diff)
        luma = torch.where(style, luma, y.abs().mean(_DIMS))
        chroma = torch.where(style, chroma, (diff - y).abs().mean(_DIMS))
        wavelet = sum(band_errors(y)).masked_fill(style, 0)
        transition = _transition_error(diff, actual).masked_fill(style, 0)
        low = torch.where(style, low, _low_frequency(diff))
        texture = sum(F.avg_pool2d(y, k).diff(dim=d).abs().mean(_DIMS)
                      for k in (1, 4) for d in (2, 3)) / 4
        texture = texture.masked_fill(style, 0)
    change = _luma(prediction - light)
    shape, aperture = _joint_stars(change, light, source[:, 5:6])
    psf = psf_loss(prediction, light, source[:, 14:15])
    star = psf + shape + 0.5 * aperture
    high = change - F.avg_pool2d(change, 5, 1, 2, count_include_pad=False)
    unsupported = (high.abs() * (1 - source[:, 23:24]) * (1 - source[:, 20:21])).mean(_DIMS)
    smooth = sum(field.diff(dim=d).abs().mean(_DIMS) for d in (2, 3))
    clip = ((-proposal).relu() + (proposal - 1).relu()).mean(_DIMS)
    # Full-strength auxiliary supervision is independent of the randomized crop controls.
    toned = global_tone(thumb, controls, torch.ones_like(knobs))
    tone = F.avg_pool2d(toned - reference, 16).abs().mean(_DIMS)
    loss = (luma + args.chroma_weight * chroma + args.star_weight * star
            + args.low_freq_weight * (low + transition) + args.wavelet_weight * wavelet
            + args.tone_weight * tone + 0.3 * (texture + unsupported) + 0.05 * smooth + 0.2 * clip)
    return dict(loss=loss, luma=luma, chroma=chroma, star=star, star_shape=shape,
                star_aperture=aperture, psf=psf, wavelet=wavelet, tone=tone, low_freq=low,
                transition=transition, clipping=clip, structure=texture, unsupported=unsupported, smooth=smooth)
