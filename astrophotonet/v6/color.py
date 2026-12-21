"""Frame-global grading of display sRGB, applied after the original Asinh tone."""
import math

import torch
from torch.nn import functional as F


_INTERVALS = 15  # 16 lightness knots, with fixed black and white.
_SECTORS = 6     # Red, yellow, green, cyan, blue, magenta in OKLab.
GRADE_SIZE = _INTERVALS + 2 * _SECTORS


def _linear(rgb):
    return torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4))


def _srgb(linear):
    # Both torch.where branches participate in backward, including at zero.
    power = 1.055 * linear.clamp_min(0.0031308).pow(1 / 2.4) - 0.055
    return torch.where(linear <= 0.0031308, 12.92 * linear, power)


def _root(x):
    # Linear continuation to black below the precision of a 16-bit PNG.
    return torch.where(x < 1e-9, 1e6 * x, x.clamp_min(1e-9).pow(1 / 3))


def _lms_roots(linear):
    # Write the matrices in differences to keep neutral channels exactly equal.
    r, g, b = linear.chunk(3, 1)
    rg, bg = r - g, b - g
    return (_root(g + 0.4122214708 * rg + 0.0514459929 * bg),
            _root(g + 0.2119034982 * rg + 0.1073969566 * bg),
            _root(g + 0.0883024619 * rg + 0.6299787005 * bg))


def _oklab(l, m, s):
    lm, sm = l - m, s - m
    return (m + 0.2104542553 * lm - 0.0040720468 * sm,
            1.9779984951 * lm + 0.4505937099 * sm,
            0.0259040371 * lm - 0.8086757660 * sm)


def rgb_to_oklab(rgb):
    """Convert unit sRGB to L, a, b in NCHW format."""
    return torch.cat(_oklab(*_lms_roots(_linear(rgb))), 1)


def _interpolate(table, position):
    # Gather just two coefficients per pixel, not a bank of full-size masks.
    p = position.flatten(1)
    left = p.long().clamp_max(table.size(1) - 2)
    value = torch.lerp(table.gather(1, left), table.gather(1, left + 1), p - left)
    return value.view_as(position)


def _lightness_delta(lightness, steps):
    # Positive interval lengths 1 + d, normalized to sum to one. Accumulate
    # only their deviation from the identity, so zero steps give exact zeros.
    d = 0.75 * steps
    total = d.sum(1, keepdim=True)
    offsets = (d - total / _INTERVALS).cumsum(1)[:, :-1] / (_INTERVALS + total)
    return _interpolate(F.pad(offsets, (1, 1)), lightness * _INTERVALS)


def _chroma_delta(a, b, chroma, hue):
    # The hue at a neutral pixel is immaterial, but atan2(0, 0) has no gradient.
    angle = torch.atan2(b, torch.where((a == 0) & (b == 0), 1., a))
    sector = (angle * (3 / math.pi) - 0.5).remainder(_SECTORS)
    gain = 1 + 0.5 * _interpolate(torch.cat((chroma, chroma[:, :1]), 1), sector)
    turn = (math.pi / 12) * _interpolate(torch.cat((hue, hue[:, :1]), 1), sector)
    x, y = gain * turn.cos() - 1, gain * turn.sin()
    return a * x - b * y, a * y + b * x


def _cube_delta(x, delta):
    return delta * (3 * x * (x + delta) + delta.square())


def _linear_delta(roots, dl, da, db):
    # Apply the inverse OKLab transform to the change, avoiding a lossy
    # round trip and a second inverse transform of the unmodified plate.
    l, m, s = roots
    red = _cube_delta(l, dl + 0.3963377774 * da + 0.2158037573 * db)
    mid = _cube_delta(m, dl - 0.1055613458 * da - 0.0638541728 * db)
    blue = _cube_delta(s, dl - 0.0894841775 * da - 1.2914855480 * db)
    lm, sm = red - mid, blue - mid
    return torch.cat((mid + 4.0767416621 * lm + 0.2309699292 * sm,
                      mid - 1.2684380046 * lm - 0.3413193965 * sm,
                      mid - 0.0041960863 * lm + 1.7076147010 * sm), 1)


def _compress(linear, neutral):
    # Move all channels toward the same-lightness gray just far enough to
    # enter the RGB cube; independent clipping would skew the color.
    low = (-linear.amin(1, keepdim=True)).relu()
    high = (linear.amax(1, keepdim=True) - 1).relu()
    amount = torch.maximum(low / (low + neutral).clamp_min(1e-9),
                           high / (high + 1 - neutral).clamp_min(1e-9))
    return torch.lerp(linear, neutral, amount)


def grade_rgb(rgb, grade):
    """Apply per-frame interval, chroma and hue logits to an RGB crop or stripe."""
    steps, chroma, hue = grade.tanh().split((_INTERVALS, _SECTORS, _SECTORS), 1)
    linear = _linear(rgb)
    roots = _lms_roots(linear)
    lightness, a, b = _oklab(*roots)
    dl = _lightness_delta(lightness, steps)
    da, db = _chroma_delta(a, b, chroma, hue)
    changed = linear + _linear_delta(roots, dl, da, db)
    mapped = _compress(changed, (lightness + dl).pow(3))
    return (rgb + (_srgb(mapped) - _srgb(linear))).clamp(0, 1)
