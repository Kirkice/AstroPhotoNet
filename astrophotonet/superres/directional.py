"""Pixel-centred, edge-directed sampling on a local RGB window."""

import cv2
import numpy as np

from ..images import LUMA


def _axis(n, scale):
    pos = (np.arange(int(n * scale), dtype=np.float32) + 0.5) / scale - 0.5
    base = np.floor(pos).astype(np.int32)
    return base.clip(0, n - 1), (base + 1).clip(0, n - 1), pos - base.astype(np.float32)


def interpolate(rgb, scale, confidence, stars, cos2, sin2):
    """Return initial luma, guided chroma, cubic reference and anti-ringing bounds."""
    h, w = rgb.shape[:2]
    size = (int(w * scale), int(h * scale))
    x0, x1, fx = _axis(w, scale)
    y0, y1, fy = (a[:, None] for a in _axis(h, scale))
    trust = cv2.resize(confidence, size)
    star = cv2.resize(stars, size)
    directional = trust * (1 - star)
    c = cv2.resize(cos2, size) * directional
    s = cv2.resize(sin2, size) * directional
    total = np.zeros(size[::-1], np.float32)
    guided = np.zeros((*total.shape, 3), np.float32)
    low = np.full_like(guided, 1)
    high = np.zeros_like(guided)
    # The double-angle tensor gives squared tangent minus normal distance.
    # All channels share the same positive weights; point sources stay isotropic.
    for rows, dy, wy in ((y0, fy, 1 - fy), (y1, fy - 1, fy)):
        for cols, dx, wx in ((x0, fx, 1 - fx), (x1, fx - 1, fx)):
            pixel = rgb[rows, cols]
            np.minimum(low, pixel, out=low)
            np.maximum(high, pixel, out=high)
            weight = (dx * dx - dy * dy) * c + (2 * dy * dx) * s
            np.exp(weight * 0.9, out=weight)
            weight *= wx * wy
            total += weight
            guided += pixel * weight[..., None]
    guided /= total[..., None]
    luma = cv2.transform(guided, np.array([LUMA], np.float32))
    guided -= luma[..., None]
    cubic = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC)
    reference = cv2.transform(cubic, np.array([LUMA], np.float32))
    luma += (reference - luma) * (0.45 + 0.45 * star + 0.15 * directional)
    return luma, guided, cubic, low, high
