"""Source-only V5 priors; keep the dense analysis at quarter resolution."""
import cv2
import numpy as np

from ..decomposition import _surround
from ..images import LUMA


_LUMA = np.asarray(LUMA, np.float32)


def _background(rgb, stars, fields):
    # Same normalized convolution as decomposition._compact_excess, but defer
    # upsampling and subtraction to crop time. No full-frame float RGB layers.
    weight = np.divide(stars, 65535, dtype=np.float32)
    np.subtract(1, weight, out=weight)
    weight **= 4
    weight += 1e-10
    support = _surround(weight)
    scratch = np.empty_like(weight)
    white = np.iinfo(rgb.dtype).max
    for channel in range(3):
        np.multiply(rgb[..., channel], weight, out=scratch)
        plane = _surround(scratch)
        plane /= support
        np.divide(plane, white, out=fields[..., channel])
    return support


def _profiles(rgb, centers, support, fields):
    """Local FWHM in units of eight pixels, and trust in the stellar split."""
    y, x = np.nonzero(centers)
    if not len(y):
        fields[..., 3:5] = 0
        return
    h, w = support.shape
    iy, ix = y * h // rgb.shape[0], x * w // rgb.shape[1]
    # psf_centers has already rejected clipped, elongated and unsupported
    # peaks and left a three-pixel margin. Fit a Gaussian at radius two,
    # averaging opposing samples to cancel a local brightness slope.
    peak = rgb[y, x] @ _LUMA
    ring = sum(rgb[y + dy, x + dx] @ _LUMA for dy, dx in ((0, 2), (0, -2), (2, 0), (-2, 0))) / 4
    base = (fields[iy, ix, :3] @ _LUMA) * np.iinfo(rgb.dtype).max
    amplitude = np.maximum(peak - base, 0.5)
    ratio = np.clip((ring - base) / amplitude, 0.001, 0.99)
    width = np.minimum((2.355 * 2 / 8) / np.sqrt(-2 * np.log(ratio)), 1)

    # Average nearby measurements, reverting to the frame median in gaps.
    weights = np.zeros_like(support)
    weights[iy, ix] = centers[y, x] / np.float32(255)
    widths = np.zeros_like(support)
    widths[iy, ix] = weights[iy, ix] * width
    blurred = cv2.GaussianBlur(weights, (0, 0), 3)
    fields[..., 3] = (cv2.GaussianBlur(widths, (0, 0), 3) + 0.001 * np.median(width)) / (blurred + 0.001)
    # A nearby round source is not enough if overlapping masks have left
    # little unoccluded sky to interpolate through its core.
    fields[..., 4] = cv2.dilate(weights, np.ones((3, 3), np.uint8)) * np.minimum(2 * support, 1)


def analyze(rgb, stars, centers, sky):
    """Store only eight float32 values per 4x4 block (two bytes per pixel)."""
    h, w = rgb.shape[:2]
    fields = np.empty((max(1, h // 4), max(1, w // 4), 8), np.float32)
    support = _background(rgb, stars, fields)
    _profiles(rgb, centers, support, fields)
    del support

    # Compare star-excluded light with both a local surround and the fitted
    # sky. The latter is useful inside wide clouds but only where supported.
    light = fields[..., :3] @ _LUMA
    contrast = light - cv2.GaussianBlur(light, (0, 0), 6)
    size = light.shape[::-1]
    sky_delta = light - cv2.resize(sky[..., :3] @ _LUMA, size)
    sky_delta *= cv2.resize(sky[..., 3], size)
    noise = cv2.resize(sky[..., 4], size)
    np.maximum(noise, max(0.0005, 0.5 / np.iinfo(rgb.dtype).max), out=noise)
    signal = np.maximum(np.abs(contrast), np.abs(sky_delta))
    fields[..., 5] = signal / (signal + 2 * noise)
    # Absorption may sit on bright emission, not just below the sky level.
    deficit = np.maximum(-np.minimum(contrast, sky_delta), 0)
    fields[..., 6] = deficit / (deficit + 2 * noise)

    # Structure-tensor anisotropy distinguishes aligned gradients from
    # speckle. Binning and smoothing reduce the native noise in a gradient.
    dx = cv2.Sobel(light, cv2.CV_32F, 1, 0, scale=1 / 8)
    dy = cv2.Sobel(light, cv2.CV_32F, 0, 1, scale=1 / 8)
    xx, xy, yy = (cv2.GaussianBlur(product, (0, 0), 1.5) for product in (dx * dx, dx * dy, dy * dy))
    fields[..., 7] = np.hypot(xx - yy, 2 * xy) / (xx + yy + (0.2 * noise)**2)
    return np.clip(fields, 0, 1, out=fields)


def fill_channels(patch, fields):
    """Append starless RGB, scale, separation, SNR, dust, headroom, structure."""
    rgb, stars = patch[..., :3], patch[..., 5]
    base = patch[..., 15:18]
    np.subtract(rgb, fields[..., :3], out=base)
    np.maximum(base, 0, out=base)
    base *= stars[..., None]
    np.subtract(rgb, base, out=base)  # B <= I; the original star layer is I - B.
    patch[..., 18] = fields[..., 3]
    np.subtract(1, rgb.max(axis=2), out=patch[..., 22])
    # No separation is needed outside stellar masks. Clipped cores cannot
    # be measured even if another unsaturated star lies very close by.
    trust = fields[..., 4] * np.minimum(patch[..., 22] * 20, 1)
    patch[..., 19] = 1 - stars * (1 - trust)
    patch[..., 20:22] = fields[..., 5:7]
    patch[..., 23] = fields[..., 7]
