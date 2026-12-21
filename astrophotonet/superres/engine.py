"""Bound GPU working memory to one overlapping window; keep output in 16-bit BGR."""

from pathlib import Path

import cv2
import numpy as np
import torch

from ..images import LUMA, write_cv
from ..tile_progress import tile_callback
from . import ITERATIONS, SCALES
from .analyzer import analyze
from .directional import interpolate
from .solver import refine


def _window(rgb, y, maps, region, scale, iterations, device):
    confidence = maps.confidence[region]
    initial, chroma, cubic, low, high = interpolate(
        rgb[region], scale, confidence, maps.stars[region], maps.cos2[region], maps.sin2[region])
    if iterations:
        args = (torch.from_numpy(a).to(device) for a in (initial, y[region], maps.sigma[region], confidence))
        initial = refine(*args, iterations).cpu().numpy()
    chroma += initial[..., None]
    # The PSF of a finished image is only approximate. Anchor the reconstruction
    # to cubic RGB to limit overcorrection and preserve fine colour transitions.
    np.clip(chroma, low, high, out=chroma)
    # No dark undershoot. Permit a small cubic peak inside a bright structure,
    # but never a new maximum in a flat cell or a value outside display gamut.
    high += 0.1 * (high - low)
    np.minimum(high, 1, out=high)
    np.clip(cubic, low, high, out=cubic)
    if maps.detail is None:
        return cv2.addWeighted(cubic, 0.6, chroma, 0.4, 0, dst=chroma)

    # Use more of the deconvolved signal only on supported, nonstellar edges.
    size = (initial.shape[1], initial.shape[0])
    trust = confidence * (1 - maps.stars[region])
    weight = cv2.resize(trust, size) * 0.32 + 0.4
    chroma -= cubic
    chroma *= weight[..., None]
    chroma += cubic
    # The low-frequency contrast adjustment belongs outside the four-sample
    # interpolation clamp. Use one common offset to preserve channel differences.
    correction = cv2.resize(maps.detail[region], size)
    np.clip(correction, -chroma.min(axis=2), 1 - chroma.max(axis=2), out=correction)
    chroma += correction[..., None]
    return chroma


def _spans(length, step, overlap, halo, scale):
    # All LR starts/ends are even at 1.5x. Crop the solver's outer halo, then
    # feather the remaining shared strip with the previous window.
    for start in range(0, length, step):
        stop = min(length, start + step + overlap)
        a, b = max(0, start - halo), min(length, stop + halo)
        region = slice(a, b)
        crop = slice(int((start - a) * scale), int((stop - a) * scale))
        dest = slice(int(start * scale), int(stop * scale))
        yield region, crop, dest
        if stop == length:
            break


def _join(dst, src, weights):
    if weights is not None:
        n = len(weights)
        dst[:n] += (src[:n] - dst[:n]) * weights
        dst[n:] = src[n:]
    else:
        dst[:] = src


@torch.inference_mode()
def upscale_bgr16(rgb, scale, quality, device, *, tile=1024):
    """Reconstruct normalized float32 RGB; tile is a target output edge in pixels."""
    if scale not in SCALES or quality not in ITERATIONS:
        raise ValueError("unsupported AstroSR scale or quality")
    if scale == 1:
        return np.rint(rgb[..., ::-1] * 65535).astype(np.uint16)
    iterations = ITERATIONS[quality]
    h, w = rgb.shape[:2]
    height, width = int(h * scale + 0.5), int(w * scale + 0.5)
    # Replicate the last half cell instead of changing the global sampling phase.
    if scale == 1.5 and (h % 2 or w % 2):
        rgb = cv2.copyMakeBorder(rgb, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
    y = cv2.transform(rgb, np.array([LUMA], np.float32))
    maps = analyze(y, quality)
    step = max(16, int(tile / scale) // 2 * 2)
    overlap = 8
    halo = 4 if not iterations else (16 if iterations <= 25 else 32)
    blend = int(overlap * scale)
    ramp = (np.arange(1, blend + 1, dtype=np.float32) / (blend + 1))[:, None, None]
    result = np.empty((height, width, 3), np.uint16)
    previous = None
    columns = list(_spans(y.shape[1], step, overlap, halo, scale))
    rows = _spans(y.shape[0], step, overlap, halo, scale)
    progress = tile_callback.get()
    if progress is not None:
        rows = list(rows)
        total = len(rows) * len(columns)
        done = 0
    for yr, yc, yd in rows:
        stripe = np.empty((yd.stop - yd.start, int(y.shape[1] * scale), 3), np.float32)
        for xr, xc, xd in columns:
            patch = _window(rgb, y, maps, (yr, xr), scale, iterations, device)
            _join(stripe[:, xd].swapaxes(0, 1), patch[yc, xc].swapaxes(0, 1), ramp if xd.start else None)
            del patch
            if progress is not None:
                done += 1
                progress(done, total)
        if previous is not None:
            stripe[:blend] += (previous - stripe[:blend]) * (1 - ramp)
        last = yd.stop >= height
        previous = None if last else stripe[-blend:].copy()
        stop = height if last else yd.stop - blend
        pixels = stripe[:stop - yd.start, :width]
        pixels *= 65535
        np.rint(pixels, out=pixels)
        result[yd.start:stop] = pixels[..., ::-1]
    return result


def write_upscaled(path: Path, rgb, scale, quality, device):
    if path.suffix.lower() != '.png':
        raise ValueError('AstroSR output must be a PNG')
    image = upscale_bgr16(rgb, scale, quality, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_cv(path, image)
