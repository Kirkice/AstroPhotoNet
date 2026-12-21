"""Source-only point-source selection and differentiable stellar photometry."""
from functools import lru_cache

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .images import LUMA


# A 5x5 aperture and a one-pixel background ring. The same raw moments
# describe source candidates and the profiles compared during training.
_Y, _X = np.mgrid[-3:4, -3:4]
_CORE = np.maximum(abs(_X), abs(_Y)) < 3
_x, _y = _X[_CORE], _Y[_CORE]
_BASIS = np.stack((np.ones_like(_x), _x, _y, _x**2, _y**2, _x * _y), axis=1).astype(np.float32)


def _confidence(patches, noise, prior):
    ring = patches[:, ~_CORE]
    excess = patches[:, _CORE] - ring.mean(1, keepdims=True)
    peak = excess.max(1)
    # Trim noise from the wings before estimating the covariance. A hot
    # pixel has no supporting flux; a ridge has a large eigenvalue split.
    flux, x, y, xx, yy, xy = (np.maximum(excess - noise[:, None], 0) @ _BASIS).T
    scale = np.maximum(flux, noise)
    x, y = x / scale, y / scale
    xx, yy, xy = xx / scale - x*x, yy / scale - y*y, xy / scale - x*y
    ellipticity = np.hypot(xx - yy, 2 * xy) / np.maximum(xx + yy, 0.01)
    snr = peak / np.maximum(noise, ring.std(1))
    good = ((snr > 6 - 2 * prior) & (flux > 1.7 * peak) & (x*x + y*y < 0.81)
            & (xx + yy > 0.45) & (ellipticity < 0.55))
    score = np.minimum(snr / 10, 1) * (0.6 + 0.4 * prior) * (1 - ellipticity)
    return np.rint(np.where(good, score * 255, 0)).astype(np.uint8)


def psf_centers(rgb: np.ndarray, priors: tuple, grid: np.ndarray) -> np.ndarray:
    """Return sparse uint8 confidence at isolated, unsaturated source peaks."""
    h, w = rgb.shape[:2]
    result = np.zeros((h, w), np.uint8)
    if min(h, w) < 7:
        return result
    white = np.iinfo(rgb.dtype).max
    luma = np.array([LUMA], np.float32)
    # Separate centers by at least seven pixels (non-overlapping apertures).
    # Strict comparison against earlier pixels breaks ties on quantized peaks.
    neighborhood = np.ones((13, 13), np.uint8)
    earlier = np.zeros_like(neighborhood)
    earlier.ravel()[:earlier.size // 2] = 1
    for start in range(3, h - 3, 256):
        stop = min(start + 256, h - 3)
        top = max(start - 7, 0)  # six pixels of suppression plus one of blur
        stripe = rgb[top:stop + 7]
        field = cv2.transform(stripe, luma).astype(np.float32)
        smooth = cv2.GaussianBlur(field, (3, 3), 0)
        peaks = (smooth == cv2.dilate(smooth, neighborhood)) & (smooth > cv2.dilate(smooth, earlier))
        rows = slice(start - top, stop - top)
        y, x = np.nonzero(peaks[rows, 3:-3])
        y += start - top
        x += 3
        prior = priors[2][top + y, x].astype(np.float32) / 65535
        noise = grid[(top + y) * grid.shape[0] // h, x * grid.shape[1] // w, 4] * white
        noise = np.maximum(noise, max(0.5, white * 0.0005))
        contrast = smooth[y, x] - cv2.blur(field, (7, 7))[y, x]
        keep = (contrast > (2.5 - prior) * noise) & (stripe[y, x].max(1) < white * 0.995)
        y, x = y[keep], x[keep]
        if len(y):
            patches = np.lib.stride_tricks.sliding_window_view(field, (7, 7))[y - 3, x - 3]
            result[top + y, x] = _confidence(patches, noise[keep], prior[keep])
    return result


@lru_cache
def _aperture(width, device):
    offsets = (_Y + 3) * width + (_X + 3)
    order = np.concatenate((offsets[_CORE], offsets[~_CORE]))
    return torch.as_tensor(order, device=device)


@lru_cache
def _basis(device):
    return torch.as_tensor(_BASIS, device=device)


def aperture_signals(light, reference, centers):
    """Sample signed 5×5 luminance above a local sky ring at source PSF centers."""
    width = light.shape[-1]
    # At most one center per 7x7 block, even after augmentation. Fixed slots
    # avoid a synchronizing nonzero() or extracting every overlapping patch.
    weights, pos = F.max_pool2d(centers[..., 3:-3, 3:-3], 7, ceil_mode=True, return_indices=True)
    pos = pos.flatten(1)
    # Convert the valid-center index to the aperture's top left in the full crop.
    indices = (pos + 6 * (pos // (width - 6))).unsqueeze(-1) + _aperture(width, light.device)

    def sample(y):
        patch = y.flatten(1).gather(1, indices.flatten(1)).view_as(indices)
        # Keep the sign for a recovery gradient even when the star has vanished.
        return patch[..., :25] - patch[..., 25:].mean(-1, keepdim=True)

    return weights.flatten(1), sample(light), sample(reference)


def _profile(signal, basis):
    # Only positive light can contribute to the centroid and shape.
    mass, x, y, xx, yy, xy = (signal.relu() @ basis).unbind(-1)
    scale = mass.clamp_min(0.05)
    x, y = x / scale, y / scale
    xx, yy, xy = xx / scale - x*x, yy / scale - y*y, xy / scale - x*y
    trace = (xx + yy).clamp_min(0.01)
    fwhm = 2.355 * (0.5 * trace).sqrt()
    # Two ellipticity components retain orientation, including diagonal trails.
    return mass, x, y, fwhm, (xx - yy) / trace, 2 * xy / trace


def psf_geometry(signal, reference):
    """Scaled per-aperture error in centroid, FWHM and both ellipticity axes."""
    basis = _basis(signal.device)
    mass, x, y, width_p, e1, e2 = _profile(signal, basis)
    light, cx, cy, width_t, r1, r2 = _profile(reference, basis)
    # Limit unstable shape gradients near zero flux without rewarding dimming.
    reliability = (torch.minimum(mass.detach(), light) / 0.25).clamp_max(1)
    geometry = (x - cx).abs() + (y - cy).abs() + (width_p - width_t).abs()
    geometry = geometry + (e1 - r1).abs() + (e2 - r2).abs()
    return 0.01 * reliability * geometry


def psf_loss(prediction: torch.Tensor, target: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Per-crop profile error at psf_centers locations with complete rings."""
    light, reference = (sum(weight * rgb[:, i] for i, weight in enumerate(LUMA))
                        for rgb in (prediction, target))
    weights, signal, ref = aperture_signals(light, reference, centers)
    error = (signal.mean(-1) - ref.mean(-1)).abs() + psf_geometry(signal, ref)
    return (weights * error).sum(1) / weights.sum(1).clamp_min(1)
