"""Matched aperture statistics for isolated, unsaturated stars in display RGB."""
import numpy as np

from ..images import LUMA
from ..masks import EXPERTS, load_masks
from ..psf import psf_centers
from ..sky import sky_grid


def _moments(rgb, y, x):
    dy, dx = np.mgrid[-3:4, -3:4]
    patches = rgb[y[:, None, None] + dy, x[:, None, None] + dx] @ np.asarray(LUMA, np.float32)
    ring = np.maximum(abs(dx), abs(dy)) == 3
    background = patches[:, ring].mean(axis=1)
    light = np.maximum(patches[:, ~ring] - background[:, None], 0)
    light /= np.maximum(light.sum(axis=1, keepdims=True), 1e-9)
    u, v = dx[~ring], dy[~ring]
    cx, cy = light @ u, light @ v
    trace = light @ (u*u + v*v) - cx*cx - cy*cy
    return x + cx, y + cy, 2.355 * np.sqrt(np.maximum(0, trace * 0.5))


def star_metrics(path, source, prediction):
    masks = load_masks(path, rgb=source)
    priors = tuple(masks[key] for key in EXPERTS)
    grid = sky_grid(source, priors)
    y, x = np.nonzero(psf_centers(source, priors, grid))
    # Use the same quantization, detector threshold, and sky noise for both images.
    result = np.rint(prediction * np.iinfo(source.dtype).max).astype(source.dtype)
    centers = psf_centers(result, priors, grid)
    count = int(np.count_nonzero(centers))
    # Candidates are separated by >=7 pixels. Within radius two the match is unique.
    dy, dx = np.mgrid[-2:3, -2:3]
    disk = dx*dx + dy*dy <= 4
    dy, dx = dy[disk], dx[disk]
    nearby = centers[y[:, None] + dy, x[:, None] + dx]
    idx, offset = np.nonzero(nearby)
    stats = dict(source_count=len(y), prediction_count=count, matched=len(idx),
                 unmatched_prediction=count - len(idx), match_fraction=len(idx)/len(y) if len(y) else None,
                 centroid_shift_p95_px=None, moment_fwhm_relative_change_p95=None)
    if len(idx):
        y, x = y[idx], x[idx]
        sx, sy, sw = _moments(source, y, x)
        px, py, pw = _moments(result, y + dy[offset], x + dx[offset])
        stats.update(centroid_shift_p95_px=float(np.percentile(np.hypot(px - sx, py - sy), 95)),
                     moment_fwhm_relative_change_p95=float(np.percentile(abs(pw / sw - 1), 95)))
    return stats
