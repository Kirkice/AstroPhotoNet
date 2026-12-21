"""Matched, isolated point sources in stretched RGB; not calibrated photometry."""
import numpy as np

from .images import LUMA
from .psf import psf_centers
from .sky import sky_grid


_LUMA = np.asarray(LUMA, np.float32)
_DY, _DX = np.mgrid[-3:4, -3:4]
_CORE = np.maximum(abs(_DY), abs(_DX)) < 3
_U, _V = _DX[_CORE].astype(np.float32), _DY[_CORE].astype(np.float32)
_DISK = _DX**2 + _DY**2 <= 4
_RY, _RX = np.mgrid[-9:10, -9:10]
_RADIUS = np.rint(np.hypot(_RY, _RX))
_RINGS = tuple((_RY[_RADIUS == r], _RX[_RADIUS == r]) for r in (3, 4, 5, 6, 7, 9))
_BATCH = 1024


def _profiles(rgb, y, x):
    """Centroid xy, circularized moment FWHM, ellipticity, RGB fractions and peak excess."""
    result = np.empty((len(y), 8), np.float32)
    for start in range(0, len(y), _BATCH):
        rows = slice(start, start + _BATCH)
        patches = rgb[y[rows, None, None] + _DY, x[rows, None, None] + _DX].astype(np.float32)
        excess = patches[:, _CORE] - patches[:, ~_CORE].mean(axis=1, keepdims=True)
        flux = np.maximum(excess @ _LUMA, 0)
        peak = flux.max(axis=1) / np.iinfo(rgb.dtype).max
        flux /= np.maximum(flux.sum(axis=1, keepdims=True), 1e-8)
        u, v = flux @ _U, flux @ _V
        xx, yy = flux @ (_U*_U) - u*u, flux @ (_V*_V) - v*v
        xy = flux @ (_U*_V) - u*v
        trace = np.maximum(xx + yy, 1e-8)
        fwhm = 2.355 * np.sqrt(.5 * trace)
        ellipticity = np.hypot(xx - yy, 2 * xy) / trace
        color = np.maximum(excess.sum(axis=1), 0)
        color /= np.maximum(color.sum(axis=1, keepdims=True), 1e-8)
        result[rows] = np.column_stack((u, v, fwhm, ellipticity, color, peak))
    return result


def _wings(rgb, y, x):
    levels = [np.median(rgb[y[:, None] + dy, x[:, None] + dx] @ _LUMA, axis=1) for dy, dx in _RINGS]
    return (np.column_stack(levels[:-1]) - levels[-1][:, None]) / np.iinfo(rgb.dtype).max


class StarReference:
    """Freeze the source's detection priors, local noise, thresholds and faint subset."""
    def __init__(self, light, priors):
        self.light, self.priors = light, priors
        self.grid = sky_grid(light, priors)
        self.y, self.x = np.nonzero(psf_centers(light, priors, self.grid))
        self.profiles = _profiles(light, self.y, self.x)
        self.faint = self.profiles[:, -1] < .10

    def _rings(self, image, py, px):
        # Even if a star disappears, inspect its original position for new rings.
        h, w = image.shape[:2]
        keep = np.flatnonzero((np.minimum(self.y, py) >= 9) & (np.maximum(self.y, py) < h - 9)
                              & (np.minimum(self.x, px) >= 9) & (np.maximum(self.x, px) < w - 9))
        halos = dark = 0
        if image is not self.light:
            for start in range(0, len(keep), _BATCH):
                idx = keep[start:start + _BATCH]
                y, x = self.y[idx], self.x[idx]
                diff = _wings(image, py[idx], px[idx]) - _wings(self.light, y, x)
                noise = self.grid[y * self.grid.shape[0] // h, x * self.grid.shape[1] // w, 4]
                threshold = np.maximum(.01, 2 * noise)
                halos += np.count_nonzero(diff.max(axis=1) > threshold)
                dark += np.count_nonzero(diff.min(axis=1) < -threshold)
        return dict(ring_samples=len(keep), halo_count=int(halos), dark_ring_count=int(dark),
                    halo_fraction=halos / len(keep) if len(keep) else None,
                    dark_ring_fraction=dark / len(keep) if len(keep) else None)

    def measure(self, image):
        y, x = self.y, self.x
        if image is self.light:
            count = len(y)
            idx = np.arange(count)
            py, px = y, x
            measured = self.profiles
        else:
            centers = psf_centers(image, self.priors, self.grid)
            count = int(np.count_nonzero(centers))
            # Centers in either catalogue are separated by >=7 px: radius 2 matches are unique.
            dy, dx = _DY[_DISK], _DX[_DISK]
            idx, offset = np.nonzero(centers[y[:, None] + dy, x[:, None] + dx])
            py, px = y.copy(), x.copy()
            py[idx] += dy[offset]
            px[idx] += dx[offset]
            measured = _profiles(image, py[idx], px[idx])
        faint = int(self.faint.sum())
        retained = int(self.faint[idx].sum())
        stats = dict(source_count=len(y), detected_count=count, matched=len(idx),
                     retention=len(idx) / len(y) if len(y) else None,
                     faint_count=faint, faint_matched=retained, faint_retention=retained / faint if faint else None,
                     centroid_offset_px=None, centroid_offset_p95_px=None, source_fwhm_px=None,
                     fwhm_px=None, fwhm_mae_px=None, ellipticity_mae=None, color_fraction_mae=None,
                     **self._rings(image, py, px))
        if len(idx):
            reference = self.profiles[idx]
            error = measured - reference
            offset = np.hypot((px[idx] - x[idx]) + error[:, 0], (py[idx] - y[idx]) + error[:, 1])
            stats.update(centroid_offset_px=float(offset.mean()), centroid_offset_p95_px=float(np.percentile(offset, 95)),
                         source_fwhm_px=float(reference[:, 2].mean()), fwhm_px=float(measured[:, 2].mean()),
                         fwhm_mae_px=float(abs(error[:, 2]).mean()), ellipticity_mae=float(abs(error[:, 3]).mean()),
                         color_fraction_mae=float(abs(error[:, 4:7]).mean()))
        return stats
