"""Full-frame, source-resolution guidance for single-image AstroSR."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Analysis:
    sigma: np.ndarray
    confidence: np.ndarray
    stars: np.ndarray
    cos2: np.ndarray
    sin2: np.ndarray
    detail: np.ndarray | None


def _noise(y):
    # Non-overlapping, unit-norm diagonal Haar differences cancel ramps.
    # Estimate the Gaussian scale from their absolute median per ~32px cell.
    h, w = y.shape
    if min(h, w) < 2:
        return np.full_like(y, 1e-4)
    pairs = y[:h // 2 * 2, :w // 2 * 2]
    hh = pairs[::2, ::2] - pairs[1::2, ::2]
    hh -= pairs[::2, 1::2] - pairs[1::2, 1::2]
    np.abs(hh, out=hh)
    rows, cols = max(1, h // 32), max(1, w // 32)
    # Subsample to equally sized cells without averaging away noise.
    bh, bw = hh.shape[0] // rows, hh.shape[1] // cols
    if hh.shape != (rows * bh, cols * bw):
        hh = cv2.resize(hh, (cols * bw, rows * bh), interpolation=cv2.INTER_NEAREST)
    scale = np.median(hh.reshape(rows, bh, cols, bw), axis=(1, 3))
    scale *= 0.5 / 0.67449
    return cv2.resize(np.maximum(scale, 1e-4), (w, h))


def _tensor(y, noise):
    dx = cv2.Sobel(y, cv2.CV_32F, 1, 0, scale=1 / 8)
    dy = cv2.Sobel(y, cv2.CV_32F, 0, 1, scale=1 / 8)
    xx, yy, xy = (cv2.GaussianBlur(v, (7, 7), 1.3) for v in (dx * dx, dy * dy, dx * dy))
    # The two Sobel components together carry 3/8 of white noise power.
    # Subtract twice this expectation before trusting detail. Negating the
    # double-angle vector turns the dominant gradient into the edge tangent.
    energy = xx + yy
    floor = 0.75 * noise**2
    denom = energy + 2 * floor
    confidence = np.maximum(energy - floor, 0) / denom
    return confidence, (yy - xx) / denom, (-2 * xy) / denom


_ROW, _COL = np.mgrid[-5:6, -5:6].reshape(2, -1)
_Y, _X = _ROW.astype(np.float32), _COL.astype(np.float32)
_LOG2 = np.float32(np.log(2))
_RING = np.maximum(abs(_X), abs(_Y)) == 5
_MOMENTS = np.stack((_X, _Y, _X**2, _Y**2, _X * _Y), axis=1)
_EARLIER = np.array([[1, 1, 1], [1, 0, 0], [0, 0, 0]], np.uint8)


def _peaks(y, noise, start, stop):
    smooth = cv2.GaussianBlur(y, (3, 3), 0)
    # Break ties at quantized peaks. Suppressing just the fainter peak of
    # a binary would bias the brighter one's width, so exclude both.
    peaks = (smooth == cv2.dilate(smooth, None)) & (smooth > cv2.dilate(smooth, _EARLIER))
    peaks &= smooth > cv2.blur(y, (11, 11)) + 3 * noise
    count = cv2.boxFilter(peaks.view(np.uint8), cv2.CV_16U, (11, 11), normalize=False)
    peaks &= count == 1
    start = max(5, start)
    r, c = np.nonzero(peaks[start:min(stop, len(y) - 5), 5:-5])
    return r + start, c + 5


def _measure(y, noise, r, c, stars):
    patches = np.lib.stride_tricks.sliding_window_view(y, (11, 11))[r - 5, c - 5].reshape(-1, 121)
    bg = np.median(patches[:, _RING], axis=1)
    peak = y[r, c] - bg
    local = noise[r, c]
    flux = np.maximum(patches - (bg + np.maximum(2 * local, 0.05 * peak))[:, None], 0)
    mass = flux.sum(1)
    cx, cy, xx, yy, xy = (flux @ _MOMENTS / np.maximum(mass, local)[:, None]).T
    xx -= cx**2
    yy -= cy**2
    xy -= cx * cy
    trace = xx + yy
    good = ((peak > 8 * local) & (patches.max(1) < 0.995) & (mass > 1.6 * peak)
            & (cx**2 + cy**2 < 1) & (trace > 0.6) & (np.hypot(xx - yy, 2 * xy) < 0.4 * trace))
    r, c = r[good], c[good]
    cx, cy, trace = cx[good], cy[good], trace[good]
    # A compact, subpixel-centred footprint for interpolation even in Fast,
    # where profile fitting is skipped. Overlapping wings must not add up.
    r2 = (_X - cx[:, None])**2 + (_Y - cy[:, None])**2
    mask = np.exp(-r2 / (1.5 + trace[:, None]))
    mask *= np.minimum(1, peak[good] / (12 * local[good]))[:, None]
    np.maximum.at(stars, (r[:, None] + _ROW, c[:, None] + _COL), mask)
    return r, c, bg[good], cx, cy, trace


def _fit(y, noise, r, c, bg, cx, cy, trace):
    """Batched Huber-weighted Moffat fits, parameterized by log FWHM and log beta."""
    patch = np.lib.stride_tricks.sliding_window_view(y, (11, 11))[r - 5, c - 5].reshape(-1, 121)
    peak = y[r, c] - bg
    patch -= bg[:, None]
    patch /= peak[:, None]
    cutoff = np.maximum(0.04, 2.5 * noise[r, c] / peak)[:, None]
    width = np.sqrt(2.5 * trace[:, None])
    beta = np.full_like(width, 3)
    level, amp = np.zeros_like(width), np.ones_like(width)
    cx, cy = cx[:, None], cy[:, None]
    damping = 0.001 * np.eye(6, dtype=np.float32)
    for step in range(7):
        dx, dy = _X - cx, _Y - cy
        half = np.expm1(_LOG2 / beta)
        scale = 4 * half / width**2
        q = (dx**2 + dy**2) * scale
        profile = (1 + q)**-beta
        signal = amp * profile
        error = patch - level - signal
        if step == 6:
            break
        # Analytic derivatives, including how beta changes the scale at
        # fixed FWHM. Damping keeps the nearly Gaussian limit well posed.
        grad = 2 * beta * signal / (1 + q)
        db = signal * (_LOG2 * (1 + half) / half * q / (1 + q) - beta * np.log1p(q))
        jac = np.stack((np.ones_like(q), profile, grad * scale * dx, grad * scale * dy, grad * q, db), axis=1)
        weighted = jac * (cutoff / np.maximum(abs(error), cutoff))[:, None, :]
        lhs = weighted @ jac.transpose(0, 2, 1)
        lhs += damping
        delta = np.linalg.solve(lhs, weighted @ error[..., None])
        level += delta[:, 0]
        amp += delta[:, 1]
        cx += delta[:, 2]
        cy += delta[:, 3]
        width = np.clip(width * np.exp(delta[:, 4].clip(-0.5, 0.5)), 1, 6)
        beta = np.clip(beta * np.exp(delta[:, 5].clip(-0.5, 0.5)), 1.3, 12)
    # Reject poor profiles (including unresolved blends) rather than using
    # a robust fit to justify a bad sample. Allow for measured sky noise.
    mse = (error**2).mean(1)
    good = ((mse < 0.025**2 + 2 * (noise[r, c] / peak)**2) & ((cx**2 + cy**2)[:, 0] < 1)
            & (width[:, 0] > 1.1) & (width[:, 0] < 5.5))
    return r[good], c[good], width[good, 0]


def _sigma(y, noise, samples, quality):
    count = sum(len(sample[0]) for sample in samples)
    if count < 3:
        return np.zeros_like(y)
    # Bound the fit cost, sampling across the whole frame in scan order.
    indices = np.linspace(0, count - 1, min(count, 1024), dtype=int)
    r, c, width = _fit(y, noise, *(np.concatenate(values)[indices] for values in zip(*samples)))
    if len(width) < 3:
        return np.zeros_like(y)
    median = np.median(width)
    deviation = abs(width - median)
    mad = np.median(deviation)
    keep = deviation <= max(3.5 * mad, 0.25 * median)
    if keep.sum() < 3 or mad > 0.35 * median:
        return np.zeros_like(y)
    # A finished PNG is already resampled and sharpened. Invert only 40%
    # of the Gaussian-equivalent stellar width, never the full optical PSF.
    blur = np.minimum(width[keep] * (0.4 / 2.355), 0.65).astype(np.float32)
    prior = np.median(blur)
    h, w = y.shape
    if (quality == 'quality' or len(blur) < 8
            or max(np.ptp(r[keep]) / h, np.ptp(c[keep]) / w) < 0.3):
        return np.full_like(y, prior)

    # Normalized convolution on a small grid. One global pseudo-observation
    # stabilizes isolated measurements and fills holes in the star field.
    rows, cols = max(1, round(32 * h / max(h, w))), max(1, round(32 * w / max(h, w)))
    cells = r[keep] * rows // h, c[keep] * cols // w
    sums = np.zeros((rows, cols), np.float32)
    counts = np.zeros_like(sums)
    np.add.at(sums, cells, blur)
    np.add.at(counts, cells, 1)
    sums, counts = (cv2.GaussianBlur(v, (0, 0), 4, borderType=cv2.BORDER_CONSTANT) for v in (sums, counts))
    field = (sums + 0.01 * prior) / (counts + 0.01)
    return cv2.resize(np.minimum(field, 0.65), (w, h))


def _detail(y, noise, stars, strength):
    """Build a signed LR luminance correction, independent of the solver's tile grid."""
    result = np.empty_like(y)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    # A 14 px Gaussian needs 56 rows on either side, plus the opening radius.
    for top in range(0, len(y), 512):
        start = max(0, top - 68)
        end = min(top + 512, len(y))
        region = slice(start, end + 68)
        light, floor = y[region], noise[region]
        # Suppress compact bright outliers *before* building the pyramid; otherwise
        # the coarse bands would spread a dark annulus far beyond the star mask.
        excess = light - cv2.morphologyEx(light, cv2.MORPH_OPEN, disk)
        compact = np.maximum(0, excess - np.maximum(5 * floor, 0.025))
        diffuse = light - compact
        guard = np.maximum(stars[region], np.minimum(1, compact * 25))
        guard = cv2.GaussianBlur(cv2.dilate(guard, None), (9, 9), 1.4)
        fine = cv2.GaussianBlur(diffuse, (0, 0), 0.85)
        delta = np.zeros_like(fine)
        for radius, gain, threshold in ((2.2, 0.44, 1.6), (5.5, 0.38, 1.1), (14, 0.26, 0.8)):
            coarse = cv2.GaussianBlur(diffuse, (0, 0), radius)
            band = fine - coarse
            # Soft shrinkage: broad, faint structure can survive at scales
            # where uncorrelated pixel noise has already averaged away.
            cutoff = np.maximum(floor * threshold, 0.002)
            band *= np.maximum(0, 1 - cutoff / np.maximum(np.abs(band), cutoff))
            delta += gain * band
            fine = coarse
        delta *= strength * (1 - guard)
        # No new extrema across a hard edge. Limit darkening on near-black sky
        # and roll off large corrections around bright cores.
        limit = np.minimum(0.045, np.minimum(light, 1 - light) * 0.18)
        delta = np.clip(delta, -limit, limit)
        lower = cv2.erode(diffuse, None, iterations=5) - diffuse
        upper = cv2.dilate(diffuse, None, iterations=5) - diffuse
        result[top:end] = np.clip(delta, lower, upper)[top - start:end - start]
    return result


def analyze(y: np.ndarray, quality: str) -> Analysis:
    """Analyze normalized float32 PNG luminance in original pixel coordinates."""
    noise = _noise(y)
    stars = np.zeros_like(y)
    confidence, cos2, sin2 = (np.empty_like(y) for _ in range(3))
    samples = []
    # Bound dense workspace with stripes. Ten rows cover a peak's isolation
    # box plus the background box used by the outermost candidate.
    for start in range(0, len(y), 256):
        stop = min(start + 256, len(y))
        top = max(start - 10, 0)
        stripe = slice(top, stop + 10)
        inner = slice(start - top, stop - top)
        for dest, field in zip((confidence, cos2, sin2), _tensor(y[stripe], noise[stripe])):
            dest[start:stop] = field[inner]
        if min(y.shape) < 11:
            continue
        r, c = _peaks(y[stripe], noise[stripe], inner.start, inner.stop)
        r += top
        for i in range(0, len(r), 2048):
            sample = _measure(y, noise, r[i:i + 2048], c[i:i + 2048], stars)
            if quality != 'fast' and len(sample[0]):
                samples.append(sample)
    strength = {'pro': 0.75, 'ultra': 1.15}.get(quality)
    detail = _detail(y, noise, stars, strength) if strength else None
    return Analysis(_sigma(y, noise, samples, quality), confidence, stars, cos2, sin2, detail)
