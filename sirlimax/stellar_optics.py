"""Estimate extended stellar light around resolved bright cores in stretched RGB."""

import cv2
import numpy as np


def _cores(luma):
    # Contours avoid a full-size integer label image for sparse bright cores.
    contours, _ = cv2.findContours((luma > 0.90).view(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        _, _, w, h = cv2.boundingRect(contour)
        if min(w, h) < 3 or max(w, h) > 1.8 * min(w, h):
            continue
        m = cv2.moments(contour)
        if m['m00'] < 0.4 * w * h:
            continue
        cx, cy = m['m10'] / m['m00'], m['m01'] / m['m00']
        radius = np.sqrt(m['m00'] / np.pi) + 0.5
        if radius < min(luma.shape) / 12:
            yield cx, cy, radius


def _sample(image, x, y):
    return cv2.remap(image, x.astype(np.float32, copy=False), y.astype(np.float32, copy=False),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _axes(luma, cx, cy, radius, reach):
    """Look for thin continuous ridges on *both* sides, at arbitrary angles."""
    angles = np.arange(360, dtype=np.float32)[:, None] * (np.pi / 360)
    dx, dy = np.cos(angles), np.sin(angles)
    r = np.linspace(3 * radius, reach * 0.8, 64, dtype=np.float32)
    r = np.concatenate([r, -r])
    x, y = cx + dx * r, cy + dy * r
    offset = max(2.5, radius * 0.65)
    center = _sample(luma, x, y)
    left = _sample(luma, x - dy * offset, y + dx * offset)
    right = _sample(luma, x + dy * offset, y - dx * offset)
    ridge = center - (left + right) * 0.5
    # The median ignores unrelated stars crossing a candidate ray. Missing
    # parts outside the frame must not vote via reflected image content.
    valid = (x >= 0) & (x < luma.shape[1]) & (y >= 0) & (y < luma.shape[0])
    score = np.median(np.where(valid, ridge, 0).reshape(len(angles), 2, -1), axis=2).min(axis=1)
    baseline = np.median(score)
    cutoff = max(0.003, baseline + 6 * 1.4826 * np.median(np.abs(score - baseline)))
    maxima = (score >= np.roll(score, 1)) & (score > np.roll(score, -1)) & (score > cutoff)
    for i in np.flatnonzero(maxima):
        if score[i] >= score[np.arange(i-8, i+9) % len(score)].max():
            yield float(dx[i, 0]), float(dy[i, 0])


def _spikes(rgb, cx, cy, radius, reach, axes):
    """Interpolate across each ray, never across the entire stellar footprint."""
    width = max(1.5, 0.4 * radius)
    for dx, dy in axes:
        # Work only in a narrow strip around the line, not the enclosing box.
        along = np.arange(-reach, reach + 1, dtype=np.float32)
        across = np.arange(-np.ceil(2 * width), np.ceil(2 * width) + 1, dtype=np.float32)[:, None]
        if abs(dx) >= abs(dy):
            x = np.rint(cx) + along + np.zeros_like(across)
            y = np.rint(cy + (x - cx) * dy / dx) + across
        else:
            y = np.rint(cy) + along + np.zeros_like(across)
            x = np.rint(cx + (y - cy) * dx / dy) + across
        cross = (y - cy) * dx - (x - cx) * dy
        distance = np.abs((x - cx) * dx + (y - cy) * dy)
        keep = ((x >= 0) & (x < rgb.shape[1]) & (y >= 0) & (y < rgb.shape[0])
                & (distance > 2 * radius) & (distance < reach) & (np.abs(cross) < 1.5 * width))
        # Keep the maps rectangular: flattening a long ray into a column
        # exceeds OpenCV's 32767-pixel per-axis limit on full-size images.
        side = 2.2 * width
        a = _sample(rgb, x + dy * (cross + side), y - dx * (cross + side))[keep]
        b = _sample(rgb, x + dy * (cross - side), y - dx * (cross - side))[keep]
        x, y, cross, distance = (v[keep] for v in (x, y, cross, distance))
        baseline = a + (b - a) * (0.5 + cross / (2 * side))[:, None]
        weight = np.clip(2.5 - np.abs(cross) / width * 1.7, 0, 1)
        weight *= np.clip((reach - distance) / (0.2 * reach), 0, 1)
        ix = y.astype(int), x.astype(int)
        values = rgb[ix]
        rgb[ix] = values - np.maximum(values - baseline, 0) * weight[:, None]


def _halo(rgb, cx, cy, radius):
    """Keep only common radial excess; opposite sectors cancel a linear sky slope."""
    reach = int(np.ceil(22 * radius))
    r = np.linspace(0, reach, 81, dtype=np.float32)
    angles = np.arange(64, dtype=np.float32)[:, None] * (np.pi / 32)
    x = cx + np.cos(angles) * r
    y = cy + np.sin(angles) * r
    valid = (x >= 0) & (x < rgb.shape[1]) & (y >= 0) & (y < rgb.shape[0])
    pairs = (valid[:32] & valid[32:]).all(axis=1)
    if pairs.sum() < 12:
        return
    samples = _sample(rgb, x, y)
    profiles = (samples[:32][pairs] + samples[32:][pairs]) * 0.5
    profiles -= np.median(profiles[:, -9:], axis=1, keepdims=True)
    # Outlying bright sectors are usually nebulosity. Require a measurable
    # shoulder outside the core and avoid claiming the blue of reflection dust.
    curve = np.percentile(profiles, 30, axis=0).astype(np.float32)
    if curve[18:27].mean() < 0.008:
        return
    curve = cv2.GaussianBlur(curve[:, None], (1, 7), 1.3)[:, 0]
    curve = np.minimum.accumulate(curve.clip(min=0), axis=0)
    curve = np.minimum(curve, curve.min(axis=1, keepdims=True) * 1.3)
    # The inner shoulder overlaps the compact-source interpolation. Leave
    # headroom for azimuthal variations instead of digging a dark annulus.
    curve[:13] = curve[13]
    curve *= (0.72 + 0.28 * np.clip((r / radius - 4) / 6, 0, 1))[:, None]
    curve *= np.clip((reach - r) / (reach * 0.25), 0, 1)[:, None]
    x0, y0 = max(0, int(cx) - reach), max(0, int(cy) - reach)
    patch = rgb[y0:int(cy)+reach+1, x0:int(cx)+reach+1]
    rows, cols = np.ogrid[:patch.shape[0], :patch.shape[1]]
    d = np.hypot((rows + y0 - cy).astype(np.float32), (cols + x0 - cx).astype(np.float32))
    d *= (len(r) - 1) / reach
    np.minimum(d, len(r) - 1, out=d)
    halo = _sample(curve[None], d, np.zeros_like(d))
    np.subtract(patch, halo, out=patch)
    np.maximum(patch, 0, out=patch)


def _wide_core(field, original, stars, mask, cx, cy, radius):
    """Continue the measured colours around a clipped star into its interior."""
    # Sample *after* removing compact companions, spikes and the radial halo.
    # Medians across a band are less sensitive to leftover star wings than a
    # single circular boundary. Never mirror missing sky over the frame edge.
    angles = np.arange(64, dtype=np.float32)[:, None] * (np.pi / 32)
    dx, dy = np.cos(angles), np.sin(angles)
    reach = 7.5 * radius
    radii = np.linspace(0.66, 1.10, 13, dtype=np.float32) * reach
    x, y = cx + dx * radii, cy + dy * radii
    valid = ((x >= 0) & (x < field.shape[1]) & (y >= 0) & (y < field.shape[0])).all(axis=1)
    if valid.sum() < 40:
        return
    samples = _sample(field, x, y)[valid]
    levels = np.median(samples[:, -7:], axis=1)
    if np.median(levels) > 0.7:
        return
    # Harmonic interpolation alone has constant circular mean. Allow the
    # broad radial trend shared by both bands to continue under the core.
    inner = np.median(samples[:, :5], axis=1)
    trend = np.clip(np.median(inner - levels, axis=0) * 1.35, -0.04, 0.04)

    # Harmonic extension on the unit disk. Mode n decays as r**n, so nearby
    # dust lanes affect the boundary without drawing radial spokes to the centre.
    phase = angles[valid] * np.arange(1, 9)
    basis = np.column_stack((np.ones(len(levels)), np.cos(phase), np.sin(phase)))
    penalty = 0.03 * np.arange(1, 9)**2
    regularizer = np.diag(np.r_[0, penalty, penalty])
    coeff = np.linalg.solve(basis.T @ basis + regularizer, basis.T @ levels).astype(np.float32)
    x0, y0 = max(0, int(cx - reach)), max(0, int(cy - reach))
    region = np.s_[y0:int(cy + reach) + 1, x0:int(cx + reach) + 1]
    patch = field[region]
    x = (np.arange(patch.shape[1], dtype=np.float32) + x0 - cx) / reach
    y = (np.arange(patch.shape[0], dtype=np.float32) + y0 - cy) / reach
    distance = np.hypot(y[:, None], x)
    inside = distance < 1
    z = (x + 1j * y[:, None])[inside].astype(np.complex64, copy=False)
    modes = coeff[1:9] - 1j * coeff[9:]
    estimate = np.broadcast_to(modes[-1], (len(z), 3)).copy()
    for mode in modes[-2::-1]:
        estimate *= z[:, None]
        estimate += mode
    estimate *= z[:, None]
    r = distance[inside, None]
    fill = estimate.real + coeff[0] + (1 - r*r) * trend
    # Match both value and slope at the outer edge; no constant inner disk.
    t = np.minimum((1 - r) / 0.5, 1)
    blend = t*t * (3 - 2*t)
    values = patch[inside]
    source = original[region][inside]
    corrected = np.clip(values + blend * (fill - values), 0, source)
    patch[inside] = corrected
    stellar = source - corrected
    stars[region][inside] = stellar
    confidence = np.minimum(stellar.max(axis=1) * 5, 1)
    mask[region][inside] = np.maximum(mask[region][inside], confidence)


def restore_cores(field, original, stars, mask, cores):
    for cx, cy, radius in cores:
        if radius >= 4:
            _wide_core(field, original, stars, mask, cx, cy, radius)


def remove_optics(rgb, luma):
    """Return the corrected field and resolved cores for final interpolation."""
    cores = sorted(_cores(luma), key=lambda c: -c[2])
    if not cores:
        return None, cores
    cleaned = rgb.copy()
    for cx, cy, radius in cores:
        reach = int(np.ceil(36 * radius))
        _spikes(cleaned, cx, cy, radius, reach, _axes(luma, cx, cy, radius, reach))
        _halo(cleaned, cx, cy, radius)
    return cleaned, cores
