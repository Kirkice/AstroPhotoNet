"""Heuristic, additive separation of stretched deep-sky RGB, not photometry."""

import cv2
import numpy as np

from .images import LUMA
from .stellar_optics import remove_optics, restore_cores


def _profile(image, y, x, radius):
    """Drops along four diameters; pairing opposite samples cancels a local slope."""
    h, w = image.shape
    diagonal = round(radius / np.sqrt(2))
    center = image[y, x]
    drops = []
    for dy, dx in ((0, radius), (radius, 0), (diagonal, diagonal), (diagonal, -diagonal)):
        left = image[(y - dy).clip(0, h - 1), (x - dx).clip(0, w - 1)]
        right = image[(y + dy).clip(0, h - 1), (x + dx).clip(0, w - 1)]
        drops.append(center - (left + right) * 0.5)
    return np.mean(drops, axis=0), np.minimum.reduce(drops)


def _peaks(luma):
    smooth = cv2.GaussianBlur(luma, (0, 0), 0.8)
    detail = cv2.GaussianBlur(luma, (0, 0), 3)
    cv2.subtract(smooth, detail, dst=detail)
    stride = max(1, round(np.sqrt(detail.size / 262144)))
    sample = detail[::stride, ::stride]
    center = np.median(sample)
    noise = max(1.4826 * np.median(np.abs(sample - center)), 1e-4)
    y, x = np.nonzero((detail > center + 3.75 * noise) & (smooth == cv2.dilate(smooth, None)))
    confidence = ((detail[y, x] - center) / noise - 3.25).clip(0, 2) * 0.5
    del detail, sample

    # Measure at the radius closest to half-height. A point defect loses too
    # much contrast on smoothing; a ridge has at least one shallow diameter.
    profiles = [_profile(smooth, y, x, r) for r in (2, 4, 8, 14)]
    drop, weakest = (np.stack(values) for values in zip(*profiles))
    contrast = np.maximum(drop.max(axis=0), noise)
    # A sharp core on a broad cloud has two different scales. Estimate its
    # local contrast from the 4/8px drops, cancelling quadratic cloud curvature.
    compact = (drop[0] > 0.48 * drop[1]) & (drop[2] > drop[1]) & (drop[3] > 1.5 * drop[1])
    local = np.maximum((4 * drop[1] - drop[2]) / 3, drop[0])
    contrast = np.where(compact, np.maximum(local, noise), contrast)
    fraction = drop[:3] / contrast
    scale = np.abs(fraction - 0.5).argmin(axis=0)
    idx = (scale, np.arange(len(x)))
    keep = ((luma[y, x] - smooth[y, x] < 2.1 * drop[0]) & (drop[2] > 0.6 * contrast)
            & (weakest[idx] > 0.4 * drop[idx]))
    # Gaussian-equivalent width, correcting for detection blur and the integer
    # sampling radii (the first diagonal is only sqrt(2) pixels away).
    radius = np.array([1.7, 4.1, 8.2], np.float32)[scale[keep]]
    variance = radius**2 / (-2 * np.log1p(-fraction[idx][keep].clip(0.05, 0.98)))
    width = np.sqrt(np.maximum(variance - 0.8**2, 0.5**2))
    return y[keep], x[keep], width, confidence[keep]


def _fine_peaks(luma):
    """Detect undersampled stars on a locally flattened field, including close pairs."""
    smooth = cv2.GaussianBlur(luma, (0, 0), 0.5)
    detail = cv2.GaussianBlur(luma, (0, 0), 1.7)
    cv2.subtract(smooth, detail, dst=detail)
    stride = max(1, round(np.sqrt(detail.size / 262144)))
    sample = detail[::stride, ::stride]
    median = np.median(sample)
    sigma = max(1.4826 * np.median(np.abs(sample - median)), 1e-4)
    y, x = np.nonzero((detail > median + 3.5 * sigma) & (detail == cv2.dilate(detail, None)))
    strength = detail[y, x] - median
    drop, weakest = _profile(detail, y, x, 2)
    # A one-pixel defect has no supporting flux after undoing the known
    # centre weight of the 0.5px smoothing kernel. Ridges fail across one axis.
    center = cv2.getGaussianKernel(5, 0.5)[2, 0] ** 2
    surround = (smooth[y, x] - center * luma[y, x]) / (1 - center)
    contrast, _ = _profile(luma, y, x, 3)
    support = surround - (luma[y, x] - contrast)
    keep = ((weakest > 0.36 * drop) & (drop > 0.55 * strength)
            & (support > np.maximum(0.08 * contrast, 0.7 * sigma)))
    # The narrow pass should not expand the mask of extended structures.
    width = np.where(drop[keep] > 0.9 * strength[keep], 0.75, 1.1).astype(np.float32)
    confidence = np.clip(strength[keep] / sigma - 3, 0, 1)
    return y[keep], x[keep], width, confidence


def _bright_peaks(luma):
    """Resolve broad, clipped cores whose full-resolution centre is flat."""
    small = _reduce(luma)
    y, x, width, confidence = _peaks(small)
    contrast, weakest = _profile(small, y, x, 5)
    keep = ((small[y, x] > 0.65) & (contrast > 0.18) & (weakest > contrast * 0.6)
            & (width > 1.1))
    sy, sx = np.divide(luma.shape, small.shape)
    rows = np.floor((y[keep] + 0.5) * sy).astype(int)
    cols = np.floor((x[keep] + 0.5) * sx).astype(int)
    radius = width[keep] * min(sy, sx)
    # A pinprick star embedded in a reflection nebula can give the whole
    # cloud a round profile. Only widen if the clipped core scales with it.
    saturated = np.zeros(len(rows), dtype=bool)
    for i, (row, col, r) in enumerate(zip(rows, cols, radius)):
        half = int(np.ceil(r * 0.6))
        core = luma[max(0, row-half):row+half+1, max(0, col-half):col+half+1]
        saturated[i] = np.count_nonzero(core > 0.95) >= 0.2 * r**2
    return rows[saturated], cols[saturated], radius[saturated], confidence[keep][saturated]


def _star_mask(luma):
    detections = (_peaks(luma), _fine_peaks(luma), _bright_peaks(luma))
    y, x, width, confidence = (np.concatenate(parts) for parts in zip(*detections))
    del detections
    h, w = luma.shape
    mask = np.zeros((h, w), np.float32)
    # Stamp only detected sources, with a flat core and feathered wings. Group
    # similar widths and bound the temporary stamp buffer even in crowded fields.
    widths = np.array([0.75, 1.1, 1.6, 2.3, 3.3, 4.8, 7, 10, 14, 20], np.float32)
    groups = np.searchsorted(widths, width).clip(max=len(widths) - 1)
    for group, sigma in enumerate(widths):
        hits = np.flatnonzero(groups == group)
        if not hits.size:
            continue
        radius = int(np.ceil(4.5 * sigma))
        offset = np.arange(-radius, radius + 1)
        distance = np.hypot(offset[:, None], offset).astype(np.float32) / sigma
        wing = np.clip((4.5 - distance) / 2, 0, 1)
        wing *= wing * (3 - 2 * wing)
        batch = 524288 // wing.size
        for start in range(0, hits.size, batch):
            ids = hits[start:start + batch]
            rows = (y[ids, None, None] + offset[:, None]).clip(0, h - 1)
            cols = (x[ids, None, None] + offset).clip(0, w - 1)
            np.maximum.at(mask, (rows, cols), confidence[ids, None, None] * wing)
    return mask


def _reduce(image):
    h, w = image.shape[:2]
    return cv2.resize(image, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)


def _surround(image):
    small = _reduce(image)
    # A weak, wider kernel supplies support inside large or overlapping cores.
    return cv2.GaussianBlur(small, (0, 0), 1.25) + 0.05 * cv2.GaussianBlur(small, (0, 0), 5)


def _compact_excess(rgb, mask):
    """Interpolate the local RGB field through stars by normalized convolution."""
    if not mask.any():
        return np.zeros_like(rgb)
    weight = 1 - mask
    weight **= 4
    weight += 1e-10
    support = _surround(weight)
    stars = np.empty_like(rgb)
    scratch = np.empty_like(mask)
    for channel in range(3):
        plane = rgb[..., channel]
        np.multiply(plane, weight, out=scratch)
        base = _surround(scratch)
        base /= support
        cv2.resize(base, mask.shape[::-1], dst=scratch)
        np.subtract(plane, scratch, out=scratch)
        np.maximum(scratch, 0, out=scratch)
        np.multiply(scratch, mask, out=stars[..., channel])
    return stars


def _sky_model(small):
    """Fit quiet sky before allowing curvature; a broad cloud also looks like a dome."""
    h, w = small.shape[:2]
    rows, cols = min(24, h), min(24, w)
    cells = cv2.resize(small, (cols, rows), interpolation=cv2.INTER_AREA).reshape(-1, 3)

    def centers(n):
        return (np.arange(n, dtype=np.float32) + 0.5) * (2 / n) - 1

    x, y = np.meshgrid(centers(cols), centers(rows))
    basis = np.column_stack([a.ravel() for a in (np.ones_like(x), x, y, x*x, x*y, y*y)])
    # Exclude registration edges. Use a common RGB weight: a red emission
    # region can be inconspicuous in luminance but still bias the sky colour.
    if min(rows, cols) >= 8:
        interior = (np.abs(x.ravel()) < 1 - 2 / cols) & (np.abs(y.ravel()) < 1 - 2 / rows)
        basis, cells = basis[interior], cells[interior]
    plane = basis[:, :3]
    weight = np.ones((len(cells), 1), np.float32)
    for _ in range(8):
        coeff = np.linalg.lstsq(plane * weight, cells * weight, rcond=None)[0]
        delta = cells - plane @ coeff
        # Emission is positive. Suppress it earlier than negative residuals,
        # while still rejecting dark absorption and clipped borders.
        error = np.maximum(delta.max(axis=1), -0.4 * delta.min(axis=1))
        scale = max(np.percentile(error, 20) * 1.5, 2e-4)
        weight = (1 / (1 + (error / scale)**2))[:, None]
    # Fit curvature on quiet cells, but require it to explain the whole field.
    # Otherwise a local cloud can pull the sky surface up around itself.
    curved = np.linalg.lstsq(basis * weight, cells * weight, rcond=None)[0]
    if np.linalg.norm(cells - basis @ curved) < 0.25 * np.linalg.norm(delta):
        # The plane's weights favour dark corners on vignetted frames. Refit
        # around the accepted curve so the centre also constrains the model.
        residual = np.max(np.abs(cells - basis @ curved), axis=1, keepdims=True)
        weight = 1 / (1 + (residual / max(2 * np.median(residual), 2e-4))**2)
        coeff = np.linalg.lstsq(basis * weight, cells * weight, rcond=None)[0]
    else:
        coeff = np.pad(coeff, ((0, 3), (0, 0)))
    x = centers(w)[None, :, None]
    y = centers(h)[:, None, None]
    a, b, c, d, e, f = coeff
    model = a + x * (b + d * x) + y * (c + f * y) + (x * y) * e
    return np.clip(model, 0, 1, out=model)


def _diffuse(starless):
    # Median filtering after binning suppresses isolated missed stars and hot
    # pixels. Work in RGB so even nearly isoluminant dust/emission can register.
    small = cv2.medianBlur(_reduce(starless), 3)
    background = _sky_model(small)
    small -= background
    fine = cv2.GaussianBlur(small, (0, 0), 0.9)
    medium = cv2.GaussianBlur(small, (0, 0), 3)
    coarse = cv2.GaussianBlur(small, (0, 0), 9)
    # Estimate noise from local high frequencies, not from the brightness
    # distribution of the whole object. Coherent weak signal survives averaging.
    noise = max(1.4826 * np.median(np.abs(small - fine)), 0.00035)
    confidence = np.zeros(small.shape[:2], np.float32)
    for signal, factor in ((fine, 2.5), (medium, 1.2), (coarse, 0.65)):
        amplitude = np.maximum(signal.max(axis=2), -0.6 * signal.min(axis=2))
        threshold = max(noise * factor, 0.001, 1.35 * np.percentile(amplitude, 25))
        amplitude -= threshold
        amplitude /= 1.3 * threshold
        np.maximum(confidence, amplitude, out=confidence)
    np.minimum(confidence, 1, out=confidence)
    confidence *= confidence * (3 - 2 * confidence)
    confidence = cv2.GaussianBlur(confidence, (0, 0), 0.8)
    mask = cv2.resize(confidence, starless.shape[1::-1])
    # Keep classification separate from light allocation. Multiplying the
    # excess by a sigmoid mask leaves a bright ring where confidence drops.
    # Retain the estimated noise-power fraction, not a fixed brightness offset.
    # A maximum over RGB and two scales also selects positive noise peaks.
    # Require stronger evidence than one sigma before allocating light.
    level = np.maximum(fine.max(axis=2), medium.max(axis=2))
    pedestal = max(1.8 * noise, 0.0004, 0.3 * np.percentile(level, 25))
    np.maximum(level, pedestal, out=level)
    np.divide(pedestal, level, out=level)
    np.square(level, out=level)
    return background, np.minimum(mask, 1, out=mask), level


def decompose(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Split normalized HWC float32 RGB into additive layers and soft class masks.

    Assumes compact, roughly round stars and a slowly varying sky visible in
    much of the field. The masks partition confidence, not brightness. Both
    signs of diffuse contrast count as nebula candidates; pure absorption stays
    in the sky residual because the RGB layers cannot carry negative light.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size or rgb.dtype != np.float32:
        raise ValueError("expected nonempty HWC float32 RGB")
    luma = cv2.transform(rgb, np.array([LUMA], dtype=np.float32))
    star_mask = _star_mask(luma)
    cleaned, cores = remove_optics(rgb, luma)
    del luma
    # Interpolate cores only after subtracting the extended PSF, so the
    # compact and extended layers never claim the same light.
    stars = _compact_excess(rgb if cleaned is None else cleaned, star_mask)
    if cleaned is not None:
        np.subtract(rgb, cleaned, out=cleaned)
        stars += cleaned
        np.minimum(stars, rgb, out=stars)
        extended = cleaned.max(axis=2)
        del cleaned
        extended *= 5
        np.maximum(star_mask, extended, out=star_mask)
        np.minimum(star_mask, 1, out=star_mask)
        del extended
    sky = rgb - stars
    restore_cores(sky, rgb, stars, star_mask, cores)
    background, nebula_mask, retained = _diffuse(sky)
    nebula = cv2.resize(background, star_mask.shape[::-1])
    np.subtract(sky, nebula, out=nebula)
    np.maximum(nebula, 0, out=nebula)
    # Apply one fraction across RGB to preserve colour. The compact-source
    # stage already removed stars; isolated noise should remain in the sky.
    fraction = cv2.resize(retained, star_mask.shape[::-1])
    np.subtract(1, fraction, out=fraction)
    np.clip(fraction, 0, 1, out=fraction)
    nebula *= fraction[..., None]
    del fraction
    sky -= nebula
    sky_mask = 1 - star_mask
    nebula_mask *= sky_mask
    sky_mask -= nebula_mask
    return dict(stars=stars, nebula=nebula, sky=sky,
                star_mask=star_mask, nebula_mask=nebula_mask, sky_mask=sky_mask)
