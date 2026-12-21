"""Source-only background and noise estimates for stretched PNG frames."""
import numpy as np

from .images import LUMA

_LUMA = np.asarray(LUMA, dtype=np.float32)


def _samples(length):
    # Uniform cells, with at most 16 disjoint pixel pairs per axis per cell.
    # Sample native neighbours, not a thumbnail whose resampling changes the noise.
    cells = min(48, max((length + 95) // 96, min(6, length // 16)))
    pairs = min(16, length // (2 * cells))
    if not pairs:  # single-pixel axis
        return np.zeros((1, 1), dtype=np.intp)
    centers = (np.arange(cells * pairs) + 0.5) * length / (cells * pairs)
    right = np.rint(centers).astype(np.intp)
    return np.column_stack((right - 1, right)).reshape(cells, -1)


def _noise(luma, sky, clear):
    # The diagonal Haar detail cancels a ramp. Its four +/- 1/2 coefficients
    # have unit squared norm, so its Gaussian sigma is in input intensity units.
    def blocks(mask):
        return mask[::2, ::2] & mask[::2, 1::2] & mask[1::2, ::2] & mask[1::2, 1::2]

    use = blocks(sky)
    if np.count_nonzero(use) < 16:
        # Diffuse structure can hide all the sky without hiding the noise.
        use = blocks(clear)
        if np.count_nonzero(use) < 16:
            return np.nan
    diff = luma[:, ::2] - luma[:, 1::2]
    detail = (diff[::2] - diff[1::2])[use]
    return 0.5 * 1.4826 * np.median(np.abs(detail - np.median(detail)))


def _fit(grid):
    rows, cols = grid.shape[:2]
    cells = grid.reshape(-1, 5)
    rgb, confidence = cells[:, :3], cells[:, 3]
    keep = confidence > 0
    if not keep.any():
        return

    y, x = np.indices((rows, cols), dtype=np.float32).reshape(2, -1)
    x = (x + 0.5) * (2 / cols) - 1
    y = (y + 0.5) * (2 / rows) - 1
    basis = np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))
    for iteration in range(4):
        samples = rgb[keep]
        weight = np.sqrt(confidence[keep, None])
        # Don't extrapolate curvature (or even a slope) from a few cells or
        # a thin strip. Fall back to the median on underconstrained fields.
        for terms in (6, 3):
            if len(samples) < 3 * terms:
                continue
            design = basis[keep, :terms] * weight
            coeff, _, rank, _ = np.linalg.lstsq(design, samples * weight, rcond=0.04)
            if rank == terms:
                model = basis[:, :terms] @ coeff
                break
        else:
            model = np.median(samples, axis=0)
        if iteration == 3:
            break
        # Reject whole cells even for single-channel emission missed by the
        # masks. A one-code-value floor accommodates quantized smooth ramps.
        residual = (rgb - model)[keep]
        error = np.abs(residual - np.median(residual, axis=0)).max(axis=1)
        center = np.median(error)
        cutoff = center + max(1.0, 3.5 * 1.4826 * np.median(np.abs(error - center)))
        if error.max() <= cutoff:
            break
        keep[keep] = error <= cutoff
    rgb[:] = model
    confidence[~keep] = 0
    confidence *= min(1.0, len(samples) / 9)


def sky_grid(rgb: np.ndarray, priors: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Return float32 [background RGB, confidence, luma sigma] at uniform cell centers.

    Input is uint8/uint16 RGB and uint16 (sky, nebula, stars). Output intensity
    units are fractions of full scale. No usable sky gives zero RGB/confidence.
    """
    h, w = rgb.shape[:2]
    maximum = np.iinfo(rgb.dtype).max
    rows, cols = _samples(h), _samples(w)
    grid = np.zeros((len(rows), len(cols), 5), dtype=np.float32)
    for row, ys in zip(grid, rows):
        # Gather at most one row of cells at a time, including for BGR-backed views.
        index = (ys[None, :, None], cols[:, None, :])
        pixels = rgb[index]
        sky, nebula, stars = (mask[index] for mask in priors)
        luma = pixels @ _LUMA
        clear = (stars < 6554) & (luma > 0) & (pixels.max(axis=-1) < maximum)
        quiet = clear & (sky >= 39321) & (nebula < 19661)
        for j, cell in enumerate(row):
            use = quiet[j]
            count = np.count_nonzero(use)
            if count >= max(min(16, use.size), 0.1 * use.size):
                cell[:3] = np.median(pixels[j][use], axis=0, overwrite_input=True)
                cell[3] = sky[j][use].sum() / (65535 * use.size) * min(1.0, count / 64)
            cell[4] = _noise(luma[j], use, clear[j])

    _fit(grid)
    noise = grid[..., 4]
    valid = np.isfinite(noise)
    if not valid.all():
        noise[~valid] = np.median(noise[valid]) if valid.any() else 0
    grid[..., :3] /= maximum
    noise /= maximum
    return np.clip(grid, 0, 1, out=grid)
