"""Source-only crop selection and separate regional supervision for V6."""
from bisect import bisect_right

import cv2
import numpy as np

from ..images import LUMA


class CropSampler:
    """Draw subject, dust/edge, sky, crowded or uniform crops in a 35:25:20:10:10 mix."""

    def __init__(self, coords, patch, priors, centers, evidence):
        sky, subject, stars = priors
        # A coherent, well-supported gradient is useful even on the bright
        # side of a dust lane. Evidence lives on the quarter-resolution grid.
        edges = evidence[..., 0] * evidence[..., 2]
        np.maximum(edges, evidence[..., 1], out=edges)
        scale = np.divide(edges.shape, sky.shape)
        starts = np.floor(coords * scale).astype(int)
        stops = np.ceil((coords + patch) * scale).astype(int)
        scores = np.empty((4, len(coords)), np.float32)
        # Prefer peak counts to area so one large halo doesn't win over a
        # crowded field. Fall back to area if no PSF center could be fitted.
        density = centers if cv2.countNonZero(centers) else stars
        for i, (y, x) in enumerate(coords):
            region = np.s_[y:y + patch, x:x + patch]
            y0, x0 = starts[i]
            y1, x1 = stops[i]
            scores[:, i] = (cv2.sumElems(subject[region])[0], cv2.mean(edges[y0:y1, x0:x1])[0],
                            cv2.sumElems(sky[region])[0], cv2.sumElems(density[region])[0])

        # Keep ties, but don't fill a sparse category with empty patches.
        self.pools = []
        for score in scores:
            if score.max() == score.min():
                self.pools.append(None)
            else:
                threshold = max(0.5 * score.max(), np.quantile(score, 0.75))
                self.pools.append(np.flatnonzero(score >= threshold))

    def __call__(self, position, rng):
        # Patches has already drawn a uniform position. Reuse it for the
        # random tenth and whenever this frame lacks a discriminating prior.
        group = bisect_right((35, 60, 80, 90), rng.integers(100))
        if group == len(self.pools) or self.pools[group] is None:
            return position
        pool = self.pools[group]
        return pool[rng.integers(len(pool))]


def structural_confidence(source, target, stars, size):
    """Local gradient correlation in frame coordinates, for supervision only."""
    # Exclude the same stellar neighborhoods from both images. Neither the
    # intensity, color nor width of a matched core should define alignment.
    cores = cv2.resize(stars, size, interpolation=cv2.INTER_AREA)
    support = cv2.dilate(cores, np.ones((5, 5), np.uint8)).astype(np.float32)
    support *= -4 / 65535
    support += 1
    np.maximum(support, 0, out=support)

    def gradients(rgb):
        light = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) @ np.asarray(LUMA, np.float32)
        light /= np.iinfo(rgb.dtype).max
        light = cv2.medianBlur(light, 3)
        dx = cv2.Sobel(light, cv2.CV_32F, 1, 0, scale=1 / 8)
        dy = cv2.Sobel(light, cv2.CV_32F, 0, 1, scale=1 / 8)
        dx *= support
        dy *= support
        return dx, dy

    a, b = gradients(source), gradients(target)

    def product(u, v):
        # The common floor gives matching flat sky full confidence, without
        # requiring the same exposure or contrast in textured regions.
        return cv2.GaussianBlur(u[0] * v[0] + u[1] * v[1], (0, 0), 3) + 0.002**2

    confidence = product(a, b)
    confidence /= np.sqrt(product(a, a) * product(b, b))
    return np.clip(confidence, 0, 1, out=confidence)
