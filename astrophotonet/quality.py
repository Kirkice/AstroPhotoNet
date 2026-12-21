"""Full-resolution diagnostics using fixed light masks and an aligned truth frame."""
import math

import cv2
import numpy as np


_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _pool(y):
    h, w = y.shape
    if h % 2 or w % 2:
        y = cv2.copyMakeBorder(y, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
    return cv2.resize(y, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)


def _similarity(a, b, core, last):
    # V6's 7x7 contrast-structure term, with luminance at the coarsest level.
    # Variance of the difference avoids cancellation for nearly identical images.
    def mean(x):
        return cv2.blur(x, (7, 7))[core]

    ma, mb = mean(a), mean(b)
    variance = np.maximum(mean(a*a) - ma*ma, 0) + np.maximum(mean(b*b) - mb*mb, 0)
    residual = np.maximum(mean(np.square(a - b)) - np.square(ma - mb), 0)
    score = 1 - residual / (variance + 0.03**2)
    if last:
        score *= (2 * ma * mb + 0.01**2) / (ma*ma + mb*mb + 0.01**2)
    return score.sum(dtype=np.float64), score.size


def _edge_masks(y, truth, axis):
    """Return oriented hard jumps and repeated staircase edges on smooth truth."""
    slope = np.diff(y, axis=axis)
    reference = np.abs(np.diff(truth, axis=axis))
    if axis == 0:  # columns are now normal to the edge, rows along it
        slope, reference = slope.T, reference.T
    step = np.abs(slope)
    shoulders = cv2.boxFilter(step, -1, (3, 1), normalize=False, borderType=cv2.BORDER_REPLICATE) - step
    candidate = (reference < .01) & (step > 2 * reference + .001) & (step > 1.5 * shoulders + .003)
    # Require a consistent sign along at least five pixels. Allow the edge
    # to move by one pixel so modestly slanted contours still register.
    def coherent(mask):
        nearby = cv2.dilate(mask.view(np.uint8), np.ones((1, 3), np.uint8))
        return cv2.boxFilter(nearby, -1, (1, 7), normalize=False, borderType=cv2.BORDER_CONSTANT) >= 5

    edges = candidate & (coherent(candidate & (slope > 0)) | coherent(candidate & (slope < 0)))
    repeated = cv2.boxFilter(edges.view(np.uint8), -1, (97, 1), normalize=False,
                             borderType=cv2.BORDER_CONSTANT) >= 3
    return edges & (step >= .02), edges & repeated


def _transitions(y, truth, core, axis):
    if y.shape[axis] < 2:
        return 0, 0
    keep = (slice(None), core) if axis == 0 else (core, slice(None))
    hard, bands = _edge_masks(y, truth, axis)
    return np.count_nonzero(hard[keep]), np.count_nonzero(bands[keep])


class Diagnostics:
    # Aligned to 2**4; covers the MS-SSIM window and the step detector's 48 px radius.
    margin = 64

    def __init__(self, priors):
        self.sky, self.nebula, self.stars = priors
        self.weights = _WEIGHTS[:min(self.sky.shape).bit_length()]
        self.similarity = np.zeros((len(self.weights), 2), np.float64)
        self.hard = self.bands = self.sky_count = self.noise_count = self.faint_count = 0
        self.noise = self.cast = self.cross = self.energy = 0.

    def update(self, rgb, y, truth, region, core):
        for axis in (0, 1):
            hard, bands = _transitions(y, truth, core, axis)
            self.hard += hard
            self.bands += bands
        sky = (self.sky[region] >= 39321) & (self.nebula[region] < 19661) & (self.stars[region] < 6554)
        self.sky_count += np.count_nonzero(sky[core])
        smooth = cv2.blur(rgb, (9, 9))[core][sky[core]]
        self.cast += np.ptp(smooth, axis=1).sum(dtype=np.float64)
        # Unit-norm diagonal Haar details cancel local ramps. Require sky at all four corners.
        use = (sky[:-1, :-1] & sky[:-1, 1:] & sky[1:, :-1] & sky[1:, 1:])[core]
        dx = np.diff(y, axis=1)
        detail = np.diff(dx, axis=0)[core][use]
        self.noise += .25 * np.square(detail).sum(dtype=np.float64)
        self.noise_count += detail.size

        def structure(x):
            return cv2.blur(x, (5, 5))[core] - cv2.blur(x, (17, 17))[core]

        signal = structure(truth)
        clear = cv2.dilate(self.stars[region], np.ones((17, 17), np.uint8))[core] < 6554
        faint = clear & (self.nebula[region][core] >= 19661) & (abs(signal) >= .001) & (abs(signal) < .05)
        if faint.any():
            a, b = signal[faint], structure(y)[faint]
            self.faint_count += a.size
            self.cross += (a*b).sum(dtype=np.float64)
            self.energy += (a*a + b*b).sum(dtype=np.float64)

        for level in range(len(self.weights)):
            last = level + 1 == len(self.weights)
            self.similarity[level] += _similarity(y, truth, core, last)
            if not last:
                y, truth = _pool(y), _pool(truth)
                core = slice(core.start // 2, (core.stop + 1) // 2)

    def result(self):
        means = self.similarity[:, 0] / self.similarity[:, 1]
        score = np.prod(np.clip(means, 0, 1) ** (np.asarray(self.weights) / sum(self.weights)))
        return dict(ms_ssim=float(score), hard_jump_detected=bool(self.hard), hard_jump_edges=int(self.hard),
                    banding_detected=bool(self.bands), banding_edges=int(self.bands),
                    background_pixels=int(self.sky_count),
                    background_noise_rms=math.sqrt(self.noise / self.noise_count) if self.noise_count else None,
                    background_rgb_spread=self.cast / self.sky_count if self.sky_count else None,
                    faint_nebula_pixels=self.faint_count,
                    faint_nebula_structure=2 * self.cross / self.energy if self.energy else None)
