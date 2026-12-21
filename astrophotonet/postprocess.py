import cv2
import numpy as np

from .images import LUMA

POSTPROCESSING = "compact-source-protection_valid-edge-feather_v2"


def protect_compact_sources(result: np.ndarray, baseline: np.ndarray, valid: np.ndarray) -> None:
    """Restore suppressed compact detail without replacing the learned background."""
    luminance = cv2.transform(baseline, np.array([LUMA], dtype=np.float32))
    detail = cv2.GaussianBlur(luminance, (0, 0), 1.0)
    detail -= cv2.GaussianBlur(luminance, (0, 0), 4.0)
    footprint = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    supported = cv2.erode(valid.view(np.uint8), footprint).view(np.bool_)
    stride = max(1, int(np.sqrt(valid.size / 262144)))
    sample = detail[::stride, ::stride][supported[::stride, ::stride]]
    if not sample.size:
        return
    center = np.median(sample)
    sigma = max(float(1.4826 * np.median(np.abs(sample - center))), np.finfo(np.float32).eps)
    local_max = cv2.dilate(detail, np.ones((5, 5), dtype=np.uint8))
    peaks = (detail == local_max) & supported
    threshold = 1.5 * sigma
    strength = detail
    strength -= max(0.0, float(center)) + threshold
    strength /= threshold
    np.clip(strength, 0, 1, out=strength)
    strength[~peaks] = 0
    strength = cv2.dilate(strength, footprint)
    strength = cv2.GaussianBlur(strength, (0, 0), 1.25)
    for channel in range(result.shape[2]):
        out = result[..., channel]
        residual = out - baseline[..., channel]
        correction = cv2.GaussianBlur(residual, (0, 0), 6.0)
        correction -= residual
        np.maximum(correction, 0, out=correction)
        correction *= strength
        # The detail add-back has a shoulder too; do not recreate white clips after the network.
        at_shoulder = correction > 0.75 * (1 - out)
        room = 1 - out[at_shoulder]
        tail = correction[at_shoulder] - 0.75 * room
        span = 0.25 * room
        correction[at_shoulder] = 0.75 * room + tail * span / np.maximum(np.hypot(span, tail), 1e-6)
        out += correction


def coverage_feather(valid: np.ndarray) -> np.ndarray | None:
    """Feather inward from missing exterior data without extending or filling the footprint."""
    if valid.all():
        return None
    # Flood from outside the grid: isolated invalid interior pixels are masked, not feathered.
    labeled = np.pad(valid.view(np.uint8), 1)
    cv2.floodFill(labeled, None, (0, 0), 2, flags=4)
    coverage = (labeled[1:-1, 1:-1] != 2).astype(np.uint8)
    if coverage.all():
        return valid
    distance = cv2.distanceTransform(coverage, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    distance -= 1
    distance /= max(4, round(min(valid.shape) / 128))
    np.clip(distance, 0, 1, out=distance)
    # Smoothstep has zero slope both at the missing edge and where full coverage resumes.
    distance *= distance * (3 - 2 * distance)
    distance[~valid] = 0
    return distance
