import os
from pathlib import Path

import astroalign
import cv2
import numpy as np
from astropy.io import fits

PREPROCESSING = "rgb-black-p0.5_luma-white-p99.9_asinh18_v1"
LUMA = (0.2126, 0.7152, 0.0722)


def read_linear(path: Path) -> np.ndarray:
    data = fits.getdata(path).astype(np.float32, copy=False)
    if data.ndim == 2:
        return np.repeat(data[..., None], 3, axis=2)
    if data.ndim == 3 and data.shape[0] == 3:
        return np.ascontiguousarray(np.moveaxis(data, 0, -1))
    raise ValueError(f"{path}: expected a mono FITS image or an RGB FITS cube with shape (3, H, W)")


def read_cv(path: Path, flags: int = cv2.IMREAD_UNCHANGED):
    # Windows OpenCV builds may pass UTF-8 filenames to a narrow C runtime.
    if os.name == "nt" and not str(path).isascii():
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, flags) if data.size else None
    return cv2.imread(str(path), flags)


def write_cv(path: Path, image: np.ndarray, params=()):
    if os.name == "nt" and not str(path).isascii():
        ok, encoded = cv2.imencode(path.suffix, image, params)
        if ok:
            encoded.tofile(path)
            return
    elif cv2.imwrite(str(path), image, params):
        return
    raise OSError(f"could not write {path}")


def read_finished(path: Path) -> np.ndarray:
    data = read_cv(path)
    if data is None or data.ndim != 3 or data.shape[2] != 3 or data.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"{path}: expected a three-channel 8/16-bit RGB image in sRGB color space")
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB).astype(np.float32) / np.iinfo(data.dtype).max


def write_finished(path: Path, rgb: np.ndarray) -> None:
    if path.suffix.lower() not in {".png", ".tif", ".tiff"}:
        raise ValueError("output must be a lossless .png, .tif or .tiff")
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = np.rint(np.clip(rgb[..., ::-1], 0, 1) * 65535).astype(np.uint16)
    write_cv(path, bgr)


def downsize(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max_side is None or max(h, w) <= max_side:
        return img
    s = max_side / max(h, w)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def _gray(image: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
    return cv2.transform(clean, np.array([LUMA], dtype=np.float32)) if clean.ndim == 3 else clean


def _fit_scale(source_shape: tuple, small_shape: tuple) -> np.ndarray:
    sy, sx = (b / a for a, b in zip(source_shape[:2], small_shape[:2]))
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


def star_transform(source: np.ndarray, reference: np.ndarray, *, allow_mirror: bool = False) -> np.ndarray:
    src = downsize(_gray(source), 1600)
    dst = downsize(_gray(reference), 1600)
    src_scale, dst_scale = _fit_scale(source.shape, src.shape), _fit_scale(reference.shape, dst.shape)
    transforms = [(src, np.eye(3))]
    if allow_mirror:
        transforms.append((np.ascontiguousarray(src[:, ::-1]), np.array([[-1, 0, src.shape[1] - 1], [0, 1, 0], [0, 0, 1]])))
    for candidate, mirror in transforms:
        try:
            transform, (source_stars, target_stars) = astroalign.find_transform(candidate, dst, max_control_points=60)
        except (ValueError, astroalign.MaxIterError):
            continue
        if len(source_stars) >= 6 and np.median(np.linalg.norm(transform(source_stars) - target_stars, axis=1)) < 1.5:
            matrix = np.linalg.solve(dst_scale, transform.params @ mirror @ src_scale)
            return matrix[:2]
    raise ValueError("star registration failed: no transform with at least six consistent star matches; supply an aligned pair if needed")


def warp_to(image: np.ndarray, matrix: np.ndarray, shape: tuple) -> np.ndarray:
    return cv2.warpAffine(image, matrix, (shape[1], shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(float("nan"),) * 3)


def preprocess(linear: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """HWC float32: first three channels compress linear RGB; last three are baseline sRGB."""
    valid = np.isfinite(linear).all(axis=2)
    stride = max(1, int(np.sqrt(valid.size / 262144)))
    sample = linear[::stride, ::stride][valid[::stride, ::stride]]
    if sample.size == 0:
        raise ValueError("source has no valid pixels for estimating the stretch")
    black = np.percentile(sample, 0.5, axis=0).astype(np.float32)
    white = float(np.percentile(np.maximum(sample - black, 0) @ np.asarray(LUMA, dtype=np.float32), 99.9))
    if white <= 0:
        raise ValueError("source has no usable dynamic range")
    inputs = np.empty((*linear.shape[:2], 6), dtype=np.float32)
    normalized = inputs[..., :3]
    np.subtract(linear, black, out=normalized)
    np.divide(normalized, white, out=normalized)
    np.clip(normalized, 0, 4, out=normalized)
    normalized[~valid] = 0
    luminance = cv2.transform(normalized, np.array([LUMA], dtype=np.float32))
    gain = np.arcsinh(18 * luminance) / (np.maximum(luminance, 1e-8) * np.arcsinh(18))
    baseline = inputs[..., 3:]
    np.multiply(normalized, gain[..., None], out=baseline)
    np.clip(baseline, 0, 1, out=baseline)
    baseline[:] = np.where(baseline <= 0.0031308, 12.92 * baseline, 1.055 * baseline ** (1 / 2.4) - 0.055)
    np.log1p(normalized, out=normalized)
    normalized /= np.log(5)
    return inputs, valid
