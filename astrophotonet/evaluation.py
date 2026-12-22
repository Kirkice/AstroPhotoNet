"""Deterministic full-frame evaluation against paired, held-out PNGs."""
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .denoise import load_denoiser, predict_png
from .images import LUMA
from .masks import read_rgb
from .model import check_tile
from .png_data import png_field
from .train_config import png_band
from .training import get_device
from .v5 import ARCHITECTURE as V5


def _check_holdout(settings: dict | None, pairs: list[Path]) -> None:
    if not pairs or len(set(pairs)) != len(pairs):
        raise ValueError('expected distinct held-out PNG pair directories')
    fields = {png_field(path) for path in pairs}
    for split in ('train', 'val'):
        for key in (split, 'ancestor_' + split):
            paths = settings.get(key, [] if key != split else None) if isinstance(settings, dict) else None
            if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
                raise ValueError(f'cannot verify held-out fields: missing or invalid checkpoint settings.{key}')
            # A checkpoint trained on Windows can be evaluated on a POSIX machine.
            overlap = fields & {png_field(Path(p.replace('\\', '/'))) for p in paths}
            if overlap:
                raise ValueError(f'sky-field leakage between {key} and test: {", ".join(sorted(overlap))}')


def _unit(rgb: np.ndarray) -> np.ndarray:
    if rgb.dtype.kind == 'f':
        return rgb
    return np.divide(rgb, np.iinfo(rgb.dtype).max, dtype=np.float32, order='C')


def _contrast(y: np.ndarray) -> np.ndarray:
    return y - cv2.blur(y, (7, 7), borderType=cv2.BORDER_REPLICATE)


def _score(image: np.ndarray, truth: np.ndarray, diagnostics=None) -> dict:
    """Score RGB in strips with context for reference peaks and optional multi-scale diagnostics."""
    if image.shape != truth.shape:
        raise ValueError(f'image shape {image.shape} differs from truth.png {truth.shape}')
    if image.dtype.kind == 'f' and not (image.min() >= 0 and image.max() <= 1):
        raise ValueError('expected finite prediction in [0, 1]')
    h, w = truth.shape[:2]
    absolute = squared = star_error = 0.0
    peaks = clipped = highlights = shadows = 0
    margin = diagnostics.margin if diagnostics else 3
    luma = np.asarray([LUMA], dtype=np.float32)
    blocks = []
    for top in range(0, h, 256):
        bottom = min(top + 256, h)
        start = max(0, top - margin)
        region = slice(start, bottom + margin)
        core = slice(top - start, bottom - start)
        ref = _unit(truth[region])
        rgb = _unit(image[region])
        diff = rgb - ref
        absolute += cv2.norm(diff[core], cv2.NORM_L1)
        squared += cv2.norm(diff[core], cv2.NORM_L2SQR)
        # Measure endpoints after the same 16-bit rounding as the saved prediction.
        half_step = 0.5 / 65535
        dark, bright = rgb[core] <= half_step, rgb[core] > 1 - half_step
        shadows += np.count_nonzero(dark)
        highlights += np.count_nonzero(bright)
        clipped += np.count_nonzero(dark & (ref[core] > 0))
        clipped += np.count_nonzero(bright & (ref[core] < 1))

        # Use the same reference peak criterion for both images, even for erased stars.
        y = cv2.transform(ref, luma)
        if diagnostics:
            diagnostics.update(rgb, cv2.transform(rgb, luma), y, region, core)
        mask = (y[core] == cv2.dilate(y, None)[core]) & (_contrast(y)[core] > 0.04)
        peaks += np.count_nonzero(mask)
        if mask.any():
            star_error += np.abs(_contrast(cv2.transform(diff, luma))[core][mask]).sum(dtype=np.float64)

        # Area averaging keeps partial edge blocks, including the final strip.
        size = ((w + 15) // 16, (bottom - top + 15) // 16)
        blocks.append(cv2.resize(diff[core], size, interpolation=cv2.INTER_AREA))

    coarse = np.concatenate(blocks)
    edges = sum(coarse.size - coarse.shape[1 - axis] * 3 for axis in (0, 1))
    gradient = sum(np.abs(np.diff(coarse, axis=axis)).sum(dtype=np.float64) for axis in (0, 1))
    return dict(mae=absolute / truth.size,
                psnr_db=10 * math.log10(truth.size / squared) if squared else None,
                low_frequency_rgb_mae=np.abs(coarse).mean(dtype=np.float64),
                rgb_gradient_mae=gradient / edges if edges else None,
                false_clip_fraction=clipped / truth.size,
                highlight_clip_fraction=highlights / truth.size, shadow_clip_fraction=shadows / truth.size,
                star_peak_pixels=int(peaks), star_contrast_mae=star_error / peaks if peaks else None,
                **(diagnostics.result() if diagnostics else {}))


def _compare(path, model, device, tile, halo):
    source = path / 'light.png'
    truth = read_rgb(path / 'truth.png')
    light = read_rgb(source)
    baseline = _score(light, truth)
    image = predict_png(model, source, device, tile, halo)
    result = dict(field=png_field(path), pair=str(path), height=truth.shape[0], width=truth.shape[1],
                  baseline=baseline, predicted=_score(image, truth))
    if model.architecture == V5:
        from .v5.metrics import star_metrics
        result['stars_vs_light'] = star_metrics(source, light, image)
    return result


def evaluate(args) -> None:
    if args.task not in ('full', 'joint', 'v5', 'v6', 'v7', 'v7.1', 'v7.2'):
        raise ValueError('evaluation requires a supported full-frame RGB denoiser')
    check_tile(args.tile, args.halo)
    pairs = [p.resolve() for p in args.pairs]
    output = args.output.resolve()
    if output == args.checkpoint.resolve() or any(output == (p / name).resolve()
                                                  for p in pairs for name in ('light.png', 'truth.png')):
        raise ValueError('evaluation output cannot overwrite the checkpoint or input PNGs')
    device = get_device(args.device)
    model = load_denoiser(args.checkpoint, device, task=args.task)
    _check_holdout(model.png_settings, pairs)
    if args.task != 'full':
        for path in pairs:
            band = png_band(path)
            if band != model.band_mode:
                raise ValueError(f'{path}: test band {band} differs from checkpoint band {model.band_mode}')
    fields = [_compare(p, model, device, args.tile, args.halo) for p in pairs]
    report = dict(checkpoint=str(args.checkpoint.resolve()), task=args.task, tile=args.tile, halo=args.halo,
                  fields=fields)
    text = json.dumps(report, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + '\n', encoding='utf-8')
    print(text)
