"""Run native PNG predictors sequentially, publishing a self-contained comparison."""
import json
import re
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import psutil
import torch

from .denoise import load_denoiser, predict_png
from .evaluation import _check_holdout, _score
from .images import write_cv
from .joint import JOINT
from .masks import EXPERTS, load_masks, read_rgb
from .model import check_tile
from .png_data import png_field
from .quality import Diagnostics
from .star_metrics import StarReference
from .train_config import png_band
from .training import get_device
from .v6 import ARCHITECTURE, BASELINE, LEGACY, checkpoint_architecture
from .v7 import ARCHITECTURE as V7
from .v71 import ARCHITECTURE as V71


def _checkpoints(models, pairs):
    # Validate every split before opening the first frame, including inherited V4 fields.
    names = {'light', 'truth'}
    checkpoints = []
    for label, filename in models:
        if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,23}', label) or label.casefold() in names:
            raise ValueError(f'invalid or duplicate model label {label!r}; use 1-24 letters, digits, _ or - starting '
                             'with a letter or digit (light and truth are reserved)')
        names.add(label.casefold())
        path = Path(filename).resolve()
        state = torch.load(path, map_location='meta', weights_only=True)
        if isinstance(state, dict):
            state['architecture'] = checkpoint_architecture(state.get('architecture'))
        if not isinstance(state, dict) or (state.get('task'), state.get('architecture')) not in (
                ('joint', JOINT), ('v6', BASELINE), ('v6', LEGACY), ('v6', ARCHITECTURE),
                ('v7', V7), ('v7.1', V71)):
            raise ValueError(f'{path}: expected joint V4, native V6 or V7 inference weights')
        _check_holdout(state.get('settings'), pairs)
        if state['settings'].get('band_mode') != 'RGB':
            raise ValueError(f'{path}: comparison requires RGB weights')
        checkpoints.append(dict(label=label, checkpoint=str(path), task=state['task'], architecture=state['architecture']))
    return checkpoints


def _predict(checkpoint, pairs, source, device, tile, halo):
    # Release each model before measuring/encoding its image or loading another model.
    model = load_denoiser(Path(checkpoint['checkpoint']), device, task=checkpoint['task'])
    _check_holdout(model.png_settings, pairs)
    process = psutil.Process()
    rss = process.memory_info().rss
    peak_rss, gpu = rss, None
    done = threading.Event()

    def sample():
        nonlocal peak_rss, gpu
        peak_rss = max(peak_rss, process.memory_info().rss)
        if device.type == 'mps':
            gpu = max(gpu or 0, torch.mps.current_allocated_memory())

    def watch():
        while not done.wait(.01):
            sample()

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == 'mps':
        torch.mps.synchronize()
        sample()
    monitor = threading.Thread(target=watch)
    monitor.start()
    try:
        start = time.perf_counter()
        image = predict_png(model, source, device, tile, halo)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            gpu = torch.cuda.max_memory_allocated(device)
        elif device.type == 'mps':
            torch.mps.synchronize()
        elapsed = time.perf_counter() - start
    finally:
        done.set()
        monitor.join()
    sample()
    return image, dict(seconds=elapsed, gpu_peak_bytes=gpu, rss_start_bytes=rss, rss_peak_bytes=peak_rss)


def _png(path, rgb):
    """Write original dimensions and score precisely the saved 16-bit pixels."""
    bgr = rgb[..., ::-1]
    if rgb.dtype.kind == 'f':
        if not (rgb.min() >= 0 and rgb.max() <= 1):
            raise ValueError('expected finite prediction in [0, 1]')
        # The inference buffer is no longer needed after quantization.
        np.multiply(bgr, 65535, out=bgr)
        np.rint(bgr, out=bgr)
        bgr = bgr.astype(np.uint16, order='C')
    elif rgb.dtype == np.uint8:
        bgr = np.multiply(bgr, 257, dtype=np.uint16)
    write_cv(path, bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return bgr[..., ::-1]


def _windows(stars):
    """Select identical crops for all models without inspecting any predictions."""
    h, w = stars.light.shape[:2]
    height, width = min(160, h), min(160, w)
    locations = {}

    def add(name, y, x):
        top = max(0, min(h - height, int(y) - height // 2))
        left = max(0, min(w - width, int(x) - width // 2))
        locations.setdefault((top, left), dict(name=name, top=top, left=left, height=height, width=width))

    for name, use in (('faint-stars', stars.faint), ('bright-stars', ~stars.faint)):
        idx = np.flatnonzero(use)
        if len(idx):
            best = idx[stars.profiles[idx, -1].argmax()]
            add(name, stars.y[best], stars.x[best])
    for name, mask in (('nebula', stars.priors[1]), ('sky', stars.priors[0])):
        small = cv2.resize(mask, (max(1, w // width), max(1, h // height)), interpolation=cv2.INTER_AREA)
        _, value, _, (x, y) = cv2.minMaxLoc(small)
        if value:
            add(name, (y + .5) * h / len(small), (x + .5) * w / small.shape[1])
    if not locations:
        add('center', h // 2, w // 2)
    return list(locations.values())


def _panel(windows, strips, label, image):
    for window, parts in zip(windows, strips):
        top, left, h, w = (window[k] for k in ('top', 'left', 'height', 'width'))
        crop = image[top:top+h, left:left+w]
        part = np.zeros((2*h + 26, max(240, 2*w), 3), np.uint16)
        x = (part.shape[1] - 2*w) // 2
        part[26:, x:x+2*w] = cv2.resize(crop, (2*w, 2*h), interpolation=cv2.INTER_NEAREST)
        font = cv2.FONT_HERSHEY_SIMPLEX
        size = cv2.getTextSize(label, font, .55, 1)[0][0]
        cv2.putText(part, label, (6, 19), font, .55 * min(1, (part.shape[1] - 12) / size), (65535,)*3)
        parts.append(part)


def _field(root, number, pair, pairs, checkpoints, device, tile, halo):
    path = root / f'field-{number:03}'
    path.mkdir()
    source = pair / 'light.png'
    truth, light = read_rgb(pair / 'truth.png'), read_rgb(source)
    if truth.shape != light.shape:
        raise ValueError(f'{pair}: light and truth shapes differ')
    masks = load_masks(source, rgb=light)
    priors = tuple(masks[key] for key in EXPERTS)
    light = _png(path / 'light.png', light)
    stars = StarReference(light, priors)
    windows = _windows(stars)
    strips = [[] for _ in windows]
    results = {}

    def record(label, name, image, runtime=None):
        _panel(windows, strips, label, image)
        results[label] = dict(png=f'{path.name}/{name}', runtime=runtime,
                              metrics=_score(image, truth, Diagnostics(priors)), stars_vs_light=stars.measure(image))

    _panel(windows, strips, 'truth', _png(path / 'truth.png', truth))
    record('light', 'light.png', light)
    for checkpoint in checkpoints:
        label = checkpoint['label']
        image, runtime = _predict(checkpoint, pairs, source, device, tile, halo)
        name = f'model-{label}.png'
        image = _png(path / name, image)
        record(label, name, image, runtime)
        del image
    for window, parts in zip(windows, strips):
        window['png'] = f"{path.name}/zoom-{window['name']}.png"
        write_cv(root / window['png'], np.concatenate(parts, axis=1)[..., ::-1])
    return dict(pair=str(pair), field=png_field(pair), width=light.shape[1], height=light.shape[0],
                truth_png=f'{path.name}/truth.png', results=results, zooms=windows)


def _markdown(report):
    lines = ['# Held-out RGB comparison', '',
             f"Device: `{report['device']}` · tile {report['tile']} · halo {report['halo']} · natural controls", '']
    for model in report['models']:
        lines.append(f"- **{model['label']}**: `{model['checkpoint']}` ({model['architecture']})")
    lines += ['', 'MAE, PSNR, luminance MS-SSIM and gradients compare saved pixels to truth. PSNR ∞ means identical. '
              'Clipping counts RGB channel endpoints. Missing samples are —, not zeros.', '',
              'Stars: isolated unsaturated light peaks, matched within 2 px. Faint = peak excess < 0.10. '
              'FWHM is moment-equivalent; color is background-subtracted RGB fraction error. '
              'Halo / dark rings: new median excess / deficit at 3–7 px relative to 9 px, above max(0.01, 2σ).', '',
              'Fixed light masks: sky noise = diagonal Haar RMS; cast = smoothed RGB range. '
              'Faint nebula = normalized 5–17 px structure agreement on weak truth detail (1 is exact). '
              'Jump and band counts are coherent edge pixels on smooth truth (≥0.02 steps; ≥3 repeated steps '
              'in 97 px respectively). These are artifact warnings, not quality rankings.', '',
              'Timing includes PNG read and prediction, not model loading, scoring or output. '
              'Process RSS and MPS allocations sampled every 10 ms; CUDA uses peak tensor allocations.']
    for field in report['fields']:
        lines += ['', f"## {field['field']} · {field['width']} × {field['height']}", '',
                  f"`{field['pair']}` · [truth]({field['truth_png']})", '']
        for section, keys in (
                ('metrics', ('mae', 'psnr_db', 'ms_ssim', 'rgb_gradient_mae', 'hard_jump_edges', 'banding_edges')),
                ('metrics', ('background_noise_rms', 'background_rgb_spread', 'faint_nebula_structure',
                             'highlight_clip_fraction', 'shadow_clip_fraction', 'false_clip_fraction')),
                ('stars_vs_light', ('source_count', 'detected_count', 'matched', 'retention', 'faint_count',
                                    'faint_matched', 'faint_retention', 'centroid_offset_px', 'centroid_offset_p95_px')),
                ('stars_vs_light', ('source_fwhm_px', 'fwhm_px', 'fwhm_mae_px', 'ellipticity_mae', 'color_fraction_mae',
                                    'ring_samples', 'halo_count', 'dark_ring_count')),
                ('runtime', ('seconds', 'gpu_peak_bytes', 'rss_start_bytes', 'rss_peak_bytes'))):
            lines += ['| PNG | ' + ' | '.join(k.replace('_', ' ') for k in keys) + ' |', '|---|' + '---:|' * len(keys)]
            for label, result in field['results'].items():
                values = result[section]
                if values is None:
                    continue
                row = [f"[{label}]({result['png']})"]
                for key in keys:
                    value = values[key]
                    if value is None:
                        row.append('∞' if key == 'psnr_db' else '—')
                    else:
                        row.append(f'{value:.5g}' if isinstance(value, float) else str(value))
                lines.append('| ' + ' | '.join(row) + ' |')
            lines.append('')
        for z in field['zooms']:
            lines += [f"{z['name']} · 2× from ({z['left']}, {z['top']})", '', f"![{z['name']}]({z['png']})", '']
    return '\n'.join(lines)


def compare(args):
    check_tile(args.tile, args.halo)
    pairs = [path.resolve() for path in args.pairs]
    if any(png_band(pair) != 'RGB' for pair in pairs):
        raise ValueError('compare-png requires RGB pairs')
    checkpoints = _checkpoints(args.model, pairs)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f'comparison output already exists: {output}')
    device = get_device(args.device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / 'comparison'
        root.mkdir()
        fields = [_field(root, i, pair, pairs, checkpoints, device, args.tile, args.halo)
                  for i, pair in enumerate(pairs, 1)]
        report = dict(device=str(device), tile=args.tile, halo=args.halo, models=checkpoints, fields=fields)
        (root / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        (root / 'report.md').write_text(_markdown(report), encoding='utf-8')
        root.rename(output)
    print(output / 'report.md')
