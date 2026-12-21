"""Trace the actual stitched natural V6 render, not a second patch predictor."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from ..denoise import load_denoiser
from ..images import LUMA, write_cv
from ..masks import load_masks, read_rgb
from ..model import check_tile
from ..quality import _edge_masks
from ..tone import apply_tone
from ..train_config import png_band
from ..training import get_device
from .inference import predict


def _array(x):
    return x[0].permute(1, 2, 0).cpu().numpy()


def _unit(image):
    return np.divide(image, np.iinfo(image.dtype).max, dtype=np.float32, order='C')


def _save(folder, name, image, *, signed=False, raw=False):
    if raw or signed:
        np.save(folder / (name + '.npy'), image, allow_pickle=False)
    # Preview encoding must never change the floating point trace used for metrics.
    pixels = np.empty(image.shape, np.uint16)
    for y in range(0, len(image), 256):
        part = image[y:y+256]
        scaled = part * (4. if signed else 1.)
        if signed:
            scaled += .5
        np.clip(scaled, 0, 1, out=scaled)
        np.rint(scaled * 65535, out=scaled)
        pixels[y:y+256] = scaled
    write_cv(folder / (name + '.png'), pixels[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return pixels


def _limits(mapped, change):
    # _render scales the proposal by 1/0.9 before bounded_residual. Its tail
    # derivative is (1 + (tail/span)^2)^(-3/2), including the outer lerp.
    room = torch.where(change >= 0, 1 - mapped, mapped)
    tail = change.abs() / .9 - .75 * room
    knee = tail > 0
    deep = tail >= (.25 * (10 ** (2/3) - 1) ** .5) * room
    return knee, knee & deep


class _Trace:
    def __init__(self, folder, shape):
        self.folder = folder
        self.images = {k: np.empty(shape, np.float32) for k in
                       ('tone', 'grade', 'low', 'high', 'projected', 'wavelet', 'prelimit')}
        self.flags = np.empty(shape, np.uint8)

    def raw(self, delta):
        _save(self.folder, 'raw_rgb', delta[..., :3], signed=True)

    def projection(self, tone, high, gain, core):
        # Exclude overlapping stripe context from all statistics.
        self.low, self.high, self.gain = (v[:, :, core] for v in (tone, high, gain))

    def render(self, rows, source, context, mapped, correction, contrast, stellar):
        change = correction if contrast is None else correction + contrast
        change = change + stellar
        knee, deep = _limits(mapped, change)
        masks = ((self.gain.abs() >= .95).byte() + 2 * knee.byte() + 4 * deep.byte()
                 + 8 * (knee & (change < 0)).byte())
        self.flags[rows] = _array(masks)
        for name, tensor in [('tone', apply_tone(source, context[2])), ('grade', mapped),
                             ('low', self.low), ('high', self.high),
                             ('projected', mapped + (self.low + self.high)),
                             ('wavelet', mapped + correction), ('prelimit', mapped + change)]:
            self.images[name][rows] = _array(tensor)
        del self.low, self.high, self.gain

    def rates(self, region):
        total = int(region.sum()) * 3
        values = self.flags if total == self.flags.size else self.flags[region]
        result = {'channels': total}
        for bit, name in [(1, 'tanh95'), (2, 'shoulder'), (4, 'deep'), (8, 'darkening_shoulder')]:
            n = int(np.count_nonzero(values & bit))
            result[name] = {'count': n, 'fraction': n / total if total else None}
        return result


def _jumps(rgb, ref):
    light = cv2.transform(rgb, np.array([LUMA], np.float32))
    flags = np.zeros(light.shape, np.uint8)
    bands = 0
    for axis in (0, 1):
        if light.shape[axis] < 2:
            continue
        hard, repeated = _edge_masks(light, ref, axis)
        bands += int(np.count_nonzero(repeated))
        if axis == 0:
            flags[:-1] |= hard.T.astype(np.uint8)
        else:
            flags[:, :-1] |= hard.astype(np.uint8) << 1
    return flags, bands


def _count(flags):
    return int(np.count_nonzero(flags) + np.count_nonzero(flags == 3))


def _touching(edges, mask):
    # Count an oriented edge once even if both endpoints hit the limiter.
    vertical = (edges[:-1] & 1) & (mask[:-1] | mask[1:])
    horizontal = (edges[:, :-1] >> 1) & (mask[:, :-1] | mask[:, 1:])
    return int(np.count_nonzero(vertical) + np.count_nonzero(horizontal))


def _gradient(image, truth):
    # Work a channel at a time. Keep even isoluminant colour discontinuities.
    result = np.zeros(image.shape[:2], np.float32)
    for axis in (0, 1):
        core = result[:-1] if axis == 0 else result[:, :-1]
        for channel in range(3):
            slope = np.diff(truth[..., channel], axis=axis)
            error = np.abs(np.diff(image[..., channel], axis=axis) - slope)
            error[np.abs(slope) >= .01] = 0
            np.maximum(core, error, out=core)
    return np.rint(np.minimum(result * (65535 / .02), 65535)).astype(np.uint16)


def _field(model, pair, folder, device, args):
    path = pair / 'light.png'
    light, truth = read_rgb(path), read_rgb(pair / 'truth.png')
    if light.shape != truth.shape:
        raise ValueError(f'{pair}: light/truth dimensions differ')
    folder.mkdir()
    trace = _Trace(folder, light.shape)
    final = predict(model, path, light, device, args.tile, args.halo, None, trace=trace)
    masks = load_masks(path, rgb=light)
    clear = masks['stars'] < 6554
    src, target = _unit(light), _unit(truth)
    del light, truth
    rates = {'all': trace.rates(np.ones_like(clear)),
             'nebula_nonstellar': trace.rates(clear & (masks['nebula'] >= 19661)),
             'dark_nonstellar': trace.rates(clear & (trace.images['grade'].max(2) < .1))}
    del masks, clear
    _save(folder, 'truth', target)
    for name in ('low', 'high'):
        _save(folder, name, trace.images.pop(name), signed=True)
    ref = cv2.transform(target, np.array([LUMA], np.float32))
    stages = {}
    previous = None
    for name in ('light', 'tone', 'grade', 'projected', 'wavelet', 'prelimit', 'postlimit', 'result'):
        if name == 'light':
            frame = src
        elif name == 'postlimit':
            frame = final
        elif name == 'result':
            frame = _unit(saved)
        else:
            frame = trace.images.pop(name)
        if name == 'postlimit':
            saved = _save(folder, 'result', frame)
        elif name != 'result':
            _save(folder, name, frame, raw=name in ('projected', 'wavelet', 'prelimit'))
        edges, bands = _jumps(frame, ref)
        if previous is None:
            original = previous = edges
        stages[name] = dict(hard=_count(edges), bands=bands, added=_count(edges & ~previous),
                            removed=_count(previous & ~edges), below_zero=int((frame < 0).sum()),
                            above_one=int((frame > 1).sum()), mae=cv2.norm(frame, target, cv2.NORM_L1) / frame.size)
        previous = edges
    added, kept, removed = edges & ~original, edges & original, original & ~edges
    overlap = {}
    for bit, name in [(1, 'tanh95'), (2, 'shoulder'), (4, 'deep')]:
        mask = (trace.flags & bit).any(2)
        overlap[name] = _touching(added, mask)
        write_cv(folder / (name + '.png'), mask.astype(np.uint8) * 255)
    labels = np.zeros(src.shape[:2], np.uint8)
    labels[removed != 0] = 1
    labels[kept != 0] = 2
    labels[added != 0] = 3
    palette = np.array([(0, 0, 0), (255, 0, 0), (0, 255, 255), (0, 0, 255)], np.uint8)
    write_cv(folder / 'jumps.png', palette[cv2.dilate(labels, np.ones((3, 3), np.uint8))])
    write_cv(folder / 'gradient.png', _gradient(frame, target))
    return dict(pair=str(pair.resolve()), folder=folder.name, height=len(src), width=src.shape[1],
                saturation=rates, stages=stages, added_touching=overlap,
                versus_light=dict(added=_count(added), retained=_count(kept), removed=_count(removed)))


def diagnose(args):
    check_tile(args.tile, args.halo)
    device = get_device(args.device)
    model = load_denoiser(args.checkpoint, device, 'v6')
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError(f'choose a new output directory: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(checkpoint=str(args.checkpoint.resolve()), device=str(device), tile=args.tile, halo=args.halo,
                  preset='natural', thresholds=dict(tanh95='abs(tanh(highpass(delta)/limit)) >= 0.95',
                  shoulder='abs(change)/0.9 > 0.75 * directional room', deep='residual derivative <= 0.1 in shoulder',
                  nebula_nonstellar='nebula >= 0.3 and stars < 0.1', dark_nonstellar='max(grade) < 0.1 and stars < 0.1'),
                  fields=[])
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        for i, pair in enumerate(args.pairs, 1):
            if png_band(pair) != model.band_mode:
                raise ValueError(f'{pair}: expected {model.band_mode}')
            field = _field(model, pair, root / f'field-{i:03}', device, args)
            report['fields'].append(field)
            print(pair, field['versus_light'], flush=True)
        (root / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        root.rename(output)
    print(output / 'report.json')
