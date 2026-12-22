"""Review V7.1 and bundled ISP renders before publishing selected RGB training pairs."""
import json
import shutil
from itertools import chain
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np

from .denoise import load_denoiser, predict_png
from .images import write_cv, write_finished
from .masks import read_rgb
from .model import check_tile
from .png_data import png_field
from .train_config import png_band
from .training import get_device
from .v72 import PROFILES, metrics, variants


_NAMES = ('v7.1', *PROFILES)


def add_arguments(parser) -> None:
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pairs', nargs='+', type=Path, help='RGB directories containing light.png')
    mode.add_argument('--select', type=Path, help='previous review directory, to publish explicit picks')
    parser.add_argument('--pick', action='append', metavar='ID=PROFILE',
                        help=f'repeat for each selected capture; profiles: {", ".join(_NAMES)}')
    parser.add_argument('--checkpoint', type=Path, help='V6.5 or V7.1 weights; required with --pairs')
    parser.add_argument('--output', type=Path, required=True, help='new review or training directory')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--tile', type=int, default=512)
    parser.add_argument('--halo', type=int, default=96)


def _local(root, path):
    resolved = path.resolve(strict=True)
    if resolved != path or not resolved.is_relative_to(root) or not path.is_file():
        raise ValueError(f'expected a regular file inside {root}: {path}')
    return path


def _save_report(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False, ensure_ascii=False)


def _review(directory, baseline):
    height, width = baseline.shape[:2]
    scale = min(1, 512 / max(height, width))
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    sheet = np.zeros((((len(_NAMES) + 1) // 2) * (h + 36), 1024, 3), np.uint8)
    ranking = []
    candidates = chain([('v7.1', baseline)], variants(baseline))
    for index, (name, rgb) in enumerate(candidates):
        if rgb.shape != baseline.shape:
            raise ValueError(f'{name}: render changed the frame dimensions')
        quality = metrics(baseline, rgb)
        ranking.append({'profile': name, **quality})
        write_finished(directory / f'{name}.png', rgb)
        x, y = (index % 2) * 512, (index // 2) * (h + 36)
        thumb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        left = x + (512 - w) // 2
        sheet[y:y+h, left:left+w] = cv2.convertScaleAbs(thumb[..., ::-1], alpha=255)
        cv2.putText(sheet, f"{name}   score {quality['score']:.4f}", (x + 12, y + h + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
        del rgb
    write_cv(directory / 'contact.png', sheet)
    ranking.sort(key=lambda row: row['score'], reverse=True)
    return {'recommended': ranking[0]['profile'], 'ranking': ranking}


def _generate(args):
    if not args.checkpoint or args.pick:
        raise ValueError('--pairs requires --checkpoint and does not accept --pick')
    check_tile(args.tile, args.halo)
    pairs = [pair.resolve(strict=True) for pair in args.pairs]
    if len(set(pairs)) != len(pairs):
        raise ValueError('expected distinct capture directories')
    for pair in pairs:
        if png_band(pair) != 'RGB':
            raise ValueError(f'{pair}: V7 requires RGB pairs')
        _local(pair, pair / 'light.png')
    device = get_device(args.device)
    model = load_denoiser(args.checkpoint, device, 'v7.1')
    args.output.mkdir(parents=True)
    captures = {}
    for index, pair in enumerate(pairs, 1):
        key = f'{index:04d}'
        directory = args.output / key
        directory.mkdir()
        # Freeze the exact source used for prediction, independent of subsequent edits.
        source = directory / 'light.png'
        shutil.copyfile(pair / 'light.png', source)
        review = _review(directory, predict_png(model, source, device, args.tile, args.halo))
        captures[key] = {'source': str(pair), 'field': png_field(pair), **review}
        print(f"{key} {pair}: recommended {review['recommended']} ({directory / 'contact.png'})")
    _save_report(args.output / 'review.json', {'checkpoint': str(args.checkpoint.resolve()), 'captures': captures})


def _publish(args):
    if not args.pick or args.checkpoint:
        raise ValueError('--select requires --pick ID=PROFILE and does not accept --checkpoint')
    root = args.select.resolve(strict=True)
    report = json.loads(_local(root, root / 'review.json').read_text(encoding='utf-8'))
    captures = report.get('captures') if isinstance(report, dict) else None
    if not isinstance(captures, dict):
        raise ValueError('invalid review.json: expected capture records')
    picks = {}
    for pick in args.pick:
        key, _, name = pick.partition('=')
        if not key.isascii() or not key.isdecimal() or key not in captures or name not in _NAMES:
            raise ValueError(f'unknown capture or profile: {pick}')
        if key in picks:
            raise ValueError(f'duplicate pick for capture {key}')
        record = captures[key]
        field = record.get('field') if isinstance(record, dict) else None
        # Never follow a source path from the report. Only a single field component
        # may cross into the new tree, including on Windows (drives, ADS, devices).
        if (not isinstance(field, str) or not field or field in {'.', '..'} or ':' in field
                or PureWindowsPath(field).name != field or PureWindowsPath(field).is_reserved()):
            raise ValueError(f'invalid field for capture {key}')
        relative = Path(key) / field / 'RGB'
        if png_field(args.output / relative) != field:
            raise ValueError(f'inconsistent field for capture {key}')
        light = _local(root, root / key / 'light.png')
        truth = _local(root, root / key / f'{name}.png')
        shape = read_rgb(light).shape
        image = read_rgb(truth)
        if image.shape != shape or image.dtype != np.uint16:
            raise ValueError(f'{truth}: expected a matching 16-bit RGB target')
        del image
        picks[key] = (name, relative, light, truth)
    args.output.mkdir(parents=True)
    selected = {}
    for key, (name, relative, light, truth) in picks.items():
        directory = args.output / relative
        directory.mkdir(parents=True)
        shutil.copyfile(light, directory / 'light.png')
        shutil.copyfile(truth, directory / 'truth.png')
        selected[key] = {'profile': name, 'pair': relative.as_posix()}
        print(directory)
    _save_report(args.output / 'selection.json', {'review': str(root), 'selected': selected})


def run(args) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.select is None:
        _generate(args)
    else:
        _publish(args)
