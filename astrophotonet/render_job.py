"""Run one Studio render, reserving stdout for newline-delimited progress."""
import json
import sys
from functools import partial
from pathlib import Path

from .images import read_finished, write_cv, write_finished
from .superres import ITERATIONS, SCALES
from .tile_progress import report_tiles
from .training import get_device


def _emit(stage, message, done=0, total=1):
    print(json.dumps(dict(stage=stage, done=done, total=total, message=message)), flush=True)


def _restore(request, source, device, tile):
    from .denoise import load_denoiser, predict_png
    from .v6.controls import PRESETS

    task = request['task']
    model = load_denoiser(Path(request['checkpoint']), device, task)
    strengths = None
    if task == 'v7.2':
        model.siril_profile = request.get('siril_profile', 'balanced')
    if task in ('v6', 'v7', 'v7.1', 'v7.2'):
        controls = request.get('controls', {})
        strengths = PRESETS[request.get('preset', 'natural')]._replace(**controls)
        if model.legacy_details and 'protect' not in controls:
            strengths = strengths[:-1]  # Preserve the legacy eight-control contract.
    _emit('infer', 'Preparing image')
    with report_tiles(partial(_emit, 'infer', 'Restoring tiles')):
        return predict_png(model, source, device, tile, request.get('halo', 96), strengths=strengths)


def _render(directory):
    request = json.loads((directory / 'request.json').read_text(encoding='utf-8'))
    source = Path(request['source'])
    task = request['task']
    scale = request.get('scale', 1)
    quality = request.get('quality', 'pro')
    tile = request.get('tile', 512)
    if task not in ('joint', 'v6', 'v7', 'v7.1', 'v7.2', 'sr'):
        raise ValueError('Expected joint, v6, v7, v7.1, v7.2 or sr render task')
    if 'siril_profile' in request:
        from .v72 import PROFILES

        if task != 'v7.2' or request['siril_profile'] not in PROFILES:
            raise ValueError('Invalid ISP profile for render task')
    if scale not in SCALES or quality not in ITERATIONS or (task == 'sr' and scale == 1):
        raise ValueError('Unsupported AstroSR scale or quality')
    device = get_device(request.get('device', 'auto'))
    if task == 'sr':
        rgb = read_finished(source)
    else:
        rgb = _restore(request, source, device, tile)
        _emit('save', 'Saving restored image')
        write_finished(directory / 'restored.png', rgb)
    if scale != 1:
        from .superres.engine import upscale_bgr16

        # Use the original floating-point render, not its quantized PNG.
        _emit('sr', 'Analyzing image')
        with report_tiles(partial(_emit, 'sr', 'Reconstructing windows')):
            image = upscale_bgr16(rgb, scale, quality, device, tile=tile)
        write_cv(directory / 'upscale.png', image)


def main(directory: Path) -> int:
    _emit('load', 'Loading render inputs')
    try:
        _render(directory)
    except Exception as exc:
        # A failed worker still owes the dashboard a terminal JSON event.
        _emit('error', f'{type(exc).__name__}: {exc}')
        return 1
    _emit('done', 'Render complete', 1)
    return 0


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1])))
