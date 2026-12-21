"""Encode one field once and stitch linear predictions before applying the ISP."""
from functools import partial

import numpy as np
import torch

from ..joint import _project_stripes
from ..model import check_tile, predict_tiled
from ..png_data import SceneInputs, frame_box, frame_thumbnail, tone_thumbnail
from .detail import contrast_delta


@torch.inference_mode()
def predict(model, path, rgb, device, tile, halo, values, *, trace=None):
    check_tile(tile, halo)
    knobs = model.resolve_knobs(values)
    maximum = np.iinfo(rgb.dtype).max
    if not knobs.overall:
        return np.divide(rgb, maximum, dtype=np.float32, order='C')
    inputs = SceneInputs(path, rgb, v6=True)
    context = model.encode(frame_thumbnail(rgb)[None].to(device), tone_thumbnail(rgb)[None].to(device), knobs)
    local = partial(model.correction, context=context, knobs=knobs)
    tile_box = None if 'spatial' in model.disabled else partial(frame_box, rgb)
    delta = predict_tiled(local, rgb, device, tile, halo, prepare_tile=inputs.crop, tile_box=tile_box)
    del inputs
    if trace is not None:
        trace.raw(delta)
    contrast = None
    if 'contrast' not in model.disabled and knobs.contrast:
        unit = np.divide(rgb, maximum, dtype=np.float32, order='C')
        gains = torch.from_numpy(delta[..., 4:8]).permute(2, 0, 1)[None]
        contrast = contrast_delta(torch.from_numpy(unit).permute(2, 0, 1)[None], gains)
        del unit
    result = np.empty(rgb.shape, np.float32)
    stars = torch.from_numpy(delta[..., 8:]).permute(2, 0, 1)[None]
    for rows, source, correction in _project_stripes(rgb, delta[..., :4], device, knobs.denoise, trace=trace):
        local_contrast = None if contrast is None else contrast[:, :, rows].to(device)
        mapped = model.map_rgb(source, context)
        stellar = stars[:, :, rows].to(device)
        rendered = model.finish(source, mapped, correction, stellar, local_contrast, knobs)
        if trace is not None:
            trace.render(rows, source, context, mapped, correction, local_contrast, stellar)
        result[rows] = rendered[0].permute(1, 2, 0).cpu().numpy()
    return result
