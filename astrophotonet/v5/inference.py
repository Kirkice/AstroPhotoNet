import numpy as np
import torch
from torch.nn import functional as F

from ..model import check_tile
from ..png_data import SceneInputs, frame_box, frame_thumbnail
from . import PRESETS


@torch.inference_mode()
def predict(model, path, rgb, device, tile, halo, knobs=None):
    check_tile(tile, halo)
    if tile % 16 or halo % 16:
        raise ValueError('V5 tile and halo must be multiples of 16')
    values = PRESETS['natural'] if knobs is None else knobs
    if len(values) != 6 or not all(0 <= v <= 1 for v in values):
        raise ValueError('V5 expects six strengths in [0, 1]')
    if not values[0]:
        return np.divide(rgb, np.iinfo(rgb.dtype).max, dtype=np.float32)
    strengths = torch.tensor(values, device=device, dtype=torch.float32).view(1, 6, 1, 1)
    inputs = SceneInputs(path, rgb, v5=True)
    context = model.encode(frame_thumbnail(rgb)[None].to(device))
    h, w = rgb.shape[:2]
    output = np.empty(rgb.shape, np.float32)
    # Anchor strided convolutions and low-resolution experts to the frame, not the ROI.
    core = tile - 2 * halo
    for y in range(0, h, core):
        for x in range(0, w, core):
            top, left = max(y - halo, 0), max(x - halo, 0)
            patch = rgb[top:y+core+halo, left:x+core+halo]
            ph, pw = patch.shape[:2]
            features = torch.from_numpy(inputs.crop(patch, top, left)).permute(2, 0, 1)[None].to(device)
            if ph % 16 or pw % 16:
                features = F.pad(features, (0, -pw % 16, 0, -ph % 16), mode='replicate')
            box = frame_box(rgb, top, left, *features.shape[-2:])[None].to(device)
            image, _ = model(features, context, box, strengths)
            sy, sx = y - top, x - left
            height, width = min(core, h - y), min(core, w - x)
            output[y:y+height, x:x+width] = image[0, :, sy:sy+height, sx:sx+width].permute(1, 2, 0).cpu().numpy()
    return output
