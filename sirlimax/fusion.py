"""Blend expert residuals in input RGB space. Every expert sees the same source."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .decomposition import decompose
from .denoise import load_denoiser
from .images import write_finished
from .masks import EXPERTS, load_masks, read_rgb
from .model import check_tile, predict_tiled


class Fusion(nn.Module):
    def __init__(self, models, strengths):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.strengths = strengths

    def forward(self, inputs):
        rgb = inputs[:, :3]
        result = rgb.clone()
        for i, (model, strength) in enumerate(zip(self.models, self.strengths), 3):
            mask = inputs[:, i:i + 1]
            pred = model(torch.cat((rgb, mask), dim=1))
            result.addcmul_(pred - rgb, mask, value=strength)
        return result.clamp_(0, 1)


def fuse_image(source: Path, output: Path, models: dict, strengths: dict, device: torch.device,
               tile: int = 512, halo: int = 96) -> None:
    check_tile(tile, halo)
    if output.resolve() in {source.resolve(), *(path.resolve() for path in models.values())}:
        raise ValueError('输出不能覆盖输入图像或模型')
    if (models.keys() - set(EXPERTS) or strengths.keys() - set(EXPERTS)
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in strengths.values())):
        raise ValueError('专家类型无效，或强度不在 0 到 1 之间')
    tasks = [task for task in EXPERTS if strengths.get(task, 0) > 0]
    if any(task not in models for task in tasks):
        raise ValueError('请为启用的专家选择模型')
    if not tasks:
        # Exact zero-strength bypass: no mask generation or model loading.
        raw = read_rgb(source)
        write_finished(output, np.divide(raw, np.iinfo(raw.dtype).max, dtype=np.float32))
        return
    experts = [load_denoiser(models[task], device, task=task) for task in tasks]
    model = Fusion(experts, [strengths[task] for task in tasks]).eval()
    raw = read_rgb(source)
    cached = load_masks(source, rgb=raw) if source.name == 'light.png' else None
    rgb = np.divide(raw, np.iinfo(raw.dtype).max, dtype=np.float32, order='C')
    del raw
    if cached is not None:
        masks = tuple(np.divide(cached[task], 65535, dtype=np.float32) for task in tasks)
        del cached
    else:
        layers = decompose(rgb)
        masks = tuple(layers['star_mask' if task == 'stars' else task + '_mask'] for task in tasks)
        del layers
    result = predict_tiled(model, rgb, device, tile, halo, masks=masks)
    write_finished(output, result)
