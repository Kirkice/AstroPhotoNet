from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .images import PREPROCESSING
from .tile_progress import tile_callback

LEGACY_ARCHITECTURE = "residual-unet-6x3-v1"
ARCHITECTURE = "residual-unet-6x3-headroom-v2"
DENOISER = "residual-unet-rgb-denoise-v1"
EXPERT = "residual-unet-rgb-mask-v1"
PNG_PREPROCESSING = "rgb-unit-range-v1"


def bounded_residual(baseline: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Use the linear residual up to a smooth shoulder in each available direction."""
    positive = delta >= 0
    room = torch.where(positive, 1 - baseline, baseline)
    magnitude = torch.where(positive, delta, -delta)
    knee = 0.75 * room
    tail = (magnitude - knee).clamp_min(0)
    span = room - knee
    shoulder = tail * span * (span.square() + tail.square()).clamp_min(1e-12).rsqrt()
    change = magnitude - tail + shoulder
    return baseline + torch.where(positive, change, -change)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
                                    nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.layers(x))


class Up(nn.Module):
    def __init__(self, source: int, dest: int):
        super().__init__()
        self.mix = nn.Sequential(nn.Conv2d(source + dest, dest, 3, padding=1), ResidualBlock(dest))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.mix(torch.cat((x, skip), dim=1))


class ResidualUNet(nn.Module):
    def __init__(self, width: int = 32, architecture: str = ARCHITECTURE):
        super().__init__()
        self.architecture = architecture
        channels = [width * i for i in (1, 2, 3, 4)]
        channels_in = {DENOISER: 3, EXPERT: 4}.get(architecture, 6)
        self.stem = nn.Sequential(nn.Conv2d(channels_in, width, 3, padding=1), ResidualBlock(width))
        self.down = nn.ModuleList(nn.Sequential(nn.Conv2d(a, b, 2, stride=2), ResidualBlock(b)) for a, b in zip(channels, channels[1:]))
        self.up = nn.ModuleList(Up(b, a) for a, b in reversed(list(zip(channels, channels[1:]))))
        self.output = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.stem(inputs)
        skips = []
        for down in self.down:
            skips.append(x)
            x = down(x)
        for up, skip in zip(self.up, reversed(skips)):
            x = up(x, skip)
        baseline = inputs[:, :3] if self.architecture in (DENOISER, EXPERT) else inputs[:, 3:6]
        delta = self.output(x)
        if self.architecture == LEGACY_ARCHITECTURE:
            return baseline + delta
        return bounded_residual(baseline, delta)


class FinishedModel(nn.Module):
    def __init__(self, model: ResidualUNet):
        super().__init__()
        self.model = model

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        result = self.model(inputs)
        return result.clamp(0, 1) if self.model.architecture == LEGACY_ARCHITECTURE else result


def read_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] not in (ARCHITECTURE, LEGACY_ARCHITECTURE) or checkpoint["preprocessing"] != PREPROCESSING:
        raise ValueError("checkpoint architecture or preprocessing version does not match this runtime")
    return checkpoint


def load_model(path: Path, device: torch.device) -> FinishedModel:
    checkpoint = read_checkpoint(path)
    model = ResidualUNet(checkpoint["width"], checkpoint["architecture"])
    model.load_state_dict(checkpoint["weights"])
    return FinishedModel(model).to(device).eval()


def check_tile(tile: int, halo: int) -> None:
    if tile % 8 or halo % 8 or halo < 0 or tile <= 2 * halo:
        raise ValueError("tile and halo must be multiples of 8, with tile > 2 * halo >= 0")


@torch.inference_mode()
def predict_tiled(model: Callable[..., torch.Tensor], source: np.ndarray, device: torch.device, tile: int, halo: int,
                  *, masks: tuple[np.ndarray, ...] = (),
                  prepare_tile: Callable[[np.ndarray, int, int], np.ndarray] | None = None,
                  tile_box: Callable[[int, int, int, int], torch.Tensor] | None = None) -> np.ndarray:
    check_tile(tile, halo)
    h, w, _ = source.shape
    core = tile - 2 * halo
    progress = tile_callback.get()
    if progress is not None:
        total = len(range(0, h, core)) * len(range(0, w, core))
        done = 0
    for y in range(0, h, core):
        for x in range(0, w, core):
            sy, sx = max(0, y - halo), max(0, x - halo)
            ey, ex = min(h, y - halo + tile), min(w, x - halo + tile)
            patch = source[sy:ey, sx:ex]
            if prepare_tile is not None:
                patch = prepare_tile(patch, sy, sx)
            if masks:
                # Assemble only this tile, not another H×W copy of RGB and all masks.
                planes = [mask[sy:ey, sx:ex, None] for mask in masks]
                patch = np.concatenate([patch, *planes], axis=2)
            top, left = sy - (y - halo), sx - (x - halo)
            bottom, right = tile - patch.shape[0] - top, tile - patch.shape[1] - left
            if top or bottom or left or right:
                patch = np.pad(patch, ((top, bottom), (left, right), (0, 0)), mode="edge")
            tensor = torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1))).unsqueeze(0).to(device)
            if tile_box is None:
                prediction = model(tensor)
            else:
                # The tensor includes the padded halo. Clipping the box to the
                # image would stretch the scene over every partial edge tile.
                box = tile_box(y - halo, x - halo, tile, tile)[None].to(device)
                prediction = model(tensor, box=box)
            pred = prediction[0].permute(1, 2, 0)
            if y == 0 and x == 0:
                result = np.empty((h, w, pred.shape[-1]), dtype=np.float32)
            hh, ww = min(core, h - y), min(core, w - x)
            result[y:y + hh, x:x + ww] = pred[halo:halo + hh, halo:halo + ww].cpu().numpy()
            if progress is not None:
                done += 1
                progress(done, total)
    return result
