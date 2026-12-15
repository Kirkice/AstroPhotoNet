from pathlib import Path

import cv2
import numpy as np
import torch

from .data import _anchors
from .masks import EXPERTS, load_masks, read_rgb


def png_field(path: Path) -> str:
    directory = path.resolve()
    if directory.name.strip().casefold() in {"rgb", "sho", "l"}:
        directory = directory.parent
    field = directory.name.strip().casefold()
    if not field:
        raise ValueError(f"{path}: expected a sky-field directory name")
    return field


def _positions(size: int, patch: int, stride: int) -> np.ndarray:
    # Avoid the outer 10% affected by stack registration, keeping at least one full crop.
    margin = min(size // 10, (size - patch) // 2)
    return np.asarray(_anchors(size - 2 * margin, patch, stride)) + margin


def _active_coords(coords: np.ndarray, mask: np.ndarray, patch: int) -> np.ndarray:
    # Sum overlapping views rather than allocating a full-resolution integral image.
    mass = np.fromiter((cv2.sumElems(mask[y:y + patch, x:x + patch])[0] for y, x in coords),
                       dtype=np.float64, count=len(coords))
    # Relative coverage works even for isolated stars. An empty mask keeps the
    # whole grid for non-target protection rather than leaving no valid crops.
    keep = mass >= 0.5 * mass.mean()
    return coords if keep.all() else coords[keep]


def _tensor(rgb: np.ndarray, mask: np.ndarray | None = None) -> torch.Tensor:
    # Convert strided views directly into one contiguous float32 CHW crop.
    chw = np.empty((3 if mask is None else 4, *rgb.shape[:2]), dtype=np.float32)
    np.divide(np.moveaxis(rgb, -1, 0), np.iinfo(rgb.dtype).max, dtype=np.float32, out=chw[:3])
    if mask is not None:
        np.divide(mask, 65535, dtype=np.float32, out=chw[3])
    return torch.from_numpy(chw)


class PngPair:
    def __init__(self, path: Path, patch: int, training: bool, task: str = "full"):
        if task != "full" and task not in EXPERTS:
            raise ValueError(f"unknown PNG task: {task}")
        self.field = png_field(path)
        self.inputs = read_rgb(path / "light.png")
        self.target = read_rgb(path / "truth.png")
        if self.inputs.shape != self.target.shape:
            raise ValueError(f"{path}: light.png shape {self.inputs.shape} differs from truth.png {self.target.shape}")
        h, w = self.inputs.shape[:2]
        if not 1 <= patch <= min(h, w):
            raise ValueError(f"{path}: --patch must be between 1 and {min(h, w)} for a {w}x{h} image")

        stride = max(1, patch // 2) if training else patch
        ys, xs = _positions(h, patch, stride), _positions(w, patch, stride)
        grid = np.empty((len(ys), len(xs), 2), dtype=np.int32)
        grid[..., 0], grid[..., 1] = ys[:, None], xs
        self.coords = grid.reshape(-1, 2)
        self.mask = None
        if task != "full":
            self.mask = load_masks(path / "light.png", rgb=self.inputs)[task]
            if training:
                self.coords = _active_coords(self.coords, self.mask, patch)
        self.valid = torch.tensor(True).expand(1, patch, patch)

    def crop(self, pos: int, patch: int, rng: np.random.Generator | None):
        y, x = self.coords[pos]
        region = np.s_[y:y + patch, x:x + patch]
        rotation, flip = (0, False) if rng is None else (rng.integers(4), rng.integers(2))

        def view(image):
            crop = image[region]
            if rotation:
                crop = np.rot90(crop, rotation)
            return crop[:, ::-1] if flip else crop

        mask = None if self.mask is None else view(self.mask)
        return _tensor(view(self.inputs), mask), _tensor(view(self.target)), self.valid
