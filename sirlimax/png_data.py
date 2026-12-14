from pathlib import Path

import cv2
import numpy as np
import torch

from .data import _anchors


def png_field(path: Path) -> str:
    directory = path.resolve()
    if directory.name.strip().casefold() in {"rgb", "sho", "l"}:
        directory = directory.parent
    field = directory.name.strip().casefold()
    if not field:
        raise ValueError(f"{path}: expected a sky-field directory name")
    return field


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"{path}: expected a three-channel 8/16-bit RGB PNG")
    return image[..., ::-1]


def _positions(size: int, patch: int, stride: int) -> np.ndarray:
    # Avoid the outer 10% affected by stack registration, keeping at least one full crop.
    margin = min(size // 10, (size - patch) // 2)
    return np.asarray(_anchors(size - 2 * margin, patch, stride)) + margin


def _tensor(rgb: np.ndarray) -> torch.Tensor:
    # Convert the strided RGB view directly into a contiguous float32 CHW crop.
    chw = np.moveaxis(rgb, -1, 0)
    return torch.from_numpy(np.divide(chw, np.iinfo(rgb.dtype).max, dtype=np.float32, order="C"))


class PngPair:
    def __init__(self, path: Path, patch: int, training: bool):
        self.field = png_field(path)
        self.inputs = _read_rgb(path / "light.png")
        self.target = _read_rgb(path / "truth.png")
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
        self.valid = torch.tensor(True).expand(1, patch, patch)

    def crop(self, pos: int, patch: int, rng: np.random.Generator | None):
        y, x = self.coords[pos]
        region = np.s_[y:y + patch, x:x + patch]
        source, target = self.inputs[region], self.target[region]
        if rng is not None:
            rotation = rng.integers(4)
            source, target = np.rot90(source, rotation), np.rot90(target, rotation)
            if rng.integers(2):
                source, target = source[:, ::-1], target[:, ::-1]
        return _tensor(source), _tensor(target), self.valid
