import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .images import PREPROCESSING, downsize, preprocess, read_finished, read_linear, star_transform, warp_to, write_finished


def prepare_pair(source: Path, target: Path, output: Path, field: str, align: bool, max_side: int | None) -> None:
    if not field.strip():
        raise ValueError("--field must name the sky field used for train/validation splitting")
    linear, finished = read_linear(source), read_finished(target)
    if align:
        finished = downsize(finished, max_side)
        linear = warp_to(linear, star_transform(linear, finished, allow_mirror=True), finished.shape)
    elif linear.shape != finished.shape:
        raise ValueError(f"source shape {linear.shape} differs from target {finished.shape}; align externally or pass --align")
    elif max_side:
        linear, finished = downsize(linear, max_side), downsize(finished, max_side)
    inputs, valid = preprocess(linear)
    if not valid.any():
        raise ValueError("source and target do not overlap on valid pixels")
    output.mkdir(parents=True)
    np.save(output / "input.npy", inputs, allow_pickle=False)
    np.save(output / "target.npy", finished, allow_pickle=False)
    np.save(output / "valid.npy", valid, allow_pickle=False)
    write_finished(output / "baseline.png", inputs[..., 3:])
    (output / "pair.json").write_text(json.dumps({"field": field.strip(), "source": str(source.resolve()), "target": str(target.resolve()),
                                                  "preprocessing": PREPROCESSING, "aligned": align}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {field}: {finished.shape[1]}x{finished.shape[0]}, valid {valid.mean():.1%}")


def _anchors(size: int, patch: int, stride: int) -> list[int]:
    final = size - patch
    positions = list(range(0, final + 1, stride))
    if positions and positions[-1] != final:
        positions.append(final)
    return positions


class Pair:
    def __init__(self, path: Path, patch: int, training: bool):
        info = json.loads((path / "pair.json").read_text(encoding="utf-8"))
        if info["preprocessing"] != PREPROCESSING:
            raise ValueError(f"{path}: preprocessing version mismatch; prepare the pair again")
        self.field = info["field"].strip().casefold()
        self.inputs = np.load(path / "input.npy", mmap_mode="r", allow_pickle=False)
        self.target = np.load(path / "target.npy", mmap_mode="r", allow_pickle=False)
        self.valid = np.load(path / "valid.npy", mmap_mode="r", allow_pickle=False)
        h, w = self.valid.shape
        if self.inputs.shape != (h, w, 6) or self.target.shape != (h, w, 3):
            raise ValueError(f"{path}: prepared arrays do not match")
        step = patch // 2 if training else patch
        yy, xx = np.ix_(_anchors(h, patch, step), _anchors(w, patch, step))
        summed = cv2.integral(self.valid.astype(np.uint8), sdepth=cv2.CV_32S)
        area = summed[yy + patch, xx + patch] - summed[yy + patch, xx] - summed[yy, xx + patch] + summed[yy, xx]
        self.coords = np.argwhere(area >= patch * patch // 2)
        if not len(self.coords):
            raise ValueError(f"{path}: no {patch}x{patch} crops with at least 50% valid pixels; lower --patch or check alignment")
        self.coords[:, 0] = yy.ravel()[self.coords[:, 0]]
        self.coords[:, 1] = xx.ravel()[self.coords[:, 1]]

    def crop(self, pos: int, patch: int, rng: np.random.Generator | None):
        y, x = self.coords[pos]
        region = np.s_[y:y + patch, x:x + patch]
        arrays = (self.inputs[region], self.target[region], self.valid[region][..., None])
        if rng is not None:
            rotation, flip = rng.integers(4), bool(rng.integers(2))
            arrays = tuple(np.rot90(a, rotation) for a in arrays)
            if flip:
                arrays = tuple(a[:, ::-1] for a in arrays)
        return tuple(torch.from_numpy(np.moveaxis(a, -1, 0).copy(order="C")) for a in arrays)


class Patches(Dataset):
    def __init__(self, pairs: list[Pair], patch: int, samples: int, seed: int, training: bool):
        self.pairs, self.patch, self.samples, self.seed, self.training = pairs, patch, samples, seed, training
        self.epoch = 0
        if not training:
            self.selection = [(pair, int(i)) for pair in pairs for i in np.linspace(0, len(pair.coords) - 1, min(samples, len(pair.coords)), dtype=int)]

    def __len__(self) -> int:
        return self.samples if self.training else len(self.selection)

    def __getitem__(self, index: int):
        if self.training:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            pair = self.pairs[(index + self.epoch * self.samples) % len(self.pairs)]
            return pair.crop(int(rng.integers(len(pair.coords))), self.patch, rng)
        pair, pos = self.selection[index]
        return pair.crop(pos, self.patch, None)
