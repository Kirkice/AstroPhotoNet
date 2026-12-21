import re
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import _anchors
from .masks import EXPERTS, load_masks, read_rgb
from .psf import psf_centers
from .sky import sky_grid
from .v5.analyzer import analyze, fill_channels
from .v6.data import CropSampler, structural_confidence


# Flat camera exports start with a catalog ID, followed by a title and optional IMG number.
SEESTAR_NAME = re.compile(r"(M\d+|B\d+|IC \d+|NGC \d+|Sh2-\d+) [^/\\:]+", re.I)
_FIELD_ALIASES = {
    "ngc7380": "wizardnebula", "ngc2237": "rosette_p1",
    # One wide frame covers both IC 405 and IC 410. Keep the whole group together.
    "ic410": "ic405", "tadpole": "ic405", "ngc7635": "sh2-157",
    "ngc2024": "b33", "ngc7822": "sh2-171",
}


def png_field(path: Path) -> str:
    directory = path.resolve()
    if directory.name.strip().casefold() in {"rgb", "sho", "l"}:
        directory = directory.parent
    field = directory.name.strip().casefold()
    if not field:
        raise ValueError(f"{path}: expected a sky-field directory name")
    if match := SEESTAR_NAME.fullmatch(field):
        field = match[1].replace(" ", "")
    return _FIELD_ALIASES.get(field, field)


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


def tone_thumbnail(rgb: np.ndarray) -> torch.Tensor:
    """Use the entire field, including sky outside the selected crop."""
    return _tensor(cv2.resize(rgb, (16, 16), interpolation=cv2.INTER_AREA))


_FRAME = 256


def _layout(rgb):
    height, width = rgb.shape[:2]
    scale = _FRAME / max(height, width)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    return (_FRAME - w) // 2, (_FRAME - h) // 2, w, h


def frame_thumbnail(rgb: np.ndarray) -> torch.Tensor:
    """Fit all of the source into a square, with black letterbox padding."""
    x, y, w, h = _layout(rgb)
    thumb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    frame = np.zeros((3, _FRAME, _FRAME), np.float32)
    np.divide(thumb.transpose(2, 0, 1), np.iinfo(rgb.dtype).max,
              dtype=np.float32, out=frame[:, y:y+h, x:x+w])
    return torch.from_numpy(frame)


def frame_box(rgb: np.ndarray, y, x, h, w, *, rotation=0, flip=False) -> torch.Tensor:
    """Normalized crop edges in the same (possibly augmented) letterbox."""
    left, top, width, height = _layout(rgb)
    sx, sy = width / rgb.shape[1], height / rgb.shape[0]
    x0, x1 = (left + x * sx) / _FRAME, (left + (x + w) * sx) / _FRAME
    y0, y1 = (top + y * sy) / _FRAME, (top + (y + h) * sy) / _FRAME
    for _ in range(rotation):
        x0, y0, x1, y1 = y0, 1 - x1, y1, 1 - x0
    if flip:
        x0, x1 = 1 - x1, 1 - x0
    return torch.tensor((x0, y0, x1, y1), dtype=torch.float32)


class SceneInputs:
    """Use the same field coordinates for augmented crops and overlapping inference tiles."""

    def __init__(self, path: Path, rgb: np.ndarray, *, astro: bool = True, v5: bool = False, v6: bool = False):
        if v5 and v6:
            raise ValueError("v5 and v6 require different scene inputs")
        masks = load_masks(path, rgb=rgb)
        self.priors = tuple(masks[k] for k in EXPERTS)
        h, w = rgb.shape[:2]
        scale = min(1 / 8, 64 / max(h, w))
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        self.size = (w, h)
        self.sx, self.sy = sw / w, sh / h
        thumb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        thumb = np.divide(thumb, np.iinfo(rgb.dtype).max, dtype=np.float32)
        # Keep local tone and a field-wide color reference even far from the nebula.
        self.context = 0.75 * thumb + 0.25 * thumb.mean((0, 1))
        self.grid = None
        self.analysis = None
        self.evidence = None
        self.channels = 15 if astro else 9
        if astro or v5 or v6:
            self.grid = sky_grid(rgb, self.priors)
            self.centers = psf_centers(rgb, self.priors, self.grid)
        if v5 or v6:
            fields = analyze(rgb, self.priors[2], self.centers, self.grid)
            if v5:
                self.analysis = fields
                self.channels = 24
            else:
                # Only retain SNR, dust and coherence; headroom comes from RGB.
                self.evidence = np.ascontiguousarray(fields[..., 5:8])
                self.channels = 19

    def _sample(self, grid, y, x, h, w):
        # Evaluate in frame coordinates so tile and training boundaries never
        # affect which samples contribute to a given pixel.
        sx, sy = grid.shape[1] / self.size[0], grid.shape[0] / self.size[1]
        coords = np.empty((h, w, 2), np.float32)
        coords[..., 0] = (np.arange(x, x + w) + 0.5) * sx - 0.5
        coords[..., 1] = ((np.arange(y, y + h) + 0.5) * sy - 0.5)[:, None]
        return cv2.remap(grid, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def crop(self, rgb, y, x):
        h, w = rgb.shape[:2]
        patch = np.empty((h, w, self.channels), np.float32)
        np.divide(rgb, np.iinfo(rgb.dtype).max, dtype=np.float32, out=patch[..., :3])
        for i, plane in enumerate(self.priors, 3):
            np.divide(plane[y:y+h, x:x+w], 65535, dtype=np.float32, out=patch[..., i])
        # Preserve the original thumbnail sampling convention for v1 checkpoints.
        matrix = np.array([[self.sx, 0, (x + 0.5) * self.sx - 0.5],
                           [0, self.sy, (y + 0.5) * self.sy - 0.5]])
        patch[..., 6:9] = cv2.warpAffine(self.context, matrix, (w, h),
                                         flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
        if self.grid is not None:
            features = self._sample(self.grid, y, x, h, w)
            # Suppress unsupported fits, and put typical PNG noise on the RGB feature scale.
            np.multiply(features[..., :3], features[..., 3:4], out=patch[..., 9:12])
            patch[..., 12] = features[..., 3]
            np.multiply(features[..., 4], 16, out=patch[..., 13])
            np.divide(self.centers[y:y+h, x:x+w], 255, dtype=np.float32, out=patch[..., 14])
            del features
        if self.analysis is not None:
            fill_channels(patch, self._sample(self.analysis, y, x, h, w))
        elif self.evidence is not None:
            evidence = self._sample(self.evidence, y, x, h, w)
            patch[..., 15:17] = evidence[..., :2]
            np.max(patch[..., :3], axis=2, out=patch[..., 17])
            np.subtract(1, patch[..., 17], out=patch[..., 17])
            patch[..., 18] = evidence[..., 2]
        return patch


class PngPair:
    def __init__(self, path: Path, patch: int, training: bool, task: str = "full", *,
                 style: bool = False, grade: str = "A"):
        if task not in ("full", "joint", "v5", "v6") and task not in EXPERTS:
            raise ValueError(f"unknown PNG task: {task}")
        if task == "v6" and grade not in ("A", "B", "C"):
            raise ValueError("v6 supervision grade must be A, B or C")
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
        self.scene = None
        self.sampler = None
        if task in ("joint", "v5", "v6"):
            self.scene = SceneInputs(path / "light.png", self.inputs, v5=task == "v5", v6=task == "v6")
            # The reference thumbnail supervises tone; it is never a model input.
            thumbnail = frame_thumbnail if task == "v5" else tone_thumbnail
            self.thumbnails = (thumbnail(self.inputs), thumbnail(self.target))
            if task == "v5":
                self.style = torch.tensor(style, dtype=torch.bool)
            elif task == "v6":
                self.thumbnails = (frame_thumbnail(self.inputs), *self.thumbnails)
                if training and len(self.coords) > 1:
                    self.sampler = CropSampler(self.coords, patch, self.scene.priors,
                                               self.scene.centers, self.scene.evidence)
                self.agreement = None
                if grade == "B":
                    size = self.scene.evidence.shape[1::-1]
                    self.agreement = structural_confidence(self.inputs, self.target, self.scene.priors[2], size)
                else:
                    self.valid = torch.tensor(float(grade == "A"), dtype=torch.float32).expand(1, patch, patch)
        if task in EXPERTS:
            self.mask = load_masks(path / "light.png", rgb=self.inputs)[task]
            if training:
                self.coords = _active_coords(self.coords, self.mask, patch)
        if self.scene is None:
            self.valid = torch.tensor(True).expand(1, patch, patch)

    def crop(self, pos: int, patch: int, rng: np.random.Generator | None):
        if self.sampler is not None and rng is not None:
            pos = self.sampler(pos, rng)
        y, x = self.coords[pos]
        region = np.s_[y:y + patch, x:x + patch]
        rotation, flip = (0, False) if rng is None else (rng.integers(4), rng.integers(2))

        def augment(crop):
            if rotation:
                crop = np.rot90(crop, rotation)
            return crop[:, ::-1] if flip else crop

        if self.scene is not None:
            patch_rgb = self.scene.crop(self.inputs[region], y, x)
            source = torch.from_numpy(np.ascontiguousarray(augment(patch_rgb).transpose(2, 0, 1)))
            aux = self.thumbnails
            if self.scene.analysis is not None or self.scene.evidence is not None:
                if rotation:
                    aux = tuple(torch.rot90(t, int(rotation), (1, 2)) for t in aux)
                if flip:
                    aux = tuple(t.flip(2) for t in aux)
                box = frame_box(self.inputs, y, x, patch, patch, rotation=rotation, flip=flip)
            if self.scene.analysis is not None:
                aux = (*aux, box, self.style)
            elif self.scene.evidence is not None:
                if self.agreement is None:
                    confidence = self.valid
                else:
                    weights = self.scene._sample(self.agreement, y, x, patch, patch)
                    confidence = torch.from_numpy(np.ascontiguousarray(augment(weights)))[None]
                aux = (*aux, confidence, box)
        else:
            mask = None if self.mask is None else augment(self.mask[region])
            source = _tensor(augment(self.inputs[region]), mask)
            aux = self.valid
        return source, _tensor(augment(self.target[region])), aux
