"""Versioned, source-only soft masks for PNG expert training."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .decomposition import decompose

EXPERTS = ("sky", "nebula", "stars")
MASK_VERSION = "decompose-v1"


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"{path}: expected a three-channel 8/16-bit RGB PNG")
    return image[..., ::-1]


def _cached(directory: Path, source: dict) -> dict[str, np.ndarray] | None:
    try:
        info = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(info, dict) or info.get("source") != source:
        return None
    masks = {}
    for task in EXPERTS:
        path = directory / f"{task}.png"
        if not path.is_file():
            return None
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if (mask is None or mask.dtype != np.uint16 or list(mask.shape) != source["shape"]
                or hashlib.sha256(mask).hexdigest() != info.get(task)):
            return None
        masks[task] = mask
    return masks


def _build(rgb: np.ndarray) -> dict[str, np.ndarray]:
    layers = decompose(np.divide(rgb, np.iinfo(rgb.dtype).max, dtype=np.float32, order="C"))
    masks = {task: layers["star_mask" if task == "stars" else f"{task}_mask"] for task in EXPERTS}
    del layers
    for task, mask in masks.items():
        mask *= 65535
        np.rint(mask, out=mask)
        masks[task] = mask.astype(np.uint16)
    return masks


def load_masks(path: Path, *, refresh: bool = False, rgb: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Load or generate 16-bit masks from a source PNG or its decoded RGB view."""
    if rgb is None:
        rgb = read_rgb(path)
    # Hash decoded pixels, not timestamps. The original OpenCV BGR buffer is contiguous.
    digest = hashlib.sha256(np.ascontiguousarray(rgb[..., ::-1])).hexdigest()
    source = dict(version=MASK_VERSION, sha256=digest, shape=list(rgb.shape[:2]), dtype=str(rgb.dtype))
    directory = path.parent / "masks"
    if path.name != "light.png":
        directory /= f"source-{path.name}"
    if not refresh:
        cached = _cached(directory, source)
        if cached is not None:
            return cached

    masks = _build(rgb)
    directory.mkdir(parents=True, exist_ok=True)
    # Publish complete files, then commit the set with its checksums. A reader
    # racing a refresh can never accept a mix of old and new masks.
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        info = {"source": source}
        for task, mask in masks.items():
            file = stage / f"{task}.png"
            if not cv2.imwrite(str(file), mask, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"could not write {file}")
            info[task] = hashlib.sha256(mask).hexdigest()
        manifest = stage / "manifest.json"
        manifest.write_text(json.dumps(info) + "\n", encoding="utf-8")
        for task in EXPERTS:
            (stage / f"{task}.png").replace(directory / f"{task}.png")
        manifest.replace(directory / manifest.name)
    return masks
