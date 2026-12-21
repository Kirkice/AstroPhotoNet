import re
import warnings
from io import BufferedReader
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from astropy.io import fits

from .images import star_transform, warp_to

FILTERS = {"red": "r", "green": "g", "blue": "b", "r": "r", "g": "g", "b": "b"}


def _members(archive: ZipFile) -> list[str]:
    return [m.filename for m in archive.infolist() if not m.is_dir() and Path(m.filename).suffix.lower() in {".fit", ".fits", ".fts"}]


class _BinaryMember(BufferedReader):
    # ZipExtFile.mode is "r" even though ZIP members return bytes.
    mode = "rb"


def _get(archive: ZipFile, name: str) -> np.ndarray:
    with _BinaryMember(archive.open(name)) as stream, fits.open(stream, memmap=False) as hdus:
        return np.asarray(hdus[0].data, dtype=np.float32)


def _groups(archive: ZipFile) -> dict[str, list[tuple[str, float]]]:
    groups = {k: [] for k in "rgb"}
    for name in _members(archive):
        with _BinaryMember(archive.open(name)) as stream:
            h = fits.Header.fromfile(stream)
        channel = FILTERS.get(str(h.get("FILTER", "")).strip().casefold())
        exposure = h.get("EXPTIME", h.get("EXPOSURE"))
        if not channel or exposure is None:
            raise ValueError(f"{name}: expected a mono R/G/B subframe with an exposure keyword")
        if int(h["NAXIS"]) != 2:
            raise ValueError(f"{name}: expected a two-dimensional light frame")
        groups[channel].append((name, float(exposure)))
    if not all(groups.values()):
        raise ValueError("lights archive must contain individual exposures in each of R, G and B")
    return groups


def _masters(archive: ZipFile, groups: dict) -> tuple[dict, dict]:
    exposures = {t for frames in groups.values() for _, t in frames}
    darks, flats = {}, {}
    for name in _members(archive):
        base = Path(name).stem
        dark = re.search(r"^masterdark.*_exposure-([\d.]+)s", base, re.I)
        flat = re.search(r"^masterflat.*_filter-([a-z]+)", base, re.I)
        if dark and float(dark[1]) in exposures:
            t = float(dark[1])
            if t in darks:
                raise ValueError(f"ambiguous master dark for {t:g} seconds")
            darks[t] = _get(archive, name)
        elif flat and (c := FILTERS.get(flat[1].lower())):
            if c in flats:
                raise ValueError(f"ambiguous master flat for {c.upper()}")
            f = _get(archive, name)
            finite_positive = np.isfinite(f) & (f > 0)
            if not finite_positive.any():
                raise ValueError(f"{name}: no positive flat-field values")
            f[~finite_positive] = np.nan
            f /= np.median(f[finite_positive])
            flats[c] = f
    if exposures - darks.keys() or set(groups) - flats.keys():
        raise ValueError("missing master dark(s) by exposure time or master flat(s) by RGB filter")
    return darks, flats


def stack_rgb(lights_path: Path, calibration_path: Path, output: Path, binning: int) -> None:
    if binning < 1:
        raise ValueError("--bin must be a positive integer")
    with ZipFile(lights_path) as lights, ZipFile(calibration_path) as masters, TemporaryDirectory(prefix="astrophotonet-stack-", dir=output.parent) as tmp:
        groups = _groups(lights)
        darks, flats = _masters(masters, groups)

        def calibrated(item: tuple[str, float], channel: str) -> np.ndarray:
            name, exposure = item
            img = _get(lights, name)
            dark, flat = darks[exposure], flats[channel]
            if img.shape != flat.shape or img.shape != dark.shape:
                raise ValueError(f"{name}: calibration frame dimensions do not match")
            img -= dark
            img /= flat
            if binning > 1:
                h, w = (v // binning for v in img.shape)
                if min(h, w) < 16:
                    raise ValueError("--bin leaves too few pixels for star registration")
                img = cv2.resize(img[:h * binning, :w * binning], (w, h), interpolation=cv2.INTER_AREA)
            return img

        anchor = groups["g"][0]
        reference = calibrated(anchor, "g")
        h, w = reference.shape
        rgb = np.empty((3, h, w), dtype=np.float32)
        for i, (channel, frames) in enumerate(groups.items()):
            tmp_path = Path(tmp) / f"{channel}.npy"
            registered = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float32, shape=(len(frames), h, w))
            for j, item in enumerate(frames):
                if channel == "g" and item == anchor:
                    registered[j] = reference
                    continue
                img = calibrated(item, channel)
                try:
                    matrix = star_transform(img, reference)
                except ValueError as exc:
                    raise ValueError(f"{item[0]}: {exc}") from exc
                registered[j] = warp_to(img, matrix, reference.shape)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
                for y in range(0, h, 128):
                    rgb[i, y:y + 128] = np.nanmedian(registered[:, y:y + 128], axis=0)
            del registered
            tmp_path.unlink()
            print(f"{channel.upper()}: {len(frames)} calibrated, registered and median-stacked frames", flush=True)
        fits.PrimaryHDU(rgb).writeto(output)
