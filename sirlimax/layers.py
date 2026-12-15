"""Layer products shared by the full-resolution exporter and the web preview."""
from pathlib import Path

import cv2
import numpy as np

from .decomposition import decompose
from .images import downsize

ERROR_GAIN = 1_000_000


def analyze(path: Path, max_side: int | None = None):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if (raw is None or raw.dtype not in (np.uint8, np.uint16)
            or (raw.ndim != 2 and raw.shape[2] != 3)):
        raise ValueError(f'{path}: expected an 8/16-bit RGB or grayscale image')
    raw = downsize(raw, max_side)
    rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB if raw.ndim == 2 else cv2.COLOR_BGR2RGB)
    source = rgb.astype(np.float32)
    source /= np.iinfo(raw.dtype).max
    del raw, rgb
    layers = decompose(source)
    reconstruction = layers['stars'] + layers['nebula']
    reconstruction += layers['sky']
    error = cv2.absdiff(reconstruction, source)
    stats = dict(width=source.shape[1], height=source.shape[0], max_error=float(error.max()),
                 mean_error=float(error.mean(dtype=np.float64)))
    error *= ERROR_GAIN
    return stats, dict(source=source, **layers, reconstruction=reconstruction, error=error)


def png_bytes(image: np.ndarray, bits: int) -> bytes:
    # Clip amplified errors and round-off before unsigned conversion.
    if image.ndim == 3:
        image = image[..., ::-1]
    dtype = np.uint16 if bits == 16 else np.uint8
    scaled = np.multiply(image, np.iinfo(dtype).max, order='C')
    np.clip(scaled, 0, np.iinfo(dtype).max, out=scaled)
    np.rint(scaled, out=scaled)
    ok, encoded = cv2.imencode('.png', scaled.astype(dtype), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError('PNG encoding failed')
    return encoded.tobytes()


def export_layers(source: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    stats, images = analyze(source)
    output.mkdir(parents=True)
    for name in list(images):
        (output / f'{name}.png').write_bytes(png_bytes(images.pop(name), 16))
    return stats
