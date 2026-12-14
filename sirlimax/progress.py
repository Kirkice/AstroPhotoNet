from pathlib import Path

import cv2
import numpy as np
import torch

from .images import downsize, write_finished


_INK = (46, 39, 31)
_GRID = (224, 218, 211)
_BLUE = (192, 105, 12)
_ORANGE = (25, 86, 199)


def _text(canvas, label, x, y, color=_INK, scale=0.55, *, center=False):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if center:
        x -= cv2.getTextSize(label, font, scale, 1)[0][0] // 2
    cv2.putText(canvas, label, (x, y), font, scale, color, 1, cv2.LINE_AA)


def _plot(panel: np.ndarray, title: str, epochs: np.ndarray, series: tuple) -> None:
    left, right, top, bottom = 122, 666, 102, 350
    _text(panel, title, 32, 36, scale=0.8)
    low = min(values.min() for _, values, _ in series)
    high = max(values.max() for _, values, _ in series)
    # Keep constant curves and first-epoch points visible, including at zero.
    pad = max((high - low) * 0.08, high * 0.001, 1e-9)
    low, high = low - pad, high + pad
    for i in range(5):
        y = bottom - (bottom - top) * i // 4
        cv2.line(panel, (left, y), (right, y), _GRID)
        _text(panel, f"{low + (high - low) * i / 4:.5g}", 12, y + 5, scale=0.48)

    if len(epochs) == 1:
        x = np.array([(left + right) // 2], dtype=np.int32)
    else:
        fraction = (epochs - epochs[0]) / (epochs[-1] - epochs[0])
        x = np.rint(left + fraction * (right - left)).astype(np.int32)
    for i in np.linspace(0, len(epochs) - 1, min(len(epochs), 6), dtype=int):
        tick = int(x[i])
        cv2.line(panel, (tick, top), (tick, bottom), _GRID)
        _text(panel, str(epochs[i]), tick, bottom + 25, center=True)
    _text(panel, "Epoch", (left + right) // 2, bottom + 56, center=True)

    for i, (label, values, color) in enumerate(series):
        legend = 34 + i * 320
        cv2.line(panel, (legend, 69), (legend + 26, 69), color, 3, cv2.LINE_AA)
        _text(panel, f"{label}: {values[-1]:.5g}", legend + 38, 75)
        y = bottom - (values - low) * (bottom - top) / (high - low)
        points = np.column_stack((x, np.rint(y).astype(np.int32)))
        cv2.polylines(panel, [points], False, color, 4 - 2 * i, cv2.LINE_AA)
        cv2.circle(panel, tuple(points[-1]), 7 - 3 * i, color, -1, cv2.LINE_AA)


def _save_png(path: Path, bgr: np.ndarray) -> None:
    # Readers monitoring a run should only see complete frames.
    tmp = path.with_suffix(".tmp.png")
    if not cv2.imwrite(str(tmp), bgr):
        raise OSError(f"could not write {path}")
    tmp.replace(path)


def _save_curves(path: Path, history: list[dict]) -> None:
    def column(key):
        return np.array([row[key] for row in history])

    epochs = column("epoch")
    chart = np.full((432, 1420, 3), 255, dtype=np.uint8)
    _plot(chart[:, :710], "Loss", epochs, (
        ("Training", column("train_loss"), _BLUE),
        ("Validation", column("val_loss"), _ORANGE),
    ))
    _plot(chart[:, 710:], "Validation MAE", epochs, (
        ("Light baseline", column("baseline_val_mae"), _BLUE),
        ("Prediction", column("val_mae"), _ORANGE),
    ))
    _save_png(path, chart)


def _rgb(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().permute(1, 2, 0).to(device="cpu", dtype=torch.float32).numpy()


def save_progress(run: Path, history: list[dict], source: torch.Tensor,
                  prediction: torch.Tensor, target: torch.Tensor) -> None:
    """Save the current validation example and refresh the run's progress images."""
    epoch = history[-1]["epoch"]
    directory = run / "previews" / f"{epoch:04d}"
    light, result, truth = _rgb(source), _rgb(prediction), _rgb(target)
    residual = result - light
    residual *= 4
    residual += 0.5
    np.clip(residual, 0, 1, out=residual)
    frames = (("light", "Light", light), ("prediction", "Prediction", result),
              ("truth", "Truth", truth), ("residual", "Residual x4", residual))
    for name, _, image in frames:
        write_finished(directory / f"{name}.png", image)

    tiles = [downsize(image, 512) for _, _, image in frames]
    height, width = tiles[0].shape[:2]
    cell = max(width, 168) + 12
    preview = np.full((height + 94, cell * len(tiles), 3), 24, dtype=np.uint8)
    _text(preview, f"Epoch {epoch}", 14, 32, (255, 255, 255), scale=0.75)
    for i, ((_, label, _), tile) in enumerate(zip(frames, tiles)):
        center = i * cell + cell // 2
        _text(preview, label, center, 68, (230, 230, 230), scale=0.65, center=True)
        x = center - width // 2
        preview[82:82 + height, x:x + width] = cv2.convertScaleAbs(tile, alpha=255)[..., ::-1]
    _save_png(run / "preview.png", preview)
    _save_curves(run / "curves.png", history)
