"""Fit the V7 scene-to-ISP head on fixed samples of frozen V6.5 predictions."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .denoise import _ancestry, load_denoiser, predict_png
from .masks import MASK_VERSION, read_rgb
from .model import PNG_PREPROCESSING, check_tile
from .png_data import png_field
from .train_config import png_band
from .training import _save_checkpoint, get_device
from .v6 import ARCHITECTURE as V6
from .v7 import prepare, render


def add_arguments(parser) -> None:
    parser.add_argument("--task", choices=("v7", "v7.1"), default="v7")
    parser.add_argument("--checkpoint", type=Path, required=True, help="V6.5 or matching ISP initial weights")
    parser.add_argument("--train", type=Path, nargs="+", required=True, help="aligned RGB PNG pair directories")
    parser.add_argument("--val", type=Path, nargs="+", required=True, help="separate validation pair directories")
    parser.add_argument("--run", type=Path, required=True, help="new checkpoint directory")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--halo", type=int, default=96)
    parser.add_argument("--pixels", type=int, default=65536, help="maximum cached RGB samples per pair")
    parser.add_argument("--seed", type=int, default=42)


def _split(args):
    fit = [p.resolve() for p in args.train]
    holdout = [p.resolve() for p in args.val]
    fields = {png_field(p) for p in holdout}
    overlap = fields.intersection(png_field(p) for p in fit)
    if overlap:
        raise ValueError(f"sky-field leakage between train and validation: {', '.join(sorted(overlap))}")
    pairs = fit + holdout
    if len(set(pairs)) != len(pairs):
        raise ValueError("expected distinct PNG pair directories")
    for pair in pairs:
        if png_band(pair) != "RGB":
            raise ValueError(f"{pair}: V7 requires RGB pairs")
        for name in ("light.png", "truth.png"):
            if not (pair / name).is_file():
                raise FileNotFoundError(pair / name)
    return fit, holdout, fields


def _sample(backbone, pair, device, args, rng):
    print(f"Preparing V7 samples: {pair}", file=sys.stderr, flush=True)
    rgb = predict_png(backbone, pair / "light.png", device, args.tile, args.halo)
    truth = read_rgb(pair / "truth.png")
    if truth.shape != rgb.shape:
        raise ValueError(f"{pair}: light.png and truth.png must have matching dimensions")
    h, w = rgb.shape[:2]
    # Gather before normalizing the target or transferring features to the accelerator.
    index = slice(None) if h * w <= args.pixels else rng.choice(h * w, args.pixels, replace=False)
    target = np.divide(truth.reshape(-1, 3)[index], np.iinfo(truth.dtype).max, dtype=np.float32, order="C")
    del truth
    features, scene = prepare(rgb, adaptive=args.task == "v7.1")
    return features.flatten(0, 1)[index], scene, torch.from_numpy(target)


def _epoch(isp, samples, device, optimizer=None):
    training = optimizer is not None
    isp.train(training)
    total = torch.zeros((), device=device)
    with torch.set_grad_enabled(training):
        for features, scene, truth in samples:
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = render(features.to(device), isp(scene.to(device)))
            loss = F.l1_loss(prediction, truth.to(device))
            if training:
                loss.backward()
                optimizer.step()
            total += loss.detach()
    return total.item() / len(samples)


def train(args) -> None:
    if min(args.epochs, args.pixels) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("epochs, pixels and learning rate must be positive and finite")
    check_tile(args.tile, args.halo)
    fit, holdout, val_fields = _split(args)
    if args.run.exists():
        raise ValueError("choose a new run directory for V7 training")
    device = get_device(args.device)
    torch.manual_seed(args.seed)
    model = load_denoiser(args.checkpoint, device, args.task)
    backbone = model.backbone.eval().requires_grad_(False)
    source = backbone.png_settings
    for key in ("train", "val", "ancestor_train", "ancestor_val"):
        paths = source.get(key, [] if key.startswith("ancestor_") else None)
        if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
            raise ValueError(f"cannot verify V7 split: missing or invalid checkpoint settings.{key}")
    ancestor_train, ancestor_val = _ancestry(source, val_fields)
    settings = {k: source[k] for k in ("band_mode", "disable", "wavelet_guard", "slope_preserve") if k in source}
    settings.update(width=backbone.width, train=list(map(str, fit)), val=list(map(str, holdout)),
                    ancestor_train=ancestor_train, ancestor_val=ancestor_val, seed=args.seed,
                    pixels=args.pixels, tile=args.tile, halo=args.halo, lr=args.lr)

    # Sampling validation first keeps its pixels independent of the training set.
    rng = np.random.default_rng(torch.initial_seed())
    validation = [_sample(backbone, p, device, args, rng) for p in holdout]
    training = [_sample(backbone, p, device, args, rng) for p in fit]
    history = []
    checkpoint = dict(task=args.task, architecture=model.architecture, backbone_architecture=V6,
                      preprocessing=PNG_PREPROCESSING, mask_version=MASK_VERSION, width=backbone.width,
                      weights=backbone.cpu().state_dict(), settings=settings, history=history)
    isp = model.isp.requires_grad_(True)
    optimizer = torch.optim.Adam(isp.parameters(), lr=args.lr)
    args.run.mkdir(parents=True)
    best = math.inf
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(training)
        train_loss = _epoch(isp, training, device, optimizer)
        val_loss = _epoch(isp, validation, device)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise ValueError(f"non-finite V7 loss at epoch {epoch}")
        metrics = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss)
        history.append(metrics)
        checkpoint.update(epoch=epoch, metrics=metrics, isp=isp.state_dict())
        _save_checkpoint(args.run / "last.pt", checkpoint)
        if val_loss < best:
            best = val_loss
            _save_checkpoint(args.run / "best.pt", checkpoint)
        print(json.dumps(metrics), flush=True)
