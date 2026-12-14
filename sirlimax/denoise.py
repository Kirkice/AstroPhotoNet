import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import Patches
from .images import LUMA
from .model import DENOISER, PNG_PREPROCESSING, ResidualUNet
from .png_data import PngPair, png_field
from .progress import save_progress
from .training import _save_checkpoint, get_device


def _checkpoint(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("architecture") != DENOISER or state.get("preprocessing") != PNG_PREPROCESSING:
        raise ValueError("expected a train-png RGB denoising checkpoint, not a FITS model")
    return state


def load_denoiser(path: Path, device: torch.device) -> ResidualUNet:
    state = _checkpoint(path)
    model = ResidualUNet(state["width"], DENOISER)
    model.load_state_dict(state["weights"])
    return model.to(device).eval()


def _luma(rgb):
    return sum(w * rgb[:, i:i + 1] for i, w in enumerate(LUMA))


def _contrast(y):
    return y - F.avg_pool2d(y, 7, stride=1, padding=3, count_include_pad=False)


def _components(diff, target):
    """Luma, blue/red chroma and reference-star contrast errors per crop."""
    y = _luma(diff)
    dims = (1, 2, 3)
    chroma = (diff[:, ::2] - y).abs().mean(dims)
    # Reference peaks, not hot pixels in the noisy input, define the star cores.
    reference = _luma(target)
    peaks = (reference == F.max_pool2d(reference, 3, 1, 1)) & (_contrast(reference) > 0.04)
    mask = F.max_pool2d(peaks.to(diff.dtype), 3, 1, 1)
    stars = (_contrast(y).abs() * mask).sum(dims) / mask.sum(dims).clamp_min(1)
    return y.abs().mean(dims), chroma, stars


def _epoch(model, loader, device, args, epoch, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(6, device=device)
    preview = None
    with torch.set_grad_enabled(training):
        report = os.environ.get("SIRLIMAX_PROGRESS") == "1"
        last_update = 0
        for step, (source, target, _) in enumerate(loader, 1):
            source, target = source.to(device), target.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(source)
            diff = prediction - target
            y, color, stars = _components(diff, target)
            loss = y + args.chroma_weight * color + args.star_weight * stars
            if training:
                loss.mean().backward()
                optimizer.step()
            with torch.no_grad():
                stats = [v.sum() for v in (loss, y, color, stars)]
                stats.append(diff.abs().mean() * len(source))
                if not training:
                    stats.append((source - target).abs().mean() * len(source))
                    if preview is None:
                        preview = source[0], prediction[0], target[0]
                totals[:len(stats)] += torch.stack(stats)
                if report and (step == len(loader) or time.monotonic() - last_update >= 1):
                    phase = "train" if training else "val"
                    print(f"progress {epoch} {phase} {step} {len(loader)} {loss.mean().item():.7g}",
                          file=sys.stderr, flush=True)
                    last_update = time.monotonic()
    prefix = "train" if training else "val"
    values = (totals / len(loader.dataset)).tolist()
    record = dict(zip((f"{prefix}_{key}" for key in ("loss", "luma", "chroma", "star", "mae")), values))
    if not training:
        record["baseline_val_mae"] = values[-1]
    return record, preview


def train_png(args) -> None:
    if args.patch % 8 or min(args.epochs, args.steps, args.patch, args.batch, args.val_patches) < 1:
        raise ValueError("training sizes must be positive and --patch must be divisible by 8")
    train_fields = [png_field(p) for p in args.train]
    val_fields = [png_field(p) for p in args.val]
    overlap = set(train_fields) & set(val_fields)
    if overlap:
        raise ValueError(f"sky-field leakage between train and validation: {', '.join(sorted(overlap))}")
    previous = _checkpoint(args.resume) if args.resume else None
    width = previous["width"] if args.width is None else args.width
    if width < 1:
        raise ValueError("width must be positive")
    # Only comparable validation scores may compete for the same best checkpoint.
    settings = dict(train=[str(p.resolve()) for p in args.train], val=[str(p.resolve()) for p in args.val],
                    width=width, patch=args.patch, val_patches=args.val_patches, seed=args.seed,
                    chroma_weight=args.chroma_weight, star_weight=args.star_weight)
    if previous and previous["settings"] != settings:
        changed = [k for k, v in settings.items() if previous["settings"][k] != v]
        raise ValueError(f"resume settings differ: {', '.join(changed)}")
    same_run = previous is not None and args.resume.resolve() == (args.run / "last.pt").resolve()
    if args.run.exists() and not same_run:
        raise ValueError("choose a new run directory or resume its last.pt")
    device = get_device(args.device)
    print(f"PNG training on {device}: train={train_fields}, validation={val_fields}", file=sys.stderr, flush=True)
    fit = [PngPair(p, args.patch, True) for p in args.train]
    holdout = [PngPair(p, args.patch, False) for p in args.val]
    crops = Patches(fit, args.patch, args.steps * args.batch, args.seed, True)
    training = DataLoader(crops, batch_size=args.batch)
    validation = DataLoader(Patches(holdout, args.patch, args.val_patches, args.seed, False), batch_size=args.batch)
    torch.manual_seed(args.seed)
    model = ResidualUNet(width, DENOISER).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    if previous:
        model.load_state_dict(previous["weights"])
        optimizer.load_state_dict(previous["optimizer"])
        if args.override_lr:
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        history = previous["history"]
        del previous
    best = min(history, key=lambda r: r["val_loss"], default=None)
    if best:
        best_path = args.resume if best == history[-1] else args.resume.parent / "best.pt"
        if best_path != args.resume and _checkpoint(best_path)["metrics"] != best:
            raise ValueError("best.pt does not match the validation history in the resume checkpoint")
    args.run.mkdir(parents=True, exist_ok=same_run)
    if best and best_path.resolve() != (args.run / "best.pt").resolve():
        tmp = args.run / "best.pt.tmp"
        shutil.copyfile(best_path, tmp)
        tmp.replace(args.run / "best.pt")
    with (args.run / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        for record in history:
            metrics.write(json.dumps(record) + "\n")
        for epoch in range(len(history) + 1, len(history) + args.epochs + 1):
            crops.epoch = epoch - 1
            train_stats, _ = _epoch(model, training, device, args, epoch, optimizer)
            val_stats, preview = _epoch(model, validation, device, args, epoch)
            record = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], **train_stats, **val_stats)
            msg = json.dumps(record, allow_nan=False)
            history.append(record)
            checkpoint = dict(architecture=DENOISER, preprocessing=PNG_PREPROCESSING, settings=settings,
                              width=width, epoch=epoch, weights=model.state_dict(), optimizer=optimizer.state_dict(),
                              history=history, metrics=record)
            save_progress(args.run, history, *preview)
            _save_checkpoint(args.run / "last.pt", checkpoint)
            if best is None or record["val_loss"] < best["val_loss"]:
                best = record
                _save_checkpoint(args.run / "best.pt", checkpoint)
            metrics.write(msg + "\n")
            metrics.flush()
            print(msg, flush=True)
            if args.patience and epoch - best["epoch"] >= args.patience:
                print(f"Early stop: best validation loss at epoch {best['epoch']}", file=sys.stderr)
                break
