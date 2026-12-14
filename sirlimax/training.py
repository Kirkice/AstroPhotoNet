import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import Pair, Patches
from .images import PREPROCESSING
from .model import ARCHITECTURE, LEGACY_ARCHITECTURE, ResidualUNet, read_checkpoint


def get_device(value: str) -> torch.device:
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable; check your Mac and PyTorch installation or use --device cpu")
    return device


def _gradient_error(difference: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compare the changes in color of adjacent valid blocks, not pixel noise."""
    support = valid.to(difference.dtype)
    error = difference.new_zeros(())
    count = torch.zeros((), device=difference.device, dtype=torch.long)
    for scale in (4, 8):
        block = F.avg_pool2d(difference, scale)
        covered = F.avg_pool2d(support, scale) == 1
        columns = covered[..., 1:] & covered[..., :-1]
        rows = covered[..., 1:, :] & covered[..., :-1, :]
        error = error + (torch.diff(block, dim=-1).abs() * columns).sum() + (torch.diff(block, dim=-2).abs() * rows).sum()
        count = count + columns.sum() + rows.sum()
    return error, count * difference.shape[1]


def _save_checkpoint(path: Path, checkpoint: dict) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def train(args) -> None:
    if args.patch % 8 or min(args.epochs, args.steps, args.batch, args.patch, args.val_patches) < 1 or (args.width is not None and args.width < 1):
        raise ValueError("training sizes must be positive and --patch must be divisible by 8")
    train_dirs = [p.resolve() for p in args.train]
    val_dirs = [p.resolve() for p in (args.val or [])]
    if set(train_dirs) & set(val_dirs):
        raise ValueError("the same prepared pair cannot be in both train and validation")
    fit = [Pair(p, args.patch, True) for p in train_dirs]
    holdout = [Pair(p, args.patch, False) for p in val_dirs]
    overlap = {p.field for p in fit} & {p.field for p in holdout}
    if overlap:
        raise ValueError(f"sky-field leakage between train and validation: {', '.join(sorted(overlap))}")

    previous = read_checkpoint(args.resume) if args.resume else None
    width = args.width
    architecture = ARCHITECTURE
    gradient_weight = args.gradient_weight
    start_epoch = 0
    if previous is not None:
        if width is not None and width != previous["width"]:
            raise ValueError(f"--width {width} does not match checkpoint width {previous['width']}")
        width = previous["width"]
        start_epoch = previous["epoch"]
        architecture = previous["architecture"]
        if not args.override_gradient_weight:
            gradient_weight = previous.get("gradient_weight", 0.0)
    device = get_device(args.device)
    print(f"Training on {device}", file=sys.stderr)
    # Metal does not support double-precision tensors.
    metrics_dtype = torch.float32 if device.type == "mps" else torch.float64
    torch.manual_seed(args.seed)
    model = ResidualUNet(width, architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if previous is not None:
        model.load_state_dict(previous["weights"])
        if "optimizer" in previous:
            optimizer.load_state_dict(previous["optimizer"])
            if args.override_lr:
                for group in optimizer.param_groups:
                    group["lr"] = args.lr
            resume_mode = "restored AdamW state"
        else:
            resume_mode = "checkpoint has no optimizer state; starting a new AdamW"
        print(f"Loaded epoch {start_epoch} from {args.resume}; {resume_mode}; lr={optimizer.param_groups[0]['lr']:g}", file=sys.stderr, flush=True)
        del previous
    training = Patches(fit, args.patch, args.steps * args.batch, args.seed, True)
    train_loader = DataLoader(training, batch_size=args.batch)
    val_loader = DataLoader(Patches(holdout, args.patch, args.val_patches, args.seed, False), batch_size=args.batch) if holdout else ()
    args.run.mkdir(parents=True)
    best = float("inf")
    with (args.run / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        for epoch in range(start_epoch, start_epoch + args.epochs):
            training.epoch = epoch
            model.train()
            totals = torch.zeros(4, device=device, dtype=metrics_dtype)
            for inputs, target, valid in train_loader:
                inputs, target, valid = inputs.to(device), target.to(device), valid.to(device)
                pixels = valid.sum() * 3
                optimizer.zero_grad(set_to_none=True)
                difference = model(inputs) - target
                error = (difference.abs() * valid).sum()
                loss = error / pixels
                stats = [error.detach(), pixels]
                if gradient_weight:
                    grad, grad_pixels = _gradient_error(difference, valid)
                    loss = loss + gradient_weight * grad / grad_pixels.clamp_min(1)
                    stats.extend((grad.detach(), grad_pixels))
                loss.backward()
                optimizer.step()
                totals[:len(stats)] += torch.stack(stats)
            error, pixels, grad, grad_pixels = totals.tolist()
            record = {"epoch": epoch + 1, "train_mae": error / pixels, "lr": optimizer.param_groups[0]["lr"]}
            if gradient_weight:
                record["train_gradient_mae"] = grad / max(grad_pixels, 1)
                record["train_loss"] = record["train_mae"] + gradient_weight * record["train_gradient_mae"]
            if holdout:
                model.eval()
                with torch.inference_mode():
                    totals = torch.zeros(5, device=device, dtype=metrics_dtype)
                    for inputs, target, valid in val_loader:
                        inputs, target, valid = inputs.to(device), target.to(device), valid.to(device)
                        prediction = model(inputs)
                        if architecture == LEGACY_ARCHITECTURE:
                            prediction = prediction.clamp(0, 1)
                        difference = prediction - target
                        stats = [(difference.abs() * valid).sum(), ((inputs[:, 3:6] - target).abs() * valid).sum(),
                                 valid.sum() * 3]
                        if gradient_weight:
                            stats.extend(_gradient_error(difference, valid))
                        totals[:len(stats)] += torch.stack(stats)
                    error, baseline, pixels, grad, grad_pixels = totals.tolist()
                record.update(val_mae=error / pixels, baseline_val_mae=baseline / pixels)
                if gradient_weight:
                    record["val_gradient_mae"] = grad / max(grad_pixels, 1)
                    record["val_loss"] = record["val_mae"] + gradient_weight * record["val_gradient_mae"]
            msg = json.dumps(record, allow_nan=False)
            print(msg, flush=True)
            metrics.write(msg + "\n")
            metrics.flush()
            checkpoint = {"architecture": architecture, "preprocessing": PREPROCESSING, "width": width,
                          "epoch": epoch + 1, "weights": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "gradient_weight": gradient_weight, "metrics": record}
            _save_checkpoint(args.run / "last.pt", checkpoint)
            if holdout and (score := record.get("val_loss", record["val_mae"])) < best:
                best = score
                _save_checkpoint(args.run / "best.pt", checkpoint)
