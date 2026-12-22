import json
import os
import shutil
import sys
import time
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import Patches
from .images import LUMA, read_finished
from .joint import (ASTRO_JOINT, JOINT, JOINT_VERSIONS, LEGACY_JOINT, WAVELET_JOINT,
                    JointRestorer, proposal_penalty, render_frame)
from .masks import EXPERTS, MASK_VERSION, read_rgb
from .model import DENOISER, EXPERT, PNG_PREPROCESSING, ResidualUNet, predict_tiled
from .png_data import PngPair, SceneInputs, png_field, tone_thumbnail
from .psf import psf_loss
from .tone import apply_tone
from .train_config import V6_DEFAULTS, png_band
from .progress import save_progress
from .wavelet import band_errors
from .v5 import ARCHITECTURE as V5
from .v5.model import AstroFusion
from .v5.losses import objective, strengths_for
from .v6.migration import load_v6
from .v6 import ARCHITECTURE as V6, LEGACY as V6_LEGACY, checkpoint_architecture
from .v6.optimization import Optimization
from .v6.model import AstroPhotoNet
from .v7 import V7
from .v6.losses import objective as v6_objective
from .training import _save_checkpoint, get_device


def _architecture(task: str) -> str:
    if task == "full":
        return DENOISER
    if task == "joint":
        return JOINT
    if task == "v5":
        return V5
    if task == "v6":
        return V6
    if task not in EXPERTS:
        raise ValueError(f"unknown train-png task: {task}")
    return EXPERT


def _checkpoint(path: Path, task: str) -> dict:
    architecture = _architecture(task)
    state = torch.load(path, map_location="cpu", weights_only=True)
    saved_task = state.get("task", "full")
    if saved_task != task:
        raise ValueError(f"checkpoint task is {saved_task}, expected {task}")
    supported = JOINT_VERSIONS if task == "joint" else (architecture,)
    if task == "v6":
        supported = (V6, V6_LEGACY)
        state["architecture"] = checkpoint_architecture(state.get("architecture"))
    if state.get("architecture") not in supported or state.get("preprocessing") != PNG_PREPROCESSING:
        raise ValueError(f"expected a train-png {task} checkpoint with matching architecture and preprocessing")
    if task != "full" and state.get("mask_version") != MASK_VERSION:
        raise ValueError("checkpoint mask version does not match this runtime")
    return state


def _restorer(width, architecture):
    if architecture == V5:
        return AstroFusion(width)
    if architecture in JOINT_VERSIONS:
        return JointRestorer(width, architecture=architecture)
    return ResidualUNet(width, architecture)


def load_denoiser(path: Path, device: torch.device, task: str = "full") -> torch.nn.Module:
    """Return the raw RGB predictor. Expert residuals still need their fusion mask."""
    if task == "v7.2":
        from .v72 import Hybrid
        return Hybrid(path).to(device).eval()
    if task in ("v7", "v7.1"):
        return V7(path, adaptive=task == "v7.1").to(device).eval()
    if task == "v6":
        return load_v6(path).to(device).eval()
    state = _checkpoint(path, task)
    model = _restorer(state["width"], state["architecture"])
    model.png_settings = state.get("settings")
    if task in ("joint", "v5"):
        model.band_mode = model.png_settings["band_mode"]
    model.load_state_dict(state["weights"])
    return model.to(device).eval()


@torch.inference_mode()
def predict_png(model, source_path: Path, device: torch.device, tile: int, halo: int, *, strengths=None):
    if strengths is not None and not isinstance(model, (AstroFusion, AstroPhotoNet, V7)):
        raise ValueError("strength controls require V5, V6 or V7")
    if not isinstance(model, (JointRestorer, AstroFusion, V7)):
        return predict_tiled(model, read_finished(source_path), device, tile, halo)
    directory = source_path.resolve().parent
    if directory.name.strip().upper() in {"RGB", "SHO", "L", "NGC7000"} and png_band(directory) != model.band_mode:
        raise ValueError(f"{directory}: expected {model.band_mode} input for this checkpoint")
    rgb = read_rgb(source_path)
    if isinstance(model, V7):
        return model.predict(source_path, rgb, device, tile, halo, strengths)
    if isinstance(model, AstroPhotoNet):
        from .v6.inference import predict
        return predict(model, source_path, rgb, device, tile, halo, strengths)
    if isinstance(model, AstroFusion):
        from .v5.inference import predict
        return predict(model, source_path, rgb, device, tile, halo, strengths)
    scene = SceneInputs(source_path, rgb, astro=model.astro is not None)
    delta = predict_tiled(model.correction, rgb, device, tile, halo, prepare_tile=scene.crop)
    controls = model.tone(tone_thumbnail(rgb)[None].to(device)) if model.tone is not None else None
    return render_frame(rgb, delta, device, controls=controls)


def _luma(rgb):
    return sum(w * rgb[:, i:i + 1] for i, w in enumerate(LUMA))


def _mean7(y):
    return F.avg_pool2d(y, 7, stride=1, padding=3, count_include_pad=False)


def _contrast(y):
    return y - _mean7(y)


def _reference_peaks(target):
    # Reference peaks, not hot pixels in the noisy input, define the star cores.
    reference = _luma(target)
    contrast = _contrast(reference)
    peaks = (reference == F.max_pool2d(reference, 3, 1, 1)) & (contrast > 0.04)
    return peaks.to(target.dtype), contrast


def _color_errors(diff):
    y = _luma(diff)
    return y, (diff[:, ::2] - y).abs().mean(_DIMS)


def _components(diff, target):
    """Legacy full-image training keeps its original contrast objective."""
    y, chroma = _color_errors(diff)
    peaks, _ = _reference_peaks(target)
    mask = F.max_pool2d(peaks, 3, 1, 1)
    stars = (_contrast(y).abs() * mask).sum(_DIMS) / mask.sum(_DIMS).clamp_min(1)
    return y.abs().mean(_DIMS), chroma, stars


def _mean3(y):
    return F.avg_pool2d(y, 3, stride=1, padding=1, count_include_pad=False)


def _joint_stars(y_error, target, prior):
    """Measure stellar shape and background-subtracted aperture brightness per crop."""
    with torch.no_grad():
        ref = _luma(target)
        inner = _mean3(ref)
        background = _mean7(ref)
        # Difference of 3x3 and surrounding 40-pixel ring means. Ignore incomplete rings.
        signal = (inner - background) * (49 / 40)
        peaks = inner == F.max_pool2d(inner, 3, 1, 1)
        # A lone hot pixel has only 1/9 of its peak in the aperture average.
        peak = F.max_pool2d(ref, 3, 1, 1) - background
        noise = (ref - inner).abs().clamp_max(0.08).mean(_DIMS, keepdim=True)
        # Source support admits faint stars; strong reference detections can recover
        # stars missing from the light mask. Never route on the learned gate itself.
        threshold = (noise * (3.0 - 1.5 * prior)).clamp_min(0.003)
        supported = peaks & (signal > threshold) & (signal > 0.16 * peak)
        weight = supported * (0.25 + 0.75 * prior)
        weight[:, :, :3] = weight[:, :, -3:] = 0
        weight[:, :, :, :3] = weight[:, :, :, -3:] = 0
        count = weight.sum(_DIMS).clamp_min(1)
        # Cap the relative boost so near-black pixels cannot dominate a crop.
        weight = weight * (1 + 0.025 / signal.clamp_min(0.025))

    background_error = _mean7(y_error)
    shape = (_mean3((y_error - background_error).abs()) * weight).sum(_DIMS) / count
    # Keep the signed residual differentiable even if a star has disappeared.
    delta = (_mean3(y_error) - background_error) * (49 / 40)
    aperture = ((delta.abs() + 0.5 * (-delta).relu()) * weight).sum(_DIMS) / count
    return shape, aperture


# Relative priorities for luminance, chroma, multiscale structure and edges.
_PRIORITIES = {
    "sky": (1.0, 1.5, 0.1, 0.05),
    "nebula": (1.0, 1.0, 0.75, 0.5),
    "stars": (0.75, 1.5, 0.4, 0.25),
}
_DIMS = (1, 2, 3)


@lru_cache
def _aperture(device):
    # Zeroth and first moments about each pixel in a 5x5 aperture.
    axis = torch.arange(-2, 3, dtype=torch.float32, device=device)
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    return torch.stack((torch.ones_like(x), x, y))[:, None]


def _photometry(y, contrast, mask, peaks):
    def moments(excess):
        sums = F.conv2d(excess.relu() * mask, _aperture(y.device), padding=2)
        flux = sums[:, :1]
        # Limit the sensitivity of the centroid when a star disappears.
        return flux, sums[:, 1:] / flux.clamp_min(0.04)

    # Subtract the same local reference background from prediction and truth.
    predicted, center = moments(contrast + y)
    reference, origin = moments(contrast)
    cores = peaks * mask
    count = cores.sum(_DIMS).clamp_min(1)
    flux = ((predicted - reference).abs() * cores).sum(_DIMS) / count
    centroid = ((center - origin).abs() * cores).sum(_DIMS) / count
    return flux, centroid


def _expert_loss(raw, source, target, args):
    """Supervise the raw correction where applicable; discourage edits elsewhere."""
    rgb, mask = source[:, :3], source[:, 3:]
    mass = mask.sum(_DIMS).clamp_min(1)
    diff = raw - target
    y = _luma(diff)
    color = diff[:, ::2] - y
    luma = (y.abs() * mask).sum(_DIMS) / mass
    chroma = (color.abs() * mask).sum(_DIMS) / (2 * mass)
    protect = ((raw - rgb).abs() * (1 - mask)).mean(_DIMS)

    # Compare local contrast using only samples in the same layer, including
    # at mask boundaries. A flat offset has no structure or edge cost.
    weighted = y * mask

    def detail(size):
        local = F.avg_pool2d(weighted, size, 1, size // 2)
        support = F.avg_pool2d(mask, size, 1, size // 2)
        return (y - local / support.clamp_min(1e-6)).abs()

    broad = detail(7)
    structure = ((detail(3) + broad) * mask).sum(_DIMS) / (2 * mass)
    dx = y.diff(dim=3).abs() * torch.minimum(mask[..., 1:], mask[..., :-1])
    dy = y.diff(dim=2).abs() * torch.minimum(mask[:, :, 1:], mask[:, :, :-1])
    gradient = (dx.sum(_DIMS) + dy.sum(_DIMS)) / (2 * mass)
    peaks, contrast = _reference_peaks(target)
    cores = mask * F.max_pool2d(peaks, 3, 1, 1)
    star = (broad * cores).sum(_DIMS) / cores.sum(_DIMS).clamp_min(1)

    wy, wc, ws, wg = _PRIORITIES[args.task]
    loss = (wy * luma + wc * args.chroma_weight * chroma + ws * structure +
            wg * gradient + args.star_weight * star + protect)
    terms = dict(luma=luma, chroma=chroma, structure=structure, gradient=gradient,
                 star=star, protect=protect, coverage=mask.mean(_DIMS))
    if args.task == "sky":
        # Penalize coherent color casts in 8x8 blocks, not the actual sky color.
        bias = F.avg_pool2d(color * mask, 8)
        background = bias.abs().sum(_DIMS) * (8 * 8) / (2 * mass)
        terms["background"] = background
        loss = loss + args.chroma_weight * background
    elif args.task == "stars":
        flux, centroid = _photometry(y, contrast, mask, peaks)
        terms.update(flux=flux, centroid=centroid)
        loss = loss + 0.2 * flux + 0.1 * centroid
    terms["loss"] = loss
    return terms


def _low_frequency(diff):
    """RGB bias and slope mismatch on smooth structures, not raw pixel fluctuations."""
    errors = []
    # A single block cancels opposite sides of a ramp and cannot measure its slope.
    limit = min(diff.shape[-2:]) // 2
    for scale in (min(8, limit), 32, 128):
        if scale > limit:
            break
        coarse = F.avg_pool2d(diff, scale, ceil_mode=True, count_include_pad=False)
        error = coarse.abs().mean(_DIMS)
        for axis in (2, 3):
            if coarse.size(axis) > 1:
                error = error + 0.5 * coarse.diff(dim=axis).abs().mean(_DIMS)
        errors.append(error)
    return sum(errors) / len(errors)


def _transition_error(diff, target):
    """RMS slope mismatch emphasizes rare false edges in otherwise smooth RGB regions."""
    error = F.avg_pool2d(diff, 4)
    reference = F.avg_pool2d(target, 4)
    total = 0
    for axis in (2, 3):
        slope = reference.diff(dim=axis)
        smooth = 1 / (1 + (slope / 0.015).square())
        total = total + (smooth * error.diff(dim=axis).square()).mean(_DIMS)
    return (0.5 * total + 1e-8).sqrt() - 1e-4


def _joint_terms(proposal, target, diff, args, terms):
    # Penalize excursions before the shoulder, where large corrections still have a gradient.
    clipping = proposal_penalty(proposal, target).mean(_DIMS)
    low_freq = _low_frequency(diff)
    transition = _transition_error(diff, target)
    terms.update(low_freq=low_freq, clipping=clipping, transition=transition)
    terms["loss"] = terms["loss"] + args.low_freq_weight * (low_freq + transition) + clipping


def _epoch(model, loader, device, args, epoch, optimizer=None, optimization=None, *, phase="train", offset=0, steps=None):
    training = optimizer is not None
    model.train(training)
    expert = args.task in EXPERTS
    bf16 = False
    if training and args.task != "full" and device.type == "cuda":
        with torch.cuda.device(device):
            bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    totals = None
    preview = None
    with torch.set_grad_enabled(training):
        report = os.environ.get("ASTROPHOTONET_PROGRESS") == "1"
        last_update = 0
        for step, (source, target, auxiliary) in enumerate(loader, 1):
            source, target = source.to(device), target.to(device)
            accumulation = args.accumulate if args.task in ("v5", "v6") else 1
            if training and (step - 1) % accumulation == 0:
                optimizer.zero_grad(set_to_none=True)
            if args.task == "v5":
                style_only = bool(auxiliary[3].all())
                auxiliary = tuple(t.to(device) for t in auxiliary)
                seed = (args.seed + (epoch - 1) * len(loader) + step) if training else None
                knobs = strengths_for(source, seed)
                scene = model.encode(auxiliary[0])
            if args.task == "joint":
                thumb, reference = (image.to(device) for image in auxiliary)
                controls = model.tone(thumb) if model.tone is not None else None
                mapped = apply_tone(thumb, controls) if controls is not None else thumb
                tone_error = (mapped - reference).abs().mean(_DIMS)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                if args.task == "v5":
                    prediction, proposal = model(source, scene, auxiliary[2], knobs)
                elif args.task == "v6":
                    frame, thumb, reference, confidence, box = (t.to(device) for t in auxiliary)
                    outputs = model(source, frame=frame, thumb=thumb, box=box, return_tone=True,
                                    return_baseline=True, return_proposal=bool(args.clipping_weight))
                    prediction, mapped, baseline = outputs[:3]
                    proposal = outputs[3] if args.clipping_weight else None
                    del outputs
                elif args.task == "joint":
                    prediction, proposal = model(source, controls=controls, return_proposal=True)
                else:
                    prediction = model(source).float()
            if args.task == "v5":
                terms = objective(source, target, prediction, proposal, auxiliary, scene, knobs, args, style_only)
                diff = prediction - target
            elif args.task == "v6":
                terms = v6_objective(source, target, prediction, confidence, mapped, reference, args,
                                         baseline=baseline, proposal=proposal)
                diff = prediction - target
            elif expert:
                terms = _expert_loss(prediction, source, target, args)
            else:
                diff = prediction - target
                if args.task == "joint":
                    y_error, color = _color_errors(diff)
                    y = y_error.abs().mean(_DIMS)
                    shape, aperture = _joint_stars(y_error, target, source[:, 5:6])
                    psf = psf_loss(prediction, target, source[:, 14:15])
                    stars = 0.5 * (shape + aperture) + psf
                else:
                    y, color, stars = _components(diff, target)
                loss = y + args.chroma_weight * color + args.star_weight * stars
                terms = dict(loss=loss, luma=y, chroma=color, star=stars)
                if args.task == "joint":
                    terms.update(star_shape=shape, star_aperture=aperture, psf=psf)
                    _joint_terms(proposal, target, diff, args, terms)
                    fine, diffuse, base = band_errors(y_error)
                    wavelet = fine + diffuse + base
                    terms.update(wavelet=wavelet, fine=fine, diffuse=diffuse, base=base)
                    terms["tone"] = tone_error
                    terms["loss"] = terms["loss"] + args.wavelet_weight * wavelet + args.tone_weight * tone_error
            loss = terms["loss"]
            if training:
                start = (step - 1) // accumulation * accumulation
                if optimization:
                    if step == start + 1:
                        optimization.observe(terms)
                    if optimization.balance_ratio:
                        loss = optimization.balanced_loss(terms)
                        terms["optimized_loss"] = loss
                (loss.mean() / min(accumulation, len(loader) - start)).backward()
                if step % accumulation == 0 or step == len(loader):
                    if optimization:
                        optimization.step(optimizer)
                    else:
                        optimizer.step()
            with torch.no_grad():
                rgb = source[:, :3]
                if expert:
                    # Report the same single-expert result as fusion at strength 1.
                    prediction = rgb + source[:, 3:] * (prediction - rgb)
                    diff = prediction - target
                terms["mae"] = diff.abs().mean() * len(source)
                if not training:
                    terms["baseline"] = (rgb - target).abs().mean() * len(source)
                    if preview is None:
                        preview = rgb[0], prediction[0], target[0]
                stats = torch.stack([v.sum() for v in terms.values()])
                if totals is None:
                    totals = stats
                else:
                    totals += stats
                if report and (step == len(loader) or time.monotonic() - last_update >= 1):
                    print(f"progress {epoch} {phase} {offset + step} {steps or len(loader)} {loss.mean().item():.7g}",
                          file=sys.stderr, flush=True)
                    last_update = time.monotonic()
    prefix = "train" if training else "val"
    values = (totals / len(loader.dataset)).tolist()
    record = dict(zip((f"{prefix}_{key}" for key in terms), values))
    if optimization:
        record.update(optimization.diagnostics())
    if not training:
        record["baseline_val_mae"] = record.pop("val_baseline")
    return record, preview


def _initialize_v5(model, path, width, val_fields):
    """Transfer model weights, never the old optimizer, ranking or training split."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    arch = state.get("architecture")
    if (arch not in (JOINT, V5) or state.get("width") != width
            or state.get("preprocessing") != PNG_PREPROCESSING
            or state.get("mask_version") != MASK_VERSION
            or state.get("settings", {}).get("band_mode") != "RGB"):
        raise ValueError("init_from requires a matching-width V4 or V5 RGB checkpoint")
    settings = state["settings"]
    model.initialize(state)
    return _ancestry(settings, val_fields)


def _ancestry(settings, val_fields):
    seen = sorted(set(settings["train"] + settings.get("ancestor_train", [])))
    overlap = {png_field(Path(p.replace("\\", "/"))) for p in seen} & set(val_fields)
    if overlap:
        raise ValueError(f"init_from trained on validation fields: {', '.join(sorted(overlap))}")
    return seen, sorted(set(settings["val"] + settings.get("ancestor_val", [])))


def _relocate_pairs(settings, checkpoint):
    """Rebase a moved runs/<name>/ checkpoint's missing res/ paths, not external data."""
    run = checkpoint.resolve().parent
    if run.parent.name != "runs" or not settings.get("train"):
        return
    root = run.parent.parent
    old = next((p for p in Path(settings["train"][0]).parents if p.name == "res"), None)
    if old is None or old == root / "res" or old.exists() or not (root / "res").is_dir():
        return

    def relocate(value):
        path = Path(value)
        return str(root / "res" / path.relative_to(old)) if path.is_relative_to(old) else value

    for key in ("train", "val", "style_pairs", "ancestor_train", "ancestor_val"):
        if key in settings:
            settings[key] = [relocate(p) for p in settings[key]]
    if "grades" in settings:
        settings["grades"] = {relocate(p): grade for p, grade in settings["grades"].items()}


def _upgrade_v6(state, model):
    # The new spatial adapter follows the old adapters, but precedes the
    # backbone optimizer group. Preserve every existing AdamW parameter id.
    groups = state["optimizer"]["param_groups"]
    start = sum(len(g["params"]) for g in groups)
    for index, (key, parameter) in enumerate(model.spatial.named_parameters()):
        state["weights"]["spatial." + key] = parameter.detach()
        groups[0]["params"].append(start + index)


def _ema_checkpoint(checkpoint):
    # EMA is an inference/transfer artifact; its weights must never be paired
    # with the live network's AdamW moments.
    fields = ("architecture", "preprocessing", "settings", "task", "mask_version", "width", "epoch", "metrics")
    return dict(weights=checkpoint["ema"], **{k: checkpoint[k] for k in fields})


def _validate_fields(model, loaders, device, args, epoch, phase="val"):
    """Give each sky field one vote, regardless of frame size or repeat captures."""
    if len(loaders) == 1:
        return _epoch(model, next(iter(loaders.values())), device, args, epoch, phase=phase)
    totals, by_field, preview = {}, {}, None
    steps = sum(map(len, loaders.values()))
    offset = 0
    for field, loader in loaders.items():
        scores, sample = _epoch(model, loader, device, args, epoch, phase=phase, offset=offset, steps=steps)
        offset += len(loader)
        if preview is None:
            preview = sample
        for key, value in scores.items():
            totals[key] = totals.get(key, 0.) + value / len(loaders)
        by_field[f"val_field_{field}_loss"] = scores["val_loss"]
        by_field[f"val_field_{field}_mae"] = scores["val_mae"]
    return totals | by_field, preview


def train_png(args) -> None:
    if args.patch % 8 or min(args.epochs, args.steps, args.patch, args.batch, args.val_patches) < 1:
        raise ValueError("training sizes must be positive and --patch must be divisible by 8")
    train_fields = [png_field(p) for p in args.train]
    val_fields = [png_field(p) for p in args.val]
    overlap = set(train_fields) & set(val_fields)
    if overlap:
        raise ValueError(f"sky-field leakage between train and validation: {', '.join(sorted(overlap))}")
    architecture = _architecture(args.task)
    previous = _checkpoint(args.resume, args.task) if args.resume else None
    if previous:
        _relocate_pairs(previous["settings"], args.resume)
    width = previous["width"] if args.width is None else args.width
    if width < 1:
        raise ValueError("width must be positive")
    # Only comparable validation scores may compete for the same best checkpoint.
    settings = dict(train=[str(p.resolve()) for p in args.train], val=[str(p.resolve()) for p in args.val],
                    width=width, patch=args.patch, val_patches=args.val_patches, seed=args.seed,
                    chroma_weight=args.chroma_weight, star_weight=args.star_weight)
    if args.task in ("joint", "v5", "v6"):
        settings.update(low_freq_weight=args.low_freq_weight, wavelet_weight=args.wavelet_weight, tone_weight=args.tone_weight,
                        band_mode=png_band(args.train[0]))
        if previous and previous["architecture"] in (LEGACY_JOINT, ASTRO_JOINT):
            previous["settings"]["wavelet_weight"] = args.wavelet_weight
        if previous and previous["architecture"] in (LEGACY_JOINT, ASTRO_JOINT, WAVELET_JOINT):
            previous["settings"]["tone_weight"] = args.tone_weight
    style = set()
    if args.task == "v5":
        style = {p.resolve() for p in args.style_pairs}
        settings["style_pairs"] = sorted(map(str, style))
    if args.task == "v6":
        if previous and ("optimizer" not in previous or "history" not in previous):
            raise ValueError("use --init-from, not --resume, for V6 inference weights")
        settings.update(grades=args.grades, disable=sorted(set(args.disable)))
        settings.update({k: getattr(args, k) for k in V6_DEFAULTS if k != "grad_interval" or args.balance_ratio})
        if previous:
            for key in ("sky_bias_weight", "ring_weight", "continuity_weight", "wavelet_guard",
                        "clipping_weight", "continuity_max_scale", "balance_ratio", "slope_preserve", "nebula_weight"):
                previous["settings"].setdefault(key, V6_DEFAULTS[key])
        if previous and previous["architecture"] == V6_LEGACY:
            for key in V6_DEFAULTS:
                if key in settings:
                    previous["settings"][key] = settings[key]
    if args.task in ("v5", "v6"):
        settings.update(stage=args.stage, accumulate=args.accumulate, batch=args.batch, steps=args.steps,
                        ancestor_train=[], ancestor_val=[])
        if previous:
            for key in ("ancestor_train", "ancestor_val"):
                settings[key] = previous["settings"][key]
    if previous and previous["settings"] != settings:
        changed = sorted(k for k in previous["settings"].keys() | settings.keys()
                         if previous["settings"].get(k) != settings.get(k))
        raise ValueError(f"resume settings differ: {', '.join(changed)}")
    same_run = previous is not None and args.resume.resolve() == (args.run / "last.pt").resolve()
    if args.run.exists() and not same_run:
        raise ValueError("choose a new run directory or resume its last.pt")
    device = get_device(args.device)
    print(f"PNG {args.task} training on {device}: train={train_fields}, validation={val_fields}", file=sys.stderr, flush=True)
    torch.manual_seed(args.seed)
    if args.task == "v6":
        if previous:
            model = AstroPhotoNet(width)
        else:
            model = load_v6(args.init_from)
            model.legacy_details = False
            if model.width != width:
                raise ValueError("init_from requires a matching V6 width")
            settings["ancestor_train"], settings["ancestor_val"] = _ancestry(model.png_settings, val_fields)
        model.disabled = frozenset(args.disable)
        model.wavelet_guard = args.wavelet_guard
        model.slope_preserve = args.slope_preserve
    else:
        model = _restorer(width, architecture)
    if args.task == "v5":
        if args.init_from and not previous:
            settings["ancestor_train"], settings["ancestor_val"] = _initialize_v5(
                model, args.init_from, width, val_fields)
        model.set_stage(args.stage)
    model.to(device)
    def pairs(paths, training):
        return [PngPair(p, args.patch, training, task=args.task, style=p.resolve() in style,
                        grade=args.grades[str(p.resolve())] if args.task == "v6" else "A") for p in paths]

    fit = pairs(args.train, True)
    holdout = pairs(args.val, False)
    crops = Patches(fit, args.patch, args.steps * args.batch, args.seed, True)
    training = DataLoader(crops, batch_size=args.batch)
    decoder = args.task == "v6" and args.stage in ("decoder", "decoder2")
    fields = {}
    for field, pair in zip(val_fields, holdout):
        fields.setdefault(field if decoder else "all", []).append(pair)
    validation = {field: DataLoader(Patches(pairs, args.patch, args.val_patches, args.seed, False),
                                    batch_size=args.batch) for field, pairs in fields.items()}
    if decoder:
        # Freeze the shared scene encoder too: a frozen grade head alone still
        # changes color when the upstream embedding changes.
        model.requires_grad_(False)
        depth = 2 if args.stage == "decoder2" else 1
        trainable = model.up[-depth:]
        trainable.requires_grad_(True)
        optimizer = torch.optim.AdamW(trainable.parameters(), lr=args.lr)
    elif args.task == "v6":
        backbone = set(model.backbone())
        groups = [dict(params=[p for p in model.parameters() if p not in backbone])]
        if args.stage == "adapter":
            for p in backbone:
                p.requires_grad_(False)
        else:
            ratio = 1 / 3 if args.stage == "joint" else 0.3
            groups.append(dict(params=list(model.backbone()), lr=args.lr * ratio, lr_ratio=ratio))
        optimizer = torch.optim.AdamW(groups, lr=args.lr)
    else:
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    history = []
    optimization = None
    legacy_v6 = args.task == "v6" and previous is not None and previous["architecture"] == V6_LEGACY
    if previous:
        if legacy_v6:
            _upgrade_v6(previous, model)
        if args.task == "joint" and previous["architecture"] != JOINT:
            # Each generation appends a module. Install only those absent in
            # the saved generation; keep strict checks and AdamW order for the rest.
            params = previous["optimizer"]["param_groups"][0]["params"]
            start = JOINT_VERSIONS.index(previous["architecture"])
            for module in ("astro", "wavelet", "tone")[start:]:
                for name, parameter in getattr(model, module).named_parameters():
                    previous["weights"][f"{module}.{name}"] = parameter.detach()
                    params.append(len(params))
        model.load_state_dict(previous["weights"])
        optimizer.load_state_dict(previous["optimizer"])
        if args.override_lr and args.task != "v6":
            for group in optimizer.param_groups:
                group["lr"] = args.lr * group.get("lr_ratio", 1)
        history = previous["history"]
    if args.task == "v6":
        optimization = Optimization(model, args, None if legacy_v6 else previous)
    ema = optimization.ema if optimization else None
    ema_best = min((row for row in history if "ema_val_loss" in row),
                   key=lambda row: row["ema_val_loss"], default=None)
    saved_average = None
    if ema_best:
        if ema_best == history[-1]:
            saved_average = _ema_checkpoint(previous)
        else:
            saved_average = _checkpoint(args.resume.parent / "best_ema.pt", args.task)
            if saved_average["metrics"] != ema_best:
                raise ValueError("best_ema.pt does not match the validation history in the resume checkpoint")
    del previous
    # Retain epoch numbering and AdamW state from older joint checkpoints,
    # but never select best.pt or early-stop against a different objective.
    comparable = history
    if args.task == "v6":
        comparable = (row for row in history if "optimizer_updates" in row)
    if args.task == "joint" and history:
        comparable = (row for row in history if "val_tone" in row)
        if "val_tone" not in history[-1]:
            print("New global tone objective: restarting validation ranking and patience", file=sys.stderr)
    best = min(comparable, key=lambda r: r["val_loss"], default=None)
    if best:
        best_path = args.resume if best == history[-1] else args.resume.parent / "best.pt"
        if best_path != args.resume and _checkpoint(best_path, args.task)["metrics"] != best:
            raise ValueError("best.pt does not match the validation history in the resume checkpoint")
    args.run.mkdir(parents=True, exist_ok=same_run)
    if saved_average and (not same_run or ema_best == history[-1]):
        _save_checkpoint(args.run / "best_ema.pt", saved_average)
    del saved_average
    if best and best_path.resolve() != (args.run / "best.pt").resolve():
        tmp = args.run / "best.pt.tmp"
        shutil.copyfile(best_path, tmp)
        tmp.replace(args.run / "best.pt")
    if decoder:
        if not history:
            baseline, _ = _validate_fields(model, validation, device, args, 0)
        else:
            baseline = history[-1]["initial_validation"]
    with (args.run / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        for record in history:
            metrics.write(json.dumps(record) + "\n")
        for epoch in range(len(history) + 1, len(history) + args.epochs + 1):
            crops.epoch = epoch - 1
            train_stats, _ = _epoch(model, training, device, args, epoch, optimizer, optimization)
            val_stats, preview = _validate_fields(model, validation, device, args, epoch)
            record = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], **train_stats, **val_stats)
            if optimization:
                record["optimizer_updates"] = optimization.schedule.updates
            if decoder:
                record["initial_validation"] = baseline
            if ema is not None:
                averaged, _ = _validate_fields(ema, validation, device, args, epoch, phase="ema")
                record.update({"ema_" + k: v for k, v in averaged.items() if k.startswith("val_")})
            if os.environ.get("ASTROPHOTONET_PROGRESS") == "1":
                print(f"progress {epoch} save 0 1", file=sys.stderr, flush=True)
            msg = json.dumps(record, allow_nan=False)
            history.append(record)
            checkpoint = dict(architecture=architecture, preprocessing=PNG_PREPROCESSING, settings=settings,
                              width=width, epoch=epoch, weights=model.state_dict(), optimizer=optimizer.state_dict(),
                              history=history, metrics=record)
            if args.task != "full":
                checkpoint.update(task=args.task, mask_version=MASK_VERSION)
            if optimization:
                checkpoint.update(optimization.state_dict())
            if ema is not None and (ema_best is None or record["ema_val_loss"] < ema_best["ema_val_loss"]):
                ema_best = record
                _save_checkpoint(args.run / "best_ema.pt", _ema_checkpoint(checkpoint))
            save_progress(args.run, history, *preview)
            _save_checkpoint(args.run / "last.pt", checkpoint)
            if best is None or record["val_loss"] < best["val_loss"]:
                best = record
                _save_checkpoint(args.run / "best.pt", checkpoint)
            metrics.write(msg + "\n")
            metrics.flush()
            print(msg, flush=True)
            improved = max(best["epoch"], ema_best["epoch"]) if ema_best else best["epoch"]
            if args.patience and epoch - improved >= args.patience:
                print(f"Early stop: last validation improvement at epoch {improved}", file=sys.stderr)
                break
