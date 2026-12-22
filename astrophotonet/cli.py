import argparse
import json
import sys
from pathlib import Path

import torch

from .data import prepare_pair
from .images import PREPROCESSING, preprocess, read_finished, read_linear, write_finished
from .superres import ITERATIONS, SCALES
from .denoise import load_denoiser, predict_png, train_png
from .evaluation import evaluate
from .model import check_tile, load_model, predict_tiled
from .masks import EXPERTS, load_masks
from .postprocess import POSTPROCESSING, coverage_feather, protect_compact_sources
from .stack import stack_rgb
from .train_config import add_training_arguments, resolve_training_args
from .training import get_device, train
from .v5 import KNOBS, PRESETS
from .v6 import controls as v6_controls
from . import v7_train, v72, v72_pairs


def _decompose(args) -> None:
    from .layers import export_layers

    print(json.dumps(export_layers(args.source, args.output)))


def _stack(args) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stack_rgb(args.lights, args.calibration, args.output, args.bin)


def _prepare(args) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    prepare_pair(args.source, args.target, args.output, args.field, args.align, args.max_side)


def _train(args) -> None:
    train(resolve_training_args(args))


def _train_png(args) -> None:
    train_png(resolve_training_args(args))


def _masks(args) -> None:
    for pair in args.pairs:
        load_masks(pair / "light.png", refresh=args.refresh)
        print(f"Masks ready: {pair}")


def _fuse(args) -> None:
    from .fusion import fuse_image
    models = {task: getattr(args, task) for task in EXPERTS if getattr(args, task)}
    strengths = {task: getattr(args, task + "_strength") for task in EXPERTS}
    for task in EXPERTS:
        if strengths[task] is None:
            strengths[task] = float(task in models)
    if not models:
        raise ValueError("specify at least one expert checkpoint with --sky, --nebula or --stars")
    fuse_image(args.source, args.output, models, strengths, get_device(args.device), args.tile, args.halo)


def _migrate_v6(args) -> None:
    from .v6.migration import migrate
    migrate(args.source, args.output)


def _diagnose_png(args) -> None:
    from .v6.diagnostics import diagnose
    diagnose(args)


def _compare_png(args) -> None:
    from .comparison import compare
    compare(args)


def _sr_flags(parser, standalone=False):
    parser.add_argument("--scale" if standalone else "--upscale", dest="upscale", type=float,
                        choices=SCALES, default=2 if standalone else 1)
    parser.add_argument("--quality", choices=ITERATIONS, default="pro", help="AstroSR preset (default pro)")


def _check_images(args, *, png):
    if args.source.resolve() == args.output.resolve() or (
            args.output.exists() and args.source.samefile(args.output)):
        raise ValueError("choose an output different from the input image")
    if png:
        if args.source.suffix.lower() != ".png" or args.output.suffix.lower() != ".png":
            raise ValueError("expected RGB PNG input and PNG output")
        with args.source.open("rb") as f:
            header = f.read(26)
        if (not header.startswith(b"\x89PNG\r\n\x1a\n") or len(header) != 26
                or header[24] not in (8, 16) or header[25] != 2):
            raise ValueError("expected an 8/16-bit RGB PNG")


def _superres(args) -> None:
    from .superres.engine import write_upscaled
    _check_images(args, png=True)
    device = get_device(args.device)
    write_upscaled(args.output, read_finished(args.source), args.upscale, args.quality, device)


def _denoise(args) -> None:
    v6 = args.task in ("v6", "v7", "v7.1", "v7.2")
    jpeg = v6 and args.task != "v6" and args.source.suffix.lower() in (".jpg", ".jpeg")
    _check_images(args, png=not jpeg and (v6 or args.upscale != 1))
    if jpeg and args.output.suffix.lower() != ".png":
        raise ValueError("V7 requires PNG output")
    device = get_device(args.device)
    print(f"Denoising on {device}", file=sys.stderr)
    if args.siril_profile and args.task != "v7.2":
        raise ValueError("--siril-profile requires --task v7.2")
    knobs, presets = (v6_controls.KNOBS, v6_controls.PRESETS) if v6 else (KNOBS, PRESETS)
    supplied = {k for k in set(KNOBS) | set(v6_controls.KNOBS) if getattr(args, k) is not None}
    if (args.preset and args.preset not in presets) or supplied.difference(knobs) or (args.disable and args.task != "v6"):
        raise ValueError(f"unsupported preset or controls for {args.task}")
    model = load_denoiser(args.checkpoint, device, task=args.task)
    if args.siril_profile:
        model.siril_profile = args.siril_profile
    strengths = None
    if args.preset or supplied:
        defaults = presets[args.preset or "natural"]
        if v6 and model.legacy_details and "protect" not in supplied:
            knobs = knobs[:-1]  # Let the legacy model resolve its eight-control contract.
        strengths = tuple(getattr(args, key) if key in supplied else default
                          for key, default in zip(knobs, defaults))
    if args.disable:
        model.disabled = model.disabled.union(args.disable)
    result = predict_png(model, args.source, device, args.tile, args.halo, strengths=strengths)
    if args.task == "v7.2" and model.diagnostics is not None:
        print(json.dumps(dict(profile=model.siril_profile, **model.diagnostics)), file=sys.stderr)
    if args.upscale == 1:
        write_finished(args.output, result)
    else:
        from .superres.engine import write_upscaled
        del model
        write_upscaled(args.output, result, args.upscale, args.quality, device)


def _infer(args) -> None:
    device = get_device(args.device)
    print(f"Inference on {device}", file=sys.stderr)
    model = load_model(args.checkpoint, device)
    inputs, valid = preprocess(read_linear(args.source))
    result = predict_tiled(model, inputs, device, args.tile, args.halo)
    baseline = inputs[..., 3:]
    protect_compact_sources(result, baseline, valid)
    fade = coverage_feather(valid)
    if fade is not None:
        result *= fade[..., None]
    write_finished(args.output, result)
    if args.baseline:
        if fade is not None:
            baseline *= fade[..., None]
        write_finished(args.baseline, baseline)


def _export(args) -> None:
    check_tile(args.tile, args.halo)
    if args.output.suffix.lower() != ".onnx":
        raise ValueError("ONNX output path must end in .onnx")
    import onnx
    device = torch.device("cpu")
    model = load_model(args.checkpoint, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (torch.zeros((1, 6, args.tile, args.tile)),), str(args.output), input_names=["image"],
                      output_names=["enhanced"], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(args.output))
    meta = {"architecture": model.model.architecture, "preprocessing": PREPROCESSING, "layout": "NCHW float32",
            "postprocessing": POSTPROCESSING,
            "input": {"name": "image", "shape": [1, 6, args.tile, args.tile], "channels": ["log_R", "log_G", "log_B", "sRGB_R", "sRGB_G", "sRGB_B"]},
            "output": {"name": "enhanced", "shape": [1, 3, args.tile, args.tile], "space": "sRGB", "range": [0, 1]},
            "tiling": {"tile": args.tile, "halo": args.halo, "core_stride": args.tile - 2 * args.halo, "image_border_padding": "edge"}}
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _tile_flags(parser) -> None:
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--halo", type=int, default=96)


def _web(args) -> None:
    from .web import serve
    serve(args.config, args.data_root, args.runs, args.port)


def main() -> None:
    cli = argparse.ArgumentParser(prog="astrophotonet", description="AstroPhotoNet · Deep-sky image restoration, training and diagnostics")
    cmds = cli.add_subparsers(dest="command", required=True)

    stack = cmds.add_parser("stack-rgb", help="make a linear RGB FITS from mono RGB lights and matching master calibration ZIPs")
    stack.add_argument("--lights", type=Path, required=True)
    stack.add_argument("--calibration", type=Path, required=True)
    stack.add_argument("--output", type=Path, required=True)
    stack.add_argument("--bin", type=int, default=1, help="downsample calibrated subframes by an integer factor before registration")
    stack.set_defaults(run_command=_stack)

    prep = cmds.add_parser("prepare", help="prepare a linear FITS and its finished sRGB target as one training pair")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--target", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--field", required=True, help="same sky field must have the same ID even across different nights and instruments")
    prep.add_argument("--align", action="store_true", help="match stars and warp the linear source into the target pixel grid")
    prep.add_argument("--max-side", type=int, help="optionally downsample the target grid to this longest side")
    prep.set_defaults(run_command=_prepare)

    fit = cmds.add_parser("train", argument_default=argparse.SUPPRESS,
                          help="train on prepared pairs and compare to the fixed baseline on held-out fields")
    add_training_arguments(fit)
    fit.set_defaults(run_command=_train)

    png = cmds.add_parser("train-png", argument_default=argparse.SUPPRESS,
                          help="train an RGB denoiser on aligned light.png / truth.png directories")
    add_training_arguments(png, png=True)
    png.set_defaults(run_command=_train_png)

    isp = cmds.add_parser("train-v7", help="fit the V7 warm ISP on aligned RGB PNG pairs with V6.5 frozen")
    v7_train.add_arguments(isp)
    isp.set_defaults(run_command=v7_train.train)

    candidates = cmds.add_parser("siril-pairs", help="review bundled ISP candidates and publish selected RGB training pairs")
    v72_pairs.add_arguments(candidates)
    candidates.set_defaults(run_command=v72_pairs.run)

    masks = cmds.add_parser("masks", help="prepare input-only expert masks for PNG pair directories")
    masks.add_argument("pairs", type=Path, nargs="+", metavar="PAIR")
    masks.add_argument("--refresh", action="store_true", help="recompute even when cached masks are current")
    masks.set_defaults(run_command=_masks)

    fuse = cmds.add_parser("fuse", help="blend one or more trained experts on a stretched RGB image")
    fuse.add_argument("--source", type=Path, required=True)
    fuse.add_argument("--output", type=Path, required=True)
    for task in EXPERTS:
        fuse.add_argument("--" + task, type=Path, metavar="CHECKPOINT")
        fuse.add_argument("--" + task + "-strength", type=float, help="0 to 1 (default 1 for supplied models)")
    fuse.add_argument("--device", default="auto")
    _tile_flags(fuse)
    fuse.set_defaults(run_command=_fuse)

    migration = cmds.add_parser("migrate-v6", help="convert a V4 RGB checkpoint to V6 inference weights")
    migration.add_argument("--source", type=Path, required=True)
    migration.add_argument("--output", type=Path, required=True)
    migration.set_defaults(run_command=_migrate_v6)

    sr = cmds.add_parser("superres", help="offline single-image RGB PNG upscaling without model weights")
    sr.add_argument("--source", type=Path, required=True)
    sr.add_argument("--output", type=Path, required=True)
    sr.add_argument("--device", default="auto")
    _sr_flags(sr, standalone=True)
    sr.set_defaults(run_command=_superres)

    denoise = cmds.add_parser("denoise", help="restore a stretched RGB image with a train-png checkpoint")
    denoise.add_argument("--source", type=Path, required=True)
    denoise.add_argument("--checkpoint", type=Path, required=True)
    denoise.add_argument("--task", choices=("full", "joint", "v5", "v6", "v7", "v7.1", "v7.2"), default="full")
    denoise.add_argument("--siril-profile", choices=v72.PROFILES, help="V7.2 built-in ISP recipe (default balanced)")
    _sr_flags(denoise)
    denoise.add_argument("--preset", choices=sorted(PRESETS.keys() | v6_controls.PRESETS.keys()),
                         help="V5/V6/V7 adjustment preset (default natural)")
    denoise.add_argument("--disable", nargs="+", choices=v6_controls.BRANCHES, help="ablate V6 branches")
    for knob in sorted(set(KNOBS) | set(v6_controls.KNOBS)):
        help_text = ("V6 faint-star protection independent of shrink, in [0, 1]" if knob == "protect"
                     else f"{knob} strength in [0, 1]")
        denoise.add_argument("--" + knob.replace("_", "-"), type=float, help=help_text)
    denoise.add_argument("--output", type=Path, required=True)
    denoise.add_argument("--device", default="auto")
    _tile_flags(denoise)
    denoise.set_defaults(halo=None)
    denoise.set_defaults(run_command=_denoise)

    evaluate_png = cmds.add_parser("evaluate-png", help="compare full test fields with the light baseline")
    evaluate_png.add_argument("--pairs", type=Path, required=True, nargs="+")
    evaluate_png.add_argument("--checkpoint", type=Path, required=True)
    evaluate_png.add_argument("--task", choices=("full", "joint", "v5", "v6", "v7", "v7.1", "v7.2"), default="joint")
    evaluate_png.add_argument("--output", type=Path, required=True)
    evaluate_png.add_argument("--device", default="auto")
    _tile_flags(evaluate_png)
    evaluate_png.set_defaults(halo=None)
    evaluate_png.set_defaults(run_command=evaluate)

    diagnose = cmds.add_parser("diagnose-png", help="trace V6 RGB stages, gradient jumps and saturation")
    diagnose.add_argument("--pairs", type=Path, nargs="+", required=True)
    diagnose.add_argument("--checkpoint", type=Path, required=True)
    diagnose.add_argument("--output", type=Path, required=True)
    diagnose.add_argument("--device", default="auto")
    _tile_flags(diagnose)
    diagnose.set_defaults(run_command=_diagnose_png)

    compare = cmds.add_parser("compare-png", help="compare V4, V6, V7 and EMA weights on held-out RGB fields")
    compare.add_argument("--pairs", type=Path, required=True, nargs="+", metavar="PAIR")
    compare.add_argument("--model", required=True, action="append", nargs=2, metavar=("LABEL", "CHECKPOINT"),
                         help="repeat for each joint V4, V6 or V7 checkpoint, including best_ema.pt")
    compare.add_argument("--output", type=Path, required=True, help="new directory for reports, frames and zooms")
    compare.add_argument("--device", default="auto")
    _tile_flags(compare)
    compare.set_defaults(run_command=_compare_png)

    infer = cmds.add_parser("infer", help="enhance a linear FITS and save lossless 16-bit sRGB")
    infer.add_argument("--source", type=Path, required=True)
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--baseline", type=Path, help="also save the deterministic tone-mapped baseline")
    infer.add_argument("--device", default="auto", help="auto, cpu, cuda, mps or a PyTorch device string")
    _tile_flags(infer)
    infer.set_defaults(run_command=_infer)

    export = cmds.add_parser("export-onnx", help="export fixed-size tiles for a downstream inference runtime")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    _tile_flags(export)
    export.set_defaults(run_command=_export)

    layers = cmds.add_parser("decompose", help="extract star, diffuse and sky layers and soft masks")
    layers.add_argument("--source", type=Path, required=True, help="RGB or grayscale PNG")
    layers.add_argument("--output", type=Path, required=True, help="new directory for 16-bit PNGs")
    layers.set_defaults(run_command=_decompose)

    web = cmds.add_parser("web", help="local PNG training dashboard")
    web.add_argument("--config", type=Path, default=Path("configs/denoise.toml"))
    web.add_argument("--data-root", type=Path, default=Path("res/denoise"))
    web.add_argument("--runs", type=Path, default=Path("runs"))
    web.add_argument("--port", type=int, default=8765)
    web.set_defaults(run_command=_web)

    args = cli.parse_args()
    if args.command in ("denoise", "evaluate-png") and args.halo is None:
        args.halo = 176 if args.task == "v5" else 96
    try:
        args.run_command(args)
    except (ValueError, OSError, KeyError) as exc:
        cli.exit(2, f"{cli.prog}: {exc}\n")
