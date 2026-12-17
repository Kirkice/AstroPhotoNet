from argparse import SUPPRESS, ArgumentParser, Namespace
from math import isfinite
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


_OPTIONS = {
    "epochs": (30, "number of epochs, additional when resuming"),
    "steps": (100, "batches per epoch"),
    "batch": (4, "crops per batch"),
    "patch": (256, "crop side in pixels, divisible by 8"),
    "val_patches": (16, "maximum deterministic evaluation crops per field"),
    "width": (32, "base number of U-Net channels"),
    "seed": (44, "random seed"),
    "lr": (3e-4, "AdamW learning rate"),
    "gradient_weight": (0.2, "weight of the masked multiscale RGB gradient loss"),
    "device": ("auto", "auto, cpu, cuda, mps or a PyTorch device string"),
}
_PNG_OPTIONS = {key: spec for key, spec in _OPTIONS.items() if key != "gradient_weight"}
_PNG_OPTIONS.update(
    task=("full", "PNG task: full, joint, sky, nebula or stars"),
    low_freq_weight=(0.5, "joint only: weight of multiscale RGB tone and slope errors"),
    wavelet_weight=(0.25, "joint only: weight of luminance wavelet band errors"),
    tone_weight=(0.2, "joint only: weight of full-frame thumbnail tone supervision"),
    chroma_weight=(1.0, "weight of the color residual relative to luminance"),
    star_weight=(0.2, "weight of compact-source contrast preservation"),
    patience=(15, "stop after this many epochs without validation improvement; 0 disables"),
)
_KEYS = {"train", "val", "run", "train_only", "resume"}


def add_training_arguments(parser: ArgumentParser, *, png: bool = False) -> None:
    parser.set_defaults(png=png)
    parser.add_argument("--config", type=Path, help="TOML training config; explicit CLI arguments take precedence")
    parser.add_argument("--train", type=Path, nargs="+", metavar="PAIR")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--val", type=Path, nargs="+", metavar="PAIR")
    if not png:
        split.add_argument("--train-only", action="store_true", default=SUPPRESS, help="train without validation; produces last.pt only")
    parser.add_argument("--run", type=Path, help="new directory for weights and metrics")
    parser.add_argument("--resume", type=Path, metavar="CHECKPOINT", help="continue from saved weights and optimizer state when available")
    for key, (default, description) in (_PNG_OPTIONS if png else _OPTIONS).items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(default), help=f"{description} (default: {default})")


def _load_config(path: Path, specs: dict) -> dict:
    try:
        with path.open("rb") as stream:
            values = tomllib.load(stream)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: invalid training TOML: {exc}") from exc
    base = path.resolve().parent
    groups = {}
    if specs is _PNG_OPTIONS and "split" in values:
        split = values.pop("split")
        if not isinstance(split, str) or not split.strip() or {"train", "val"} & values.keys():
            raise ValueError(f"{path}: use a split file path or inline train/val, not both")
        groups = _load_config(base / split, {})
        if groups.keys() != {"train", "val"}:
            raise ValueError(f"{split}: expected only train and val")
    unknown = values.keys() - _KEYS - specs.keys()
    if unknown:
        raise ValueError(f"{path}: unknown training config key(s): {', '.join(sorted(unknown))}")
    for key, value in values.items():
        if key in {"train", "val"}:
            if not isinstance(value, list) or not value or not all(isinstance(p, str) and p.strip() for p in value):
                raise ValueError(f"{path}: {key} must be a nonempty array of paths")
            values[key] = [(base / p).resolve() for p in value]
        elif key in {"run", "resume"}:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{path}: {key} must be a nonempty path string")
            values[key] = (base / value).resolve()
        else:
            expected = bool if key == "train_only" else type(specs[key][0])
            if type(value) is not expected and not (expected is float and type(value) is int):
                raise ValueError(f"{path}: {key} must be {expected.__name__}")
    values.update(groups)
    return values


def png_band(path: Path) -> str:
    name = Path(path).resolve().name.strip().upper()
    # The flat Moana directory contains an SII / H-alpha / OIII composite.
    if name == "NGC7000":
        return "SHO"
    return name if name in {"SHO", "L"} else "RGB"


def validate_png_task(task: str, paths) -> None:
    from .masks import EXPERTS
    if task == "full":
        return
    if task != "joint" and task not in EXPERTS:
        raise ValueError("task must be full, joint, sky, nebula or stars")
    modes = {png_band(path) for path in paths}
    if "L" in modes or len(modes) > 1:
        raise ValueError("分层训练不能使用 L 或混合 RGB 和 SHO")


def resolve_training_args(args: Namespace) -> Namespace:
    config = getattr(args, "config", None)
    png = getattr(args, "png", False)
    specs = _PNG_OPTIONS if png else _OPTIONS
    values = _load_config(config, specs) if config else {}
    overrides = {k: v for k, v in vars(args).items() if k in _KEYS or k in specs}
    if "val" in overrides:
        values.pop("train_only", None)
    elif "train_only" in overrides:
        values.pop("val", None)
    options = {key: spec[0] for key, spec in specs.items()}
    options.update(train=None, val=None, run=None, train_only=False, resume=None)
    options.update(values)
    options.update(overrides)
    if options["resume"] and "width" not in values and "width" not in overrides:
        options["width"] = None
    options["override_lr"] = "lr" in values or "lr" in overrides
    options["override_gradient_weight"] = "gradient_weight" in values or "gradient_weight" in overrides
    if not options["train"] or options["run"] is None:
        raise ValueError("set train and run in the training config, or pass --train and --run")
    if png and (not options["val"] or options["train_only"]):
        raise ValueError("train-png requires validation fields (--val)")
    if bool(options["val"]) == options["train_only"]:
        raise ValueError("choose exactly one validation mode: --val / val, or --train-only / train_only = true")
    if not isfinite(options["lr"]) or options["lr"] <= 0:
        raise ValueError("learning rate must be finite and positive")
    weights = ("chroma_weight", "star_weight", "low_freq_weight", "wavelet_weight", "tone_weight")
    for key in (weights if png else ("gradient_weight",)):
        if not isfinite(options[key]) or options[key] < 0:
            raise ValueError(f"{key.replace('_', ' ')} must be finite and nonnegative")
    if png:
        validate_png_task(options["task"], [*options["train"], *options["val"]])
    if png and options["patience"] < 0:
        raise ValueError("patience must be nonnegative")
    if options["seed"] < 0:
        raise ValueError("seed must be nonnegative")
    return Namespace(**options)
