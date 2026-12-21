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
    "patch": (256, "crop side in pixels, divisible by 8 (16 for v5)"),
    "val_patches": (16, "maximum deterministic evaluation crops per field"),
    "width": (32, "base number of U-Net channels"),
    "seed": (44, "random seed"),
    "lr": (3e-4, "AdamW learning rate"),
    "gradient_weight": (0.2, "weight of the masked multiscale RGB gradient loss"),
    "device": ("auto", "auto, cpu, cuda, mps or a PyTorch device string"),
}
_PNG_OPTIONS = {key: spec for key, spec in _OPTIONS.items() if key != "gradient_weight"}
_PNG_OPTIONS.update(
    task=("full", "PNG task: full, joint, v5, v6, sky, nebula or stars"),
    low_freq_weight=(0.5, "joint/v5/v6: weight of multiscale RGB tone and slope errors"),
    wavelet_weight=(0.25, "joint/v5/v6: weight of luminance wavelet band errors"),
    tone_weight=(0.2, "joint/v5/v6: weight of full-frame thumbnail tone supervision"),
    chroma_weight=(1.0, "weight of the color residual relative to luminance"),
    star_weight=(0.2, "weight of compact-source contrast preservation"),
    patience=(15, "stop after this many epochs without validation improvement; 0 disables"),
)
_KEYS = {"train", "val", "run", "train_only", "resume"}
_V5_DEFAULTS = dict(stage="restore", accumulate=1, init_from=None, style_pairs=None)
_V5_STAGES = ("restore", "style", "joint")
_V6_STAGES = ("adapter", "joint", "finetune")
_GRADES = ("grade_b", "grade_c", "exclude")
_V6_KEYS = {*_GRADES, "disable"}


def add_training_arguments(parser: ArgumentParser, *, png: bool = False) -> None:
    parser.set_defaults(png=png)
    parser.add_argument("--config", type=Path, help="TOML training config; explicit CLI arguments take precedence")
    parser.add_argument("--train", type=Path, nargs="+", metavar="PAIR")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--val", type=Path, nargs="+", metavar="PAIR")
    if not png:
        split.add_argument("--train-only", action="store_true", default=SUPPRESS, help="train without validation; produces last.pt only")
    parser.add_argument("--run", type=Path, help="new directory for weights and metrics")
    checkpoint = parser.add_mutually_exclusive_group() if png else parser
    checkpoint.add_argument("--resume", type=Path, metavar="CHECKPOINT", help="continue from saved weights and optimizer state when available")
    if png:
        checkpoint.add_argument("--init-from", type=Path, metavar="CHECKPOINT",
                                help="v5/v6: start from V4 or same-version weights, without optimizer state")
        parser.add_argument("--stage", help="v5: restore/style/joint; v6: adapter/joint/finetune")
        parser.add_argument("--accumulate", type=int, help="v5/v6: batches per gradient update (default: 1)")
        for key in _GRADES:
            parser.add_argument("--" + key.replace("_", "-"), type=Path, nargs="*", help=f"v6: {key} pairs")
        parser.add_argument("--disable", nargs="*", help="v6: disable selected adapter branches")
        parser.add_argument("--style-pairs", nargs="*", type=Path, metavar="PAIR",
                            help="v5: pseudo-labeled train/val pairs; required for joint (pass no paths for none)")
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
    if specs is _PNG_OPTIONS:
        unknown.difference_update(_V5_DEFAULTS)
        unknown.difference_update(_V6_KEYS)
    if unknown:
        raise ValueError(f"{path}: unknown training config key(s): {', '.join(sorted(unknown))}")
    for key, value in values.items():
        if key == "disable":
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError("disable must be an array of V6 branches")
        elif key in {"train", "val", "style_pairs", *_GRADES}:
            if not isinstance(value, list) or not all(isinstance(p, str) and p.strip() for p in value):
                raise ValueError(f"{path}: {key} must be an array of paths")
            if not value and key in {"train", "val"}:
                raise ValueError(f"{path}: {key} must be a nonempty array of paths")
            values[key] = [(base / p).resolve() for p in value]
        elif key in {"run", "resume", "init_from"}:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{path}: {key} must be a nonempty path string")
            values[key] = (base / value).resolve()
        else:
            if key == "train_only":
                expected = bool
            else:
                expected = type(_V5_DEFAULTS[key] if key in _V5_DEFAULTS else specs[key][0])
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
    if task not in ("joint", "v5", "v6") and task not in EXPERTS:
        raise ValueError("task must be full, joint, v5, v6, sky, nebula or stars")
    modes = {png_band(path) for path in paths}
    if task in ("v5", "v6") and modes != {"RGB"}:
        raise ValueError(f"{task} requires RGB pairs only")
    if "L" in modes or len(modes) > 1:
        raise ValueError("分层训练不能使用 L 或混合 RGB 和 SHO")


def validate_v5_options(options: dict) -> None:
    if options["stage"] not in _V5_STAGES:
        raise ValueError("v5 stage must be restore, style or joint")
    if type(options["accumulate"]) is not int or options["accumulate"] < 1:
        raise ValueError("v5 accumulate must be a positive integer")
    if options["patch"] < 16 or options["patch"] % 16:
        raise ValueError("v5 patch must be a positive multiple of 16")


def _resolve_v5(options: dict, pairs: list[Path]) -> None:
    for key, default in _V5_DEFAULTS.items():
        options.setdefault(key, default)
    validate_v5_options(options)
    if options["init_from"] and options["resume"]:
        raise ValueError("choose init_from for a new run or resume to continue, not both")
    if options["style_pairs"] is None:
        if options["stage"] == "joint":
            raise ValueError("v5 joint requires style_pairs (use [] for no pseudo-labels)")
        options["style_pairs"] = pairs if options["stage"] == "style" else []
    elif options["style_pairs"]:
        selected = {path.resolve() for path in pairs}
        if any(path.resolve() not in selected for path in options["style_pairs"]):
            raise ValueError("style_pairs must be a subset of train and val")


def _resolve_v6(options):
    from .v6.controls import BRANCHES
    if "style_pairs" in options:
        raise ValueError("v6 uses grade_b, grade_c and exclude instead of style_pairs")
    if bool(options.setdefault("init_from", None)) == bool(options["resume"]):
        raise ValueError("v6 requires exactly one of init_from or resume")
    if options.setdefault("stage", "adapter") not in _V6_STAGES:
        raise ValueError("v6 stage must be adapter, joint or finetune")
    if options.setdefault("accumulate", 1) < 1:
        raise ValueError("v6 accumulate must be positive")
    disabled = set(options.setdefault("disable", []))
    if disabled.difference(BRANCHES):
        raise ValueError(f"unknown V6 branch; expected {', '.join(BRANCHES)}")
    if options["stage"] == "adapter" and disabled == set(BRANCHES):
        raise ValueError("adapter stage requires at least one active V6 branch")
    pairs = {p.resolve() for p in options["train"] + options["val"]}
    grades = {}
    for key, grade in zip(_GRADES, "BCD"):
        for path in options.pop(key, []):
            path = path.resolve()
            if path not in pairs or path in grades:
                raise ValueError(f"{key}: expected a unique pair in train or val: {path}")
            grades[path] = grade
    for split in ("train", "val"):
        options[split] = [p for p in options[split] if grades.get(p.resolve()) != "D"]
        if not options[split]:
            raise ValueError(f"v6 has no {split} pairs after exclusions")
    options["grades"] = {str(p): grades.get(p, "A") for p in pairs if grades.get(p) != "D"}


def resolve_training_args(args: Namespace) -> Namespace:
    config = getattr(args, "config", None)
    png = getattr(args, "png", False)
    specs = _PNG_OPTIONS if png else _OPTIONS
    values = _load_config(config, specs) if config else {}
    allowed = _KEYS | specs.keys()
    if png:
        allowed.update(_V5_DEFAULTS, _V6_KEYS)
    overrides = {k: v for k, v in vars(args).items() if k in allowed}
    if overrides.get("resume"):
        values.pop("init_from", None)
    elif overrides.get("init_from"):
        values.pop("resume", None)
    if "val" in overrides:
        values.pop("train_only", None)
    elif "train_only" in overrides:
        values.pop("val", None)
    options = {key: spec[0] for key, spec in specs.items()}
    if png and overrides.get("task", values.get("task")) == "v6":
        options.update(chroma_weight=0.6, star_weight=0.15, tone_weight=0.3, lr=1e-4)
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
        if options["task"] == "v6":
            _resolve_v6(options)
        elif options.keys() & _V6_KEYS:
            raise ValueError("pair grades and adapter branches require --task v6")
        pairs = [*options["train"], *options["val"]]
        validate_png_task(options["task"], pairs)
        if options["task"] == "v5":
            _resolve_v5(options, pairs)
        elif options["task"] != "v6" and options.keys() & _V5_DEFAULTS.keys():
            raise ValueError("stage, accumulate, init_from and style_pairs require --task v5 or v6")
    if png and options["patience"] < 0:
        raise ValueError("patience must be nonnegative")
    if options["seed"] < 0:
        raise ValueError("seed must be nonnegative")
    return Namespace(**options)
