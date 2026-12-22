"""Strict V4 import and native V6 inference checkpoints."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..joint import JOINT
from ..masks import MASK_VERSION
from ..model import PNG_PREPROCESSING
from . import ARCHITECTURE, BASELINE, LEGACY, checkpoint_architecture
from .model import AstroPhotoNet


def load_v6(path: Path, *, v4_only: bool = False) -> AstroPhotoNet:
    return from_state(torch.load(path, map_location="cpu", weights_only=True), v4_only=v4_only)


def from_state(state, *, v4_only=False) -> AstroPhotoNet:
    if not isinstance(state, dict):
        raise ValueError("expected a PNG checkpoint dictionary")
    signature = state.get("task"), checkpoint_architecture(state.get("architecture"))
    native = signature[0] == "v6" and signature[1] in (BASELINE, LEGACY, ARCHITECTURE)
    if signature != ("joint", JOINT) and (v4_only or not native):
        expected = "joint V4" if v4_only else "joint V4 or AstroPhotoNet V6.5"
        raise ValueError(f"checkpoint task and architecture must match {expected}")
    if state.get("preprocessing") != PNG_PREPROCESSING or state.get("mask_version") != MASK_VERSION:
        raise ValueError("checkpoint preprocessing or mask version does not match this runtime")
    settings = state.get("settings")
    if not isinstance(settings, dict) or settings.get("band_mode") != "RGB":
        raise ValueError("AstroPhotoNet V6.5 requires an RGB checkpoint")
    width = state.get("width")
    if type(width) is not int or width < 1 or settings.get("width", width) != width:
        raise ValueError("invalid or inconsistent checkpoint width")
    weights = state.get("weights")
    if not isinstance(weights, dict):
        raise ValueError("expected checkpoint weights")

    if signature[1] == ARCHITECTURE:
        with torch.device("meta"):
            model = AstroPhotoNet(width)
    else:
        # V6.0 had just the V4 parameters. V6.4 already had every adapter
        # except Spatial FiLM. Never repair a partial or mistagged checkpoint.
        model = AstroPhotoNet(width)
        prefixes = ("spatial.",) if signature[1] == LEGACY else ("priors.", "scene.", "details.", "spatial.")
        adapters = {k: v for k, v in model.state_dict().items() if k.startswith(prefixes)}
        if adapters.keys() & weights.keys():
            raise ValueError("unexpected V6 adapter in older checkpoint")
        weights = {**weights, **adapters}
    try:
        model.load_state_dict(weights, strict=True, assign=True)
    except RuntimeError as exc:
        raise ValueError(f"incompatible AstroPhotoNet weights: {exc}") from exc
    model.png_settings = settings
    model.legacy_details = signature[1] == LEGACY
    model.disabled = frozenset(settings.get("disable", ()))
    model.wavelet_guard = settings.get("wavelet_guard", 0.)
    model.slope_preserve = settings.get("slope_preserve", 0.)
    if not 0 <= model.slope_preserve <= 1:
        raise ValueError("invalid checkpoint slope_preserve")
    if not 0 <= model.wavelet_guard <= 1:
        raise ValueError("invalid checkpoint wavelet_guard")
    model.band_mode = settings["band_mode"]
    return model.float()


def migrate(source: Path, output: Path) -> None:
    """Save inference weights and split metadata, not the V4 optimizer or ranking."""
    if output.exists() and output.samefile(source):
        raise ValueError("V6 output cannot overwrite the source checkpoint")
    model = load_v6(source, v4_only=True)
    checkpoint = dict(task="v6", architecture=ARCHITECTURE, width=model.width,
                      preprocessing=PNG_PREPROCESSING, mask_version=MASK_VERSION,
                      settings=model.png_settings, weights=model.state_dict())
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "v6.pt"
        torch.save(checkpoint, staged)
        staged.replace(output)
