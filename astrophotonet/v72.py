"""V7.2: run the bundled ISP on diffuse light, never on stellar cores."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .decomposition import decompose
from .images import read_cv, write_finished
from .v6.controls import strengths as resolve_strengths
from .v7 import V7

PROFILES = ('balanced', 'detail', 'color', 'gradient')


def _process(directory, profile, knobs, stretch, shape):
    # Use the installed interpreter and sibling tool, not a command on PATH
    # or a module from the image directory. Only images cross the boundary.
    tool = Path(__file__).resolve().parents[1] / 'astrophoto_isp' / '__main__.py'
    output = directory / f'{profile}.png'
    cmd = [sys.executable, tool, directory / 'diffuse.png', output,
           '--profile', profile, '--stretch', str(stretch if knobs.nebula else 0),
           '--color', str(float(knobs.color)), '--contrast', str(float(knobs.contrast)),
           '--denoise', str(float(knobs.denoise))]
    try:
        process = subprocess.run(cmd, capture_output=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise ValueError('AstroPhoto ISP exceeded the 300 second processing limit') from exc
    if process.returncode or not output.is_file():
        raise ValueError('AstroPhoto ISP failed: ' + process.stderr[-1200:].decode(errors='replace'))
    data = read_cv(output)
    output.unlink()
    if data is None or data.shape != shape or data.dtype != np.uint16:
        raise ValueError('AstroPhoto ISP must return a matching 16-bit RGB image')
    return np.divide(data[..., ::-1], 65535, dtype=np.float32, order='C')


def _layers(rgb):
    if min(rgb.shape[:2]) < 64:
        raise ValueError('V7.2 requires both dimensions to be at least 64 pixels')
    layers = decompose(rgb)
    stars = layers['stars']
    mask = layers['star_mask']
    nebula = layers['nebula_mask']
    del layers
    # A one-pixel saturated peak can miss the round-star detector. Fade
    # changes to zero near saturation even when a filter would darken it.
    np.maximum(mask, np.clip((rgb.max(2)-.85)/.15, 0, 1), out=mask)
    diffuse = rgb - stars
    # Aim the stretch at faint structures rather than re-exposing bright fields.
    sky, white = np.percentile(_luma(diffuse[::4, ::4]), (20, 99))
    return diffuse, mask, nebula, sky, white


def variants(rgb, profiles=PROFILES, *, strengths=None):
    knobs = resolve_strengths(strengths)
    profiles = tuple(profiles)
    if any(profile not in PROFILES for profile in profiles):
        raise ValueError('unknown ISP profile')
    if not knobs.overall:
        for profile in profiles:
            yield profile, rgb
        return
    layers = _layers(rgb)
    with TemporaryDirectory(prefix='astro-isp-') as tmp:
        directory = Path(tmp)
        write_finished(directory / 'diffuse.png', layers[0])
        for profile in profiles:
            yield profile, _apply(directory, rgb, profile, knobs, *layers)


def finish(rgb, profile='balanced', *, strengths=None):
    return next(variants(rgb, (profile,), strengths=strengths))[1]


def _apply(directory, rgb, profile, knobs, diffuse, mask, nebula, sky, white):
    if (profile == 'gradient' and not knobs.background) or (profile == 'detail' and not knobs.contrast):
        return rgb
    stretch = 1 + (.85 if profile == 'color' else .45) * knobs.nebula * np.clip(1-white, 0, 1)
    processed = _process(directory, profile, knobs, stretch, rgb.shape)
    processed -= diffuse
    if profile == 'gradient':
        # A fitted plane may include extended nebulosity. Prefer the sky.
        weight = knobs.background * (.55-.35*nebula)
    else:
        weight = .12*knobs.background + .66*nebula
        if profile == 'detail':
            weight *= knobs.contrast
        if profile in ('balanced', 'color'):
            # Do not turn an already stretched sky pedestal into a colour cast.
            weight *= np.clip((_luma(diffuse)-sky)*18, 0, 1)
    del diffuse
    weight *= knobs.overall
    processed *= np.asarray(weight)[..., None]
    if not np.isscalar(mask):
        # Carry the local diffuse correction under the star, not a zero-valued
        # hole. Only the correction is filtered; the RGB star stays untouched.
        support = 1 - mask
        coverage = cv2.blur(support, (31, 31))
        # Wide cores may have no unmasked neighbours. Retain the starless
        # estimate there instead of fading the correction back to black.
        blend = mask / np.maximum(coverage, .05)
        for channel in range(3):
            delta = processed[..., channel]
            surround = cv2.blur(delta * support, (31, 31))
            delta += blend * (surround - coverage * delta)
        processed *= np.clip((1-rgb.max(2))/.15, 0, 1)[..., None]
    # Adding just the diffuse change is equivalent to restoring the original
    # stellar layer. A common RGB scale preserves hue near the gamut limits.
    out = processed
    for start in range(0, len(rgb), 256):
        rows = slice(start, start+256)
        base, delta = rgb[rows], processed[rows]
        limit = np.where(delta > 0, 1-base, base)
        scale = np.minimum(1, np.where(delta == 0, 1, limit / np.maximum(np.abs(delta), 1e-8)).min(2))
        out[rows] = base + delta*scale[..., None]
    return out.clip(0, 1, out=out)


def _luma(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def metrics(reference, result):
    """No truth required. Score only compares candidates for the same frame."""
    ref = _luma(reference)
    y = ref if reference is result else _luma(result)
    sky = ref <= np.percentile(ref[::4, ::4], 30)
    reference_band = ref - cv2.blur(ref, (7, 7))
    peaks = (ref == cv2.dilate(ref, None)) & (reference_band > .04)
    band = reference_band if reference is result else y - cv2.blur(y, (7, 7))
    star_error = float(np.abs(band[peaks]-reference_band[peaks]).mean()) if peaks.any() else 0.
    noise = float(np.median(np.abs(band[sky])))
    medium = cv2.blur(y, (5, 5)) - cv2.blur(y, (25, 25))
    contrast = float(np.mean(np.abs(medium)))
    clipped = float(np.mean(result.max(2) >= 1-.5/65535))
    return dict(clipped=clipped, noise=noise, contrast=contrast, star_error=star_error,
                score=contrast-noise-2*star_error-4*clipped)


class Hybrid(V7):
    siril_profile = 'balanced'

    def __init__(self, path):
        super().__init__(path, adaptive=True)

    def predict(self, path, source, device, tile, halo, values):
        knobs = resolve_strengths(values)
        self.diagnostics = None
        if not knobs.overall:
            return super().predict(path, source, device, tile, halo, knobs)
        full = knobs._replace(overall=1.)
        base = super().predict(path, source, device, tile, halo, full)
        result = finish(base, self.siril_profile, strengths=full)
        if knobs.overall != 1:
            result *= knobs.overall
            result += source * np.float32((1-knobs.overall)/np.iinfo(source.dtype).max)
        self.diagnostics = metrics(base, result)
        return result
