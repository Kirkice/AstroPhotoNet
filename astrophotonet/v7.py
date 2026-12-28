"""V7: frozen V6.5 restoration followed by a scene-conditioned photographic ISP."""
import cv2
import numpy as np
import torch
from torch import nn

from . import v71
from .decomposition import decompose
from .v6 import ARCHITECTURE as V6, checkpoint_architecture
from .v6.controls import Strengths, strengths
from .v6.migration import from_state
from .v6.inference import predict as restore

ARCHITECTURE = 'astrophotonet-v7-warm-1'


class SceneISP(nn.Module):
    """Bounded adjustments around the warm B recipe, initially exactly unity."""
    def __init__(self):
        super().__init__()
        self.mapping = nn.Linear(6, 7)
        nn.init.zeros_(self.mapping.weight)
        nn.init.zeros_(self.mapping.bias)

    def forward(self, scene):
        return 1 + .75 * self.mapping(scene).tanh()


class V7(nn.Module):
    architecture = ARCHITECTURE
    legacy_details = False

    def __init__(self, path, *, adaptive=False):
        super().__init__()
        self.adaptive = adaptive
        if adaptive:
            self.architecture = v71.ARCHITECTURE
        state = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(state, dict):
            raise ValueError('expected a V6.5 or V7 checkpoint')
        self.isp = SceneISP()
        if state.get('task') in ('v7', 'v7.1'):
            version = 'v7.1' if adaptive else 'v7'
            if state['task'] != version or state.get('architecture') != self.architecture or not isinstance(state.get('isp'), dict):
                raise ValueError('invalid V7 architecture or missing ISP weights')
            try:
                self.isp.load_state_dict(state['isp'])
            except RuntimeError as exc:
                raise ValueError(f'incompatible V7 ISP weights: {exc}') from exc
            state.update(task='v6', architecture=state.get('backbone_architecture'))
        if state.get('task') != 'v6' or checkpoint_architecture(state.get('architecture')) != V6:
            raise ValueError('V7 requires a V6.5 RGB backbone or V7 checkpoint')
        self.backbone = from_state(state).requires_grad_(False).eval()
        self.png_settings = self.backbone.png_settings
        self.band_mode = self.backbone.band_mode

    def predict(self, path, source, device, tile, halo, values):
        knobs = strengths(values)
        if not knobs.overall:
            return restore(self.backbone, path, source, device, tile, halo, knobs)
        rgb = restore(self.backbone, path, source, device, tile, halo, None)
        features, scene = prepare(rgb, adaptive=self.adaptive)
        gains = self.isp(scene.to(device))
        # Spatial filtering is complete. Only pointwise math crosses the device boundary.
        out = torch.from_numpy(rgb)
        for i, (stripe, dest) in enumerate(zip(features.split(128), out.split(128))):
            dest.copy_(render(stripe.to(device), gains, knobs))
            if knobs.overall != 1:
                dest.mul_(knobs.overall)
                dest.numpy()[:] += source[i*128:(i+1)*128] * np.float32((1-knobs.overall)/np.iinfo(source.dtype).max)
        return rgb


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _quarter(image):
    h, w = image.shape[:2]
    return cv2.resize(image, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)


def prepare(rgb, *, adaptive=False, starless=False):
    """Compute fixed source-only maps once, before sampling pixels or rendering stripes.

    The recipe uses display units (0..255), without quantizing the V6.5 output.
    """
    h, w = rgb.shape[:2]
    if starless:
        diffuse = rgb * 255
    else:
        stars = decompose(rgb)['stars']
        diffuse = (rgb - stars) * 255
        stars *= 255
    y = cv2.cvtColor(diffuse, cv2.COLOR_RGB2GRAY)
    r, g, b = cv2.split(cv2.medianBlur(_quarter(diffuse), 3))
    del diffuse
    light = .3*r + .5*g + .2*b
    red = r - .5*(g+b)
    sky, mid, bright = np.percentile(light, (10, 50, 99))
    red_floor, red_high = np.percentile(red, (25, 99))
    warm = _blur(red, 2)
    signal = .72*(light-19) + .66*(red+3)
    smooth = _blur(signal, 1.3)
    broad = _blur(smooth, 6)
    wide = cv2.resize(_blur(_quarter(broad), 6), broad.shape[::-1])
    trust = np.clip((.65*broad + .35*smooth - 2)/13, 0, 1)
    trust *= trust * (3 - 2*trust)
    bands = trust * (.55*(smooth-broad) + .34*(broad-wide))
    glow = np.clip((_blur(r-.35*(g+b), 3)-4)/16, 0, 1)
    scene = torch.tensor([sky/64, mid/64, bright/128, red_floor/32, red_high/32,
                          np.mean(np.abs(light-_blur(light, 1))) / 8], dtype=torch.float32)

    def up(image):
        return cv2.resize(image, (w, h), interpolation=cv2.INTER_CUBIC)

    # Keep training and inference on the same channels; allocate the frame only once.
    maps = np.empty((h, w, 20 if adaptive else 16), np.float32)
    maps[..., :3] = rgb
    if starless:
        maps[..., 3:7] = 0
    else:
        maps[..., 3:6] = stars
        peak = stars.max(2)
        top = cv2.dilate(peak, np.ones((11, 11), np.uint8))
        maps[..., 6] = (.31 + .66*(peak/np.maximum(top, .1))**.8) * (.66 + .34*np.minimum(top/130, 1))
    if adaptive:
        v71.route(maps, r, g, b, light, up)
    else:
        emission = np.clip(min(red_high, red_high-red_floor) / 14, 0, 1)
        emission *= np.clip((55-sky)/25, 0, 1)
        gate = emission * np.clip((warm+9)/5, 0, 1)
        maps[..., 7] = up(gate).clip(0, 1)
    maps[..., 8] = up(trust).clip(0, 1)
    t = maps[..., 8]
    maps[..., 9] = up(smooth)
    fine = _blur(y, 1.55)
    maps[..., 10] = up(bands) + t*(1.1*(fine-_blur(y, 6)) + .17*(y-fine))
    maps[..., 11] = .45 + .55*np.clip((up(warm)+4)/12, 0, 1)
    maps[..., 12] = 17 + .48*(up(_blur(light, 2))-19) + .16*(y-_blur(y, 4))
    maps[..., 13] = up(glow).clip(0, 1)
    maps[..., 14] = np.maximum(_blur(y, 2)-44, 0)
    maps[..., 15] = y-fine
    return torch.from_numpy(maps), scene


def render(features, gains, knobs=Strengths()):
    """Differentiable color, tone, structure and stellar recombination for any pixel subset."""
    stretch, detail, color, background, highlights, shrink, denoise = gains.unbind()
    original = features[..., :3]
    stars = features[..., 3:6]
    profile, gate, trust, signal, bands, saturation, base, glow, core, noise = features[..., 6:16].unbind(-1)
    diffuse = original*255 - stars
    field = signal + detail*knobs.contrast*bands
    q = 27*torch.asinh((field-1).relu()/27) * stretch
    light = base + (background-1)*12 + q*(.45 + .72*trust)
    chroma = q*(.33 + 1.73*trust)*saturation*color
    red = light + chroma
    hot = ((red-30)/95).clamp(0, 1)
    glow = glow*(1-.8*hot)
    lift = highlights*(.49*(red-100).relu() + .92*core)
    warm = torch.stack((red + 22*glow - 5*hot + .44*lift,
                        light + 1 - .12*chroma + 5*glow + 2*hot + lift,
                        light + 3 - .13*chroma + 4*glow - 4*hot + .76*lift), -1)
    if knobs.color != 1:
        # Retain the restored hue at zero without disabling the luminance stretch.
        neutral = diffuse + (warm-diffuse).mean(-1, keepdim=True)
        warm = torch.lerp(neutral, warm, knobs.color)
    warm = warm + ((1-knobs.denoise*denoise)*noise)[..., None]
    if features.size(-1) == 20:
        return v71.compose(features, gains, knobs, diffuse, warm)
    clean = diffuse - (.55*denoise*knobs.denoise*noise)[..., None]
    amount = gate * (knobs.background + trust*(knobs.nebula-knobs.background))
    cloud = torch.lerp(clean, warm, amount[..., None]).clamp(0, 255)
    # Keep the measured excess: no subtraction outside stellar footprints.
    peak = stars.amax(-1)
    factor = 1 - knobs.shrink*shrink*(1-.82*profile)
    floor = knobs.protect*.28*(1-peak/40).relu()
    star_rgb = torch.lerp(stars.mean(-1, keepdim=True), stars, knobs.star_color)
    room = 1 - knobs.shrink*((cloud-30)/225).clamp(0, 1)
    result = cloud + star_rgb*torch.maximum(factor, floor)[..., None]*room
    return (result/255).clamp(0, 1)
