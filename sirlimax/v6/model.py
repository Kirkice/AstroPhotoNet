"""V4 restoration with zero-residual aesthetic adapters."""
import torch
from torch import nn
from torch.nn import functional as F

from ..joint import JOINT, JointRestorer, _project, _render, _tone_grid
from ..tone import apply_tone
from . import ARCHITECTURE
from .color import grade_rgb
from .controls import Strengths
from .detail import DetailHeads, contrast_delta, star_delta
from .scene import SceneEncoder


class AstroBeauty(JointRestorer):
    def __init__(self, width: int = 32):
        super().__init__(width, architecture=JOINT)
        self.architecture = ARCHITECTURE
        self.width = width
        self.disabled = frozenset()
        self.priors = nn.Conv2d(4, width, 1, bias=False)
        nn.init.zeros_(self.priors.weight)
        self.scene = SceneEncoder(width)
        self.details = DetailHeads(width)

    def backbone(self):
        for name, module in self.named_children():
            if name not in ('priors', 'scene', 'details'):
                yield from module.parameters()

    def encode(self, frame, thumb, knobs):
        tone = self.tone(thumb)
        if knobs.color != 1:
            tone = torch.cat((tone[:, :3], tone[:, 3:] * knobs.color), 1)
        if {'scene', 'grade'} <= self.disabled:
            return None, None, tone, None
        film, routing, grade = self.scene(frame)
        if 'scene' in self.disabled:
            film = routing = None
        if 'grade' in self.disabled or not knobs.color:
            grade = None
        elif knobs.color != 1:
            grade = grade * knobs.color
        return film, routing, tone, grade

    @staticmethod
    def map_rgb(rgb, context):
        _, _, tone, grade = context
        mapped = apply_tone(rgb, tone)
        return mapped if grade is None else grade_rgb(mapped, grade)

    def correction(self, x, context, knobs):
        film, routing = context[:2]
        extra = None if 'priors' in self.disabled else self.priors(x[:, 15:19])
        features = self._features(x, extra, film)
        levels = (knobs.background, knobs.nebula, 1.)
        delta = self._mixture(features, x, routing, None if levels == (1., 1., 1.) else levels)
        detail = self.wavelet(features, x[:, :3].float())
        heads = self.details(features, x).float()
        if 'wavelet' not in self.disabled:
            detail = detail + heads[:, :1]
        if knobs.denoise != 1:
            detail = detail * knobs.denoise
        contrast = heads[:, 1:5] * knobs.contrast if 'contrast' not in self.disabled else torch.zeros_like(heads[:, 1:5])
        if 'stars' not in self.disabled and (knobs.shrink or knobs.star_color):
            stars = star_delta(x, heads[:, 5:], knobs.shrink, knobs.star_color)
        else:
            stars = torch.zeros_like(delta)
        # Only the first four planes go through the inherited projection. The
        # contrast pyramid must be built after stitching, never on isolated tiles.
        return torch.cat((delta, detail, contrast, stars), 1)

    def finish(self, rgb, correction, context, stars, contrast, knobs):
        if contrast is not None:
            correction = correction + contrast
        result = _render(self.map_rgb(rgb, context), correction + stars)
        return result if knobs.overall == 1 else torch.lerp(rgb, result, knobs.overall)

    def forward(self, x, *, frame=None, thumb=None, knobs=Strengths(), return_tone=False):
        rgb = x[:, :3].float()
        if thumb is None:
            thumb = F.adaptive_avg_pool2d(rgb, 16)
        if frame is None:
            frame = F.interpolate(rgb, size=256, mode='bilinear', align_corners=False)
        context = self.encode(frame, thumb, knobs)
        delta = self.correction(x, context, knobs)
        correction = _project(rgb, delta[:, :4], _tone_grid(delta[:, :3]), knobs.denoise)
        contrast = None
        if 'contrast' not in self.disabled and knobs.contrast:
            contrast = contrast_delta(rgb, delta[:, 4:8])
        result = self.finish(rgb, correction, context, delta[:, 8:], contrast, knobs)
        return (result, self.map_rgb(thumb, context)) if return_tone else result
