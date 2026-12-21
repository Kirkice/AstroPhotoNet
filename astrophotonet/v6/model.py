"""V4 restoration with zero-residual aesthetic adapters."""
import torch
from torch import nn
from torch.nn import functional as F

from ..joint import JOINT, JointRestorer, _project, _render, _tone_grid
from ..tone import apply_tone
from . import ARCHITECTURE
from .color import grade_rgb
from .controls import Strengths, strengths
from .detail import DetailHeads, contrast_delta, guard_wavelet, star_delta
from .scene import SceneEncoder, SpatialFiLM


class AstroPhotoNet(JointRestorer):
    def __init__(self, width: int = 32):
        super().__init__(width, architecture=JOINT)
        self.architecture = ARCHITECTURE
        self.width = width
        self.disabled = frozenset()
        self.priors = nn.Conv2d(4, width, 1, bias=False)
        nn.init.zeros_(self.priors.weight)
        self.scene = SceneEncoder(width)
        self.details = DetailHeads(width)
        # Append to the adapter group so an older AdamW state retains its order.
        self.spatial = SpatialFiLM(width)
        self.legacy_details = False
        self.wavelet_guard = 0.
        self.slope_preserve = 0.

    def backbone(self):
        for name, module in self.named_children():
            if name not in ('priors', 'scene', 'details', 'spatial'):
                yield from module.parameters()

    def resolve_knobs(self, values):
        if self.legacy_details:
            if values is None:
                return Strengths(protect=0.)
            if len(values) == 8:
                values = (*values, 0.)
        return strengths(values)

    def encode(self, frame, thumb, knobs):
        tone = self.tone(thumb)
        if knobs.color != 1:
            tone = torch.cat((tone[:, :3], tone[:, 3:] * knobs.color), 1)
        if {'scene', 'grade', 'spatial'} <= self.disabled:
            return None, None, tone, None, None
        film, routing, grade, pyramid = self.scene(frame)
        fields = None if 'spatial' in self.disabled else self.spatial(*pyramid)
        if 'scene' in self.disabled:
            film = routing = None
        else:
            film = film.split([2 * t * self.width for t in (3, 4, 3)], dim=1)
        if 'grade' in self.disabled or not knobs.color:
            grade = None
        elif knobs.color != 1:
            grade = grade * knobs.color
        return film, routing, tone, grade, fields

    @staticmethod
    def map_rgb(rgb, context):
        _, _, tone, grade, _ = context
        mapped = apply_tone(rgb, tone)
        return mapped if grade is None else grade_rgb(mapped, grade)

    def correction(self, x, context, knobs, *, box=None):
        film, routing, _, _, fields = context
        if fields is not None:
            film = self.spatial.sample(fields, box, *x.shape[-2:], film=film)
        extra = None if 'priors' in self.disabled else self.priors(x[:, 15:19])
        features = self._features(x, extra, film)
        del film
        levels = (knobs.background, knobs.nebula, 1.)
        delta = self._mixture(features, x, routing, None if levels == (1., 1., 1.) else levels)
        detail = self.wavelet(features, x[:, :3].float())
        heads = self.details(features, x, legacy=self.legacy_details).float()
        if 'wavelet' not in self.disabled:
            detail = detail + heads[:, :1]
        if knobs.denoise != 1:
            detail = detail * knobs.denoise
        if self.wavelet_guard:
            detail = guard_wavelet(x, detail, self.wavelet_guard, self.slope_preserve)
        contrast = heads[:, 1:5] * knobs.contrast if 'contrast' not in self.disabled else torch.zeros_like(heads[:, 1:5])
        if 'stars' not in self.disabled and (knobs.shrink or knobs.star_color):
            stars = star_delta(x, heads[:, 5:], knobs.shrink, knobs.star_color, knobs.protect)
        else:
            stars = torch.zeros_like(delta)
        # Only the first four planes go through the inherited projection. The
        # contrast pyramid must be built after stitching, never on isolated tiles.
        return torch.cat((delta, detail, contrast, stars), 1)

    def finish(self, rgb, mapped, correction, stars, contrast, knobs, *, return_proposal=False):
        if contrast is not None:
            correction = correction + contrast
        change = correction + stars
        result = _render(mapped, change)
        if knobs.overall != 1:
            result = torch.lerp(rgb, result, knobs.overall)
        return (result, mapped + change) if return_proposal else result

    def forward(self, x, *, frame=None, thumb=None, box=None, knobs=None, return_tone=False, return_baseline=False,
                return_proposal=False):
        if not isinstance(knobs, Strengths):
            knobs = self.resolve_knobs(knobs)
        rgb = x[:, :3].float()
        if thumb is None:
            thumb = F.adaptive_avg_pool2d(rgb, 16)
        if frame is None:
            frame = F.interpolate(rgb, size=256, mode='bilinear', align_corners=False)
        context = self.encode(frame, thumb, knobs)
        delta = self.correction(x, context, knobs, box=box)
        correction = _project(rgb, delta[:, :4], _tone_grid(delta[:, :3]), knobs.denoise)
        contrast = None
        if 'contrast' not in self.disabled and knobs.contrast:
            contrast = contrast_delta(rgb, delta[:, 4:8])
        mapped = self.map_rgb(rgb, context)
        result = self.finish(rgb, mapped, correction, delta[:, 8:], contrast, knobs, return_proposal=return_proposal)
        if not (return_tone or return_baseline):
            return result
        outputs = [result[0] if return_proposal else result]
        if return_tone:
            outputs.append(self.map_rgb(thumb, context))
        if return_baseline:
            outputs.append(mapped.detach())
        if return_proposal:
            outputs.append(result[1])
        return tuple(outputs)
