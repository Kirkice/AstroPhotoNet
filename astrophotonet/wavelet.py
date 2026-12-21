"""Undecimated B3-spline (à trous) bands in display luminance."""
import torch
from torch import nn
from torch.nn import functional as F

from .images import LUMA

_STEPS = (1, 2, 4, 8, 16)


def _smooth(x, step):
    # Separable [1, 4, 6, 4, 1] / 16. Keep all scales on the original pixel grid.
    for axis, pad in ((3, (2*step, 2*step, 0, 0)), (2, (0, 0, 2*step, 2*step))):
        extended = F.pad(x, pad, mode='replicate')
        a, b, d, e = (extended.narrow(axis, i * step, x.size(axis)) for i in (0, 1, 3, 4))
        x = (a + e + 4 * (b + d) + 6 * x) / 16
    return x


def decompose(luma):
    """Yield five signed detail planes and the residual. Their sum is the input."""
    for step in _STEPS:
        smooth = _smooth(luma, step)
        yield luma - smooth
        luma = smooth
    yield luma


def band_errors(luma_error):
    # Linearity lets us decompose prediction - reference only once.
    errors = [band.abs().mean((1, 2, 3)) for band in decompose(luma_error)]
    return errors[0] + errors[1], errors[2] + errors[3] + errors[4], errors[5]


class WaveletGains(nn.Conv2d):
    """Learn bounded fractional changes, never synthesize a missing coefficient."""
    def __init__(self, width):
        super().__init__(width + len(_STEPS) + 1, len(_STEPS), 1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, features, rgb):
        luma = sum(weight * rgb[:, i:i+1] for i, weight in enumerate(LUMA))
        planes = tuple(decompose(luma))
        inputs = torch.cat((features, *(p.to(features.dtype) for p in planes)), dim=1)
        logits = super().forward(inputs).float()
        # Broad gains must vary slowly: a sharp gain mask would imprint its
        # boundary on a diffuse cloud. Leave the DC plane to the global tone path.
        detail = 0
        for i, step in enumerate(_STEPS):
            gain = logits[:, i:i+1]
            if step > 1:
                for kernel in ((1, 2*step-1), (2*step-1, 1)):
                    gain = F.avg_pool2d(gain, kernel, 1, (kernel[0]//2, kernel[1]//2), count_include_pad=False)
            detail = detail + planes[i] * gain.tanh()
        return 0.5 * detail
