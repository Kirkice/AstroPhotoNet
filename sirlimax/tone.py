"""Frame-wide controls for already stretched RGB, not linear sensor data."""
import math

import torch
from torch import nn


class FrameTone(nn.Module):
    """Predict one signed adjustment per control, independent of the crop location."""
    def __init__(self):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(12, 24), nn.SiLU())
        self.head = nn.Linear(24, 6)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, thumbnail):
        pixels = thumbnail.flatten(2)
        levels = pixels.sort(dim=2).values
        n = levels.shape[-1]
        stats = torch.cat((pixels.mean(2), levels[:, :, n//10], levels[:, :, n//2],
                           levels[:, :, 9*n//10]), dim=1)
        return self.head(self.hidden(4 * stats)).float().tanh()[:, :, None, None]


def apply_tone(rgb, controls):
    """Map RGB in [0,1] without a hard black threshold or channel-wise clipping."""
    black, exposure, stretch, saturation, red, blue = controls.split(1, dim=1)
    # Tint is strongest in midtones and vanishes at both endpoints.
    tint = torch.cat((red, -(red + blue) * 0.5, blue), dim=1)
    balanced = rgb + 0.25 * tint * rgb * (1 - rgb)
    peak = balanced.amax(dim=1, keepdim=True)
    # The toe has slope >= 0.25. Exposure is a normalized one-stop gain.
    toe = 1 - 0.06 * black * (1 - peak) / (0.08 + peak)
    value = peak * toe
    gain = torch.exp2(exposure)
    scale = toe * gain / (1 + (gain - 1) * value)
    value = peak * scale
    # Signed blend allows undoing an excessive camera stretch. With beta=4
    # and |blend| <= 0.75 both directions retain a strictly positive slope.
    safe = value.clamp_min(1e-7)
    ratio = torch.asinh(4 * safe) / (safe * math.asinh(4))
    scale = scale * (1 + 0.75 * stretch * (ratio - 1))
    # Keep the strongest channel fixed as saturation changes. The other two
    # stay between zero and the peak, including for highly colored stars.
    chroma = (peak - balanced) / peak.clamp_min(1e-7)
    return balanced * (1 - 0.5 * saturation * chroma) * scale
