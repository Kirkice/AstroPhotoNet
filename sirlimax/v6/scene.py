"""Global adjustments and spatial modulation maps shared by all field tiles."""
import torch
from torch import nn
from torch.nn import functional as F

from ..v5.model import spatial_crop
from .color import GRADE_SIZE


def _head(outputs):
    head = nn.Linear(128, outputs)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


class SceneEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        layers = []
        channels = 3
        for out in (32, 48, 64, 96, 128):
            layers.extend((nn.Conv2d(channels, out, 3, stride=2, padding=1), nn.SiLU()))
            channels = out
        self.cnn = nn.Sequential(*layers)
        self.embed = nn.Sequential(nn.Linear(128 + 12, 128), nn.SiLU())
        self.film = _head(2 * (3 + 4 + 3) * width)
        self.routing = _head(3)
        self.grade = _head(GRADE_SIZE)

    def forward(self, frame_thumbnail):
        features = self.cnn(frame_thumbnail)
        # Include shadow and highlight statistics without sorting the whole thumbnail.
        rgb = F.adaptive_avg_pool2d(frame_thumbnail, 16)
        small = rgb.flatten(2)
        levels = small.sort(dim=2).values
        stats = torch.cat((small.mean(2), levels[:, :, 25], levels[:, :, 128], levels[:, :, 230]), 1)
        z = self.embed(torch.cat((features.mean((2, 3)), stats), 1))
        film = self.film(z).float().tanh()[:, :, None, None]
        routing = self.routing(z).float()[:, :, None, None]
        return film, routing, self.grade(z).float(), (features, rgb, levels[:, :, 128, None, None])


class SpatialFiLM(nn.Module):
    """Fuse 16x16 illumination and 8x8 scene features before sampling any crops."""

    def __init__(self, width):
        super().__init__()
        self.illumination = nn.Sequential(nn.Conv2d(6, 32, 3, padding=1), nn.SiLU())
        self.fuse = nn.Sequential(nn.Conv2d(128 + 32, 32, 1), nn.SiLU())
        self.quarter = nn.Conv2d(32, 2 * (3 + 3) * width, 1)
        self.eighth = nn.Conv2d(32, 2 * 4 * width, 1)
        for head in (self.quarter, self.eighth):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, features, rgb, median):
        # Local sky color and its departure from the field median expose
        # broad gradients even in otherwise nearly uniform backgrounds.
        fine = self.illumination(torch.cat((rgb, rgb - median), 1))
        coarse = self.fuse(torch.cat((features, F.avg_pool2d(fine, 2)), 1))
        fine = fine + F.interpolate(coarse, size=fine.shape[-2:], mode='bilinear', align_corners=False)
        return self.quarter(fine).float().tanh(), self.eighth(coarse).float().tanh()

    @staticmethod
    def sample(fields, box, h, w, *, film=None):
        """Align FiLM to the centers of the U-Net's stride-4 and stride-8 cells."""
        quarter, eighth = fields
        if box is None:
            box = quarter.new_tensor([[0., 0., 1., 1.]]).expand(quarter.size(0), -1)
        pair = spatial_crop(quarter, box, h // 4, w // 4)
        mid = spatial_crop(eighth, box, h // 8, w // 8)
        if film is not None:
            # Add after interpolation to retain exact legacy values. Reuse
            # the sampled maps rather than allocating a second tile of gains.
            pair.add_(torch.cat((film[0], film[2]), 1))
            mid.add_(film[1])
        enc, dec = pair.chunk(2, dim=1)
        return enc, mid, dec
