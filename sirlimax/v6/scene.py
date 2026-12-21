"""One set of feature, expert and color adjustments shared by all frame tiles."""
import torch
from torch import nn
from torch.nn import functional as F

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
        features = self.cnn(frame_thumbnail).mean((2, 3))
        # Include shadow and highlight statistics without sorting the whole thumbnail.
        small = F.adaptive_avg_pool2d(frame_thumbnail, 16).flatten(2)
        levels = small.sort(dim=2).values
        stats = torch.cat((small.mean(2), levels[:, :, 25], levels[:, :, 128], levels[:, :, 230]), 1)
        z = self.embed(torch.cat((features, stats), 1))
        film = self.film(z).float().tanh()[:, :, None, None]
        routing = self.routing(z).float()[:, :, None, None]
        return film, routing, self.grade(z).float()
