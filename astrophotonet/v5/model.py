"""A shared scene descriptor conditions every crop of one exposure."""
import torch
from torch import nn
from torch.nn import functional as F

from ..images import LUMA
from ..joint import _block, _down, _Up, _zero_head
from ..tone import FrameTone
from . import ARCHITECTURE
from .isp import WaveletGains, render


def _zero(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class SceneEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for width in (32, 48, 64, 96, 128):
            layers.extend((nn.Conv2d(channels, width, 3, stride=2, padding=1), nn.SiLU()))
            channels = width
        self.cnn = nn.Sequential(*layers)
        self.embed = nn.Sequential(nn.Linear(128 + 12, 128), nn.SiLU())
        self.adjust = _zero(nn.Linear(128, 12))
        self.spatial = _zero(nn.Conv2d(128, 4, 1))

    def forward(self, thumb, tone):
        features = self.cnn(thumb)
        small = F.adaptive_avg_pool2d(thumb, 16)
        levels = small.flatten(2).sort(dim=-1).values
        stats = torch.cat((small.mean((2, 3)), levels[:, :, [25, 128, 230]].flatten(1)), 1)
        z = self.embed(torch.cat((features.mean((2, 3)), stats), 1))
        base = tone(small)
        # The legacy six controls remain bounded when the scene branch is added.
        a, b = self.adjust(z).float().tanh()[:, :, None, None].chunk(2, 1)
        controls = torch.cat((base + (1 - base.abs()) * a, b), 1)
        return z, controls, self.spatial(features).float().tanh()


def spatial_crop(field, box, h, w):
    """Sample the same global field at pixel centers, including on partial edge tiles."""
    def axis(start, stop, size):
        t = (torch.arange(size, device=box.device) + 0.5) / size
        return 2 * (box[:, start, None] + (box[:, stop] - box[:, start])[:, None] * t) - 1
    u = axis(0, 2, w)[:, None, :].expand(-1, h, -1)
    v = axis(1, 3, h)[:, :, None].expand(-1, -1, w)
    return F.grid_sample(field, torch.stack((u, v), -1), padding_mode='border', align_corners=False)


class Experts(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.sky = nn.Sequential(nn.Conv2d(width, width, 3, dilation=3, padding=3, groups=width),
                                 _block(width), _block(width), _zero_head(width))
        self.nebula = nn.Sequential(_block(width), _block(width), _zero_head(width))
        self.structure = nn.Sequential(_block(width), _block(width), _zero_head(width))
        self.noise = nn.Sequential(_block(width), _zero_head(width))
        self.route = _zero(nn.Conv2d(width, 4, 1))
        self.condition = _zero(nn.Linear(128, 4))

    def forward(self, f, x, z, strengths):
        sky, nebula = x[:, 3:5].unbind(1)
        structure = torch.maximum(x[:, 21], x[:, 23])
        prior = torch.stack((sky, nebula, structure), 1)
        logits = self.route(f).float() + self.condition(z).float()[:, :, None, None]
        weights = (logits[:, :3] + (prior + 0.01).log()).softmax(1)
        _, noise, gas, detail, color, background = strengths.split(1, 1)
        broad = self.sky(F.avg_pool2d(f, 4))
        broad = F.interpolate(broad.float(), scale_factor=4, mode='bilinear', align_corners=False)
        delta = weights[:, :1] * background * broad
        delta = delta + weights[:, 1:2] * gas * self.nebula(f).float()
        delta = delta + weights[:, 2:] * detail * self.structure(f).float()
        y = sum(w * delta[:, i:i+1] for i, w in enumerate(LUMA))
        delta = y + color * (delta - y)
        # Noise suppression can coexist with any of the three object types.
        gate = torch.sigmoid(logits[:, 3:] + 1 - 2 * x[:, 20:21])
        return delta + noise * gate * self.noise(f).float()


class AstroFusion(nn.Module):
    architecture = ARCHITECTURE

    def __init__(self, width=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(6, width, 3, padding=1), _block(width))
        self.astro = nn.Conv2d(6, width, 1, bias=False)
        self.extra = _zero(nn.Conv2d(9, width, 1, bias=False))
        self.half_res = _down(width, 2 * width)
        self.quarter_res = _down(2 * width, 3 * width)
        self.context = nn.Sequential(nn.AvgPool2d(4), nn.Conv2d(3, 3 * width, 3, padding=1), _block(3 * width))
        self.bottleneck = nn.Sequential(_down(3 * width, 4 * width), _block(4 * width))
        self.deep = nn.Sequential(_down(4 * width, 6 * width), _block(6 * width), _block(6 * width))
        self.deep_up = _Up(6 * width, 4 * width)
        self.deep_gain = nn.Parameter(torch.zeros(1, 4 * width, 1, 1))
        self.up = nn.ModuleList(_Up((i + 1) * width, i * width) for i in (3, 2, 1))
        self.film = nn.ModuleList(_zero(nn.Linear(128, 2 * i * width)) for i in (3, 4, 6))
        self.tone = FrameTone()
        self.scene = SceneEncoder()
        self.experts = Experts(width)
        self.wavelet = WaveletGains(width)

    def encode(self, thumb):
        return self.scene(thumb, self.tone)

    def forward(self, x, scene, box, strengths):
        z, controls, field = scene
        def modulate(f, layer):
            gamma, beta = self.film[layer](z)[:, :, None, None].chunk(2, 1)
            return f * (1 + gamma) + beta

        full = self.stem(x[:, :6]) + self.astro(x[:, 9:15]) + self.extra(x[:, 15:])
        half = self.half_res(full)
        quarter = modulate(self.quarter_res(half) + self.context(x[:, 6:9]), 0)
        mid = modulate(self.bottleneck(quarter), 1)
        deep = modulate(self.deep(mid), 2)
        f = mid + self.deep_gain.to(mid.dtype) * (self.deep_up(deep, mid) - mid)
        for up, skip in zip(self.up, (quarter, half, full)):
            f = up(f, skip)
        delta = torch.cat((self.experts(f, x, z, strengths), self.wavelet(f, x)), 1)
        local = spatial_crop(field, box, *x.shape[-2:])
        return render(x, delta, controls, local, strengths)

    def initialize(self, checkpoint):
        if checkpoint['architecture'] == ARCHITECTURE:
            self.load_state_dict(checkpoint['weights'])
            return
        # Reuse only modules whose inputs, semantics and parameter layouts match V4.
        for key in ('stem', 'astro', 'half_res', 'quarter_res', 'context', 'bottleneck', 'up', 'tone'):
            weights = {k[len(key)+1:]: v for k, v in checkpoint['weights'].items() if k.startswith(key + '.')}
            getattr(self, key).load_state_dict(weights)

    def set_stage(self, stage):
        if stage == 'style':
            for module in (self.stem, self.half_res, self.quarter_res, self.astro, self.experts.noise, self.wavelet):
                module.requires_grad_(False)
