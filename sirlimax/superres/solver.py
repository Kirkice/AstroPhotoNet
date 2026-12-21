"""Single-frame luminance reconstruction in normalized display space."""
import math

import torch
from torch.nn import functional as F


def _kernels(scale, levels, padding):
    # Each row integrates one LR pixel. At 3:2 the two pixel footprints
    # share the middle HR sample equally, then the pattern repeats.
    if scale == 1.5:
        aperture = torch.tensor([[2., 1., 0.], [0., 1., 2.]]) / 3
    else:
        aperture = torch.full((1, int(scale)), 1 / scale)
    stride = aperture.size(1)
    position = torch.arange(-padding, stride + padding)
    distance2 = (torch.arange(stride)[:, None] - position).square()
    # A zero-width PSF is a delta. Fuse blur and integration into one
    # strided convolution rather than retaining a blurred HR image per PSF.
    widths = levels[:, None, None] * scale
    gaussian = (-0.5 * distance2 / widths.square().clamp_min_(1e-8)).exp_()
    # The same PSF must have the same support in neighboring tiles, even
    # when one tile also contains a wider PSF and requires more padding.
    gaussian.masked_fill_(distance2 > (3 * widths).ceil_().square_(), 0)
    taps = aperture @ gaussian
    taps.div_(taps.sum(-1, keepdim=True))
    kernel = taps[:, :, None, :, None] * taps[:, None, :, None, :]
    return kernel.flatten(0, 2).unsqueeze(1)


class _Camera:
    """Spatial PSF followed by pixel integration, with its exact transpose."""

    def __init__(self, shape, sigma):
        self.scale = shape[0] / sigma.size(0)
        self.stride = 3 if self.scale == 1.5 else int(self.scale)
        # Mix adjacent fixed Gaussian responses in variance, avoiding both
        # tile-dependent PSF bins and a large per-pixel patch buffer.
        step = 0.65 / 3
        position = (sigma / step).clamp_(0, 3)
        low, high = torch.stack((position.amin(), position.amax())).tolist()
        bins = torch.arange(math.floor(low), math.ceil(high) + 1, dtype=torch.float32)
        self.padding = math.ceil(3 * self.scale * step * math.ceil(high))
        self.kernel = _kernels(self.scale, bins * step, self.padding).to(sigma.device)
        lower = position.floor()
        fraction = (position.square() - lower.square()) / (2 * lower + 1)
        distance = lower + fraction - bins.to(sigma.device)[:, None, None]
        weights = (1 - distance.abs_()).clamp_min_(0)
        # Normalize truncated footprints at image borders. This factor and
        # the spatial mixing weights act BEFORE transposed convolution.
        self.weights = weights.div_(self._responses(sigma.new_ones(shape)))

    def _responses(self, image):
        result = F.conv2d(image[None, None], self.kernel, stride=self.stride, padding=self.padding)
        if self.scale == 1.5:
            result = F.pixel_shuffle(result, 2)
        return result[0]

    def forward(self, image):
        return self._responses(image).mul_(self.weights).sum(0)

    def adjoint(self, residual):
        samples = (residual * self.weights)[None]
        if self.scale == 1.5:
            samples = F.pixel_unshuffle(samples, 2)
        return F.conv_transpose2d(samples, self.kernel, stride=self.stride, padding=self.padding)[0, 0]


def _project(x, y, radius, xy=None):
    """Project a vector or symmetric matrix onto its pointwise norm ball."""
    norm = x.square().addcmul_(y, y)
    if xy is not None:
        norm.addcmul_(xy, xy, value=2)  # Frobenius norm includes both off-diagonals
    divisor = norm.sqrt_().div_(radius).clamp_min_(1)
    x.div_(divisor)
    y.div_(divisor)
    if xy is not None:
        xy.div_(divisor)


def _add_div(out, x, y):
    # Negative transpose of forward differences, including the two endpoints.
    out[:, :-1].add_(x[:, :-1])
    out[:, 1:].sub_(x[:, :-1])
    out[:-1].add_(y[:-1])
    out[1:].sub_(y[:-1])
    return out


@torch.no_grad()
def refine(initial, observed, sigma, confidence, iterations):
    """Chambolle–Pock solve for HR luminance u and a slope field v.

    Minimize s² Huber(Au - observed) + a |grad u - v| + 2a |sym grad v|
    subject to 0 <= u <= 1. Sigma is in LR pixels; confidence is high on
    trustworthy structure. All inputs are 2-D float32 on the same device.
    """
    if not iterations:
        return initial
    camera = _Camera(initial.shape, sigma)
    area = camera.scale ** 2
    # A has nonnegative rows summing to one, so AᵀA <= diag(Aᵀ1).
    # The squared norm of (grad u - v, sym grad v) is bounded by 12
    # times that of (u, v). Use these diagonal bounds for the step sizes.
    dual_step = 1 / 12
    slope_step = 0.95
    image_step = camera.adjoint(torch.ones_like(observed)).mul_(area).add_(1).reciprocal_().mul_(0.95)

    u = initial
    vx = F.pad(u[:, 1:] - u[:, :-1], (0, 1))
    vy = F.pad(u[1:] - u[:-1], (0, 0, 0, 1))
    trust = F.interpolate(confidence[None, None], size=u.shape, mode='bilinear', align_corners=False)[0, 0]
    edge = vx.square().addcmul_(vy, vy).mul_(area / 0.03**2).add_(1).rsqrt_().clamp_min_(0.25)
    first = edge.mul_(trust.mul_(-0.0025).add_(0.003))
    del trust
    second = 2 * first

    data = torch.zeros_like(observed)
    px, py, xx, yy, xy = torch.zeros((5, *u.shape), device=u.device, dtype=u.dtype).unbind()
    ub, xb, yb = u, vx, vy
    for i in range(1, iterations + 1):
        # Data dual stored divided by area. Huber limits the influence of
        # saturated stars and pixels inconsistent with a display-space PSF.
        data.add_(camera.forward(ub).sub_(observed)).mul_(0.5).clamp_(-0.03, 0.03)

        # Slopes live on edges, mixed derivatives on cells. Exclude missing
        # neighbors from each stencil so affine ramps have exactly zero TGV.
        px[:, :-1].add_(ub[:, 1:] - ub[:, :-1] - xb[:, :-1], alpha=dual_step)
        py[:-1].add_(ub[1:] - ub[:-1] - yb[:-1], alpha=dual_step)
        _project(px, py, first)
        xx[:, :-2].add_(xb[:, 1:-1] - xb[:, :-2], alpha=dual_step)
        yy[:-2].add_(yb[1:-1] - yb[:-2], alpha=dual_step)
        xy[:-1, :-1].add_(xb[1:, :-1] - xb[:-1, :-1], alpha=dual_step / 2)
        xy[:-1, :-1].add_(yb[:-1, 1:] - yb[:-1, :-1], alpha=dual_step / 2)
        _project(xx, yy, second, xy)

        force = _add_div(camera.adjoint(data).mul_(-area), px, py)
        next_u = force.mul_(image_step).add_(u).clamp_(0, 1)
        if i == iterations:
            return next_u
        next_x = _add_div(px.clone(), xx, xy).mul_(slope_step).add_(vx)
        next_y = _add_div(py.clone(), xy, yy).mul_(slope_step).add_(vy)
        # Only synchronize periodically. A maximum rather than a tile mean
        # keeps isolated stars from being lost in a large, flat background.
        if i % 5 == 0:
            changes = [(new - old).abs_().amax() for new, old in ((next_u, u), (next_x, vx), (next_y, vy))]
            if torch.stack(changes).amax().item() < 1 / 65535:
                return next_u
        ub = torch.lerp(u, next_u, 2.0)
        xb = torch.lerp(vx, next_x, 2.0)
        yb = torch.lerp(vy, next_y, 2.0)
        u, vx, vy = next_u, next_x, next_y
