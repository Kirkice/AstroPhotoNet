"""V7.1 soft scene routing. All spatial statistics precede sampling and tiling."""
import cv2
import numpy as np
import torch

ARCHITECTURE = 'astrophotonet-v7-adaptive-1'


def _ramp(x, start, stop):
    t = np.clip((x-start)/(stop-start), 0, 1)
    return t*t*(3-2*t)


def _elongation(light, sky, high):
    # Weighted second moments of the bright diffuse body, invariant to rotation.
    moments = cv2.moments(np.maximum(light - (.4*sky + .6*high), 0))
    xx, yy, xy = (moments[k] for k in ('mu20', 'mu02', 'mu11'))
    return np.hypot(xx-yy, 2*xy) / max(xx+yy, 1e-6)


def route(maps, r, g, b, light, up):
    """Write red, reflection, disk, detail and stellar weights in display units."""
    def blur(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma)

    y = blur(light, 2)
    sky, mid, high = np.percentile(y, (10, 50, 99))
    red = blur(r-g, 2)
    blue = blur(b-g, 2)
    # A warm stellar continuum drops through green into blue. H-alpha excess
    # is predominantly in red. Geometry is supporting evidence, not a label.
    bright = y >= high
    red_peak = np.median(red[bright])
    warmth = -np.median(blue[bright]) / max(float(red_peak), 1.)
    body = _ramp(high-sky, 18, 48)
    broadband = max(_ramp(warmth, .12, .42), 1-_ramp(abs(red_peak), 3, 10))
    # A long bright arc can be as elongated as a disk, but a large fraction
    # of its brightness comes from red excess rather than continuum.
    broadband *= 1-_ramp(red_peak/max(high, 1.), .4, .65)
    disk = body * _ramp(_elongation(y, sky, high), .32, .72) * broadband
    continuum = _ramp(-blue, 3, 12) * _ramp(-blue-.32*red, 0, 5)
    galaxy = np.maximum(disk, continuum) * _ramp(y-sky, 3, 22)

    # Reject broad colour casts. Weak blue signal must rise above the nearby
    # sky; the blue channel alone is often bright along a gradient.
    red_excess = red - max(0., np.percentile(red, 10))
    strength = _ramp(np.percentile(red_excess, 99), 5, 15)
    emission = strength * _ramp(red_excess, .5, 7) * (1-galaxy) * (1-disk)
    reflection = _ramp(blue, 3, 10) * _ramp(blue-red, 5, 15) * (1-galaxy)
    # Blend the warm rendering back toward the restored frame as dynamic
    # range or field coverage increases. Do not re-stretch a bright sky.
    exposure = (1-.76*_ramp(high, 50, 80)) * (1-.45*_ramp(mid, 25, 45))
    exposure *= 1-_ramp(sky, 26, 55)
    maps[..., 7] = up(emission*exposure).clip(0, 1)
    maps[..., 16] = up(reflection).clip(0, 1)
    maps[..., 17] = up(galaxy).clip(0, 1)
    medium = blur(y, 8)
    maps[..., 18] = up(y - medium + .45*(medium-blur(y, 20)))

    # Dense stellar fields are subjects in their own right. A broad excess
    # (e.g. an unresolved bright nebular core) must not be treated as a star.
    stars = maps[..., 3:6]
    excess = cv2.resize(stars, y.shape[::-1], interpolation=cv2.INTER_AREA).max(2)
    density = np.mean(excess > 8)
    compact = 1-_ramp(blur(excess, 3), 12, 50)
    diffuse = _ramp(high-sky, 10, 24)
    cluster = _ramp(density, .08, .22) * (1-diffuse)
    shrink = (.06 + .82*strength*(1-disk)) * diffuse * (1-cluster)
    maps[..., 19] = up(compact*shrink).clip(0, 1)


def _shoulder(base, change):
    """Compress only added highlights above the knee; never flatten existing ones."""
    knee = (200-base).relu()
    room = (255-base-knee).clamp_min(1e-4)
    excess = (change-knee).relu()
    return base + torch.minimum(change, knee) + room*excess/torch.hypot(room, excess)


def compose(features, gains, knobs, diffuse, warm):
    stretch, detail, color, _, _, shrink, denoise = gains.unbind()
    original = features[..., :3]*255
    stars = features[..., 3:6]
    profile, emission, trust = features[..., 6:9].unbind(-1)
    noise, blue, galaxy, band, stellar = features[..., 15:].unbind(-1)
    # Smooth headroom in the restored frame also protects white cores that
    # the additive decomposition may have assigned to the stellar layer.
    headroom = ((205-original.amin(-1))/110).clamp(0, 1)
    headroom = headroom * ((255-original.amax(-1))/35).clamp(0, 1)
    amount = emission * headroom * (knobs.background + trust*(knobs.nebula-knobs.background))
    change = (warm-diffuse)*amount[..., None]
    # Enhance reflection colour separately from the largely achromatic
    # contrast of dust lanes and arms. No synthetic structure is added.
    cool = blue * stretch * knobs.nebula
    blue_gain = cool * color * knobs.color
    structure = (galaxy + .6*blue) * detail * knobs.contrast * band.clamp(-20, 20)
    # The stellar split can miss undersampled peaks. Limit smoothing to
    # small residuals rather than attenuating those peaks as background noise.
    grain = noise / (1 + (noise/9).square())
    luma = .42*structure + 6*cool - .32*knobs.denoise*denoise*grain
    mix = (1-amount)*headroom
    change = change + torch.stack((luma, luma+2*blue_gain, luma+10*blue_gain), -1) * mix[..., None]
    peak = stars.amax(-1)
    protect = knobs.protect * (1-peak/48).clamp(0, 1)
    reduction = (stellar*shrink*knobs.shrink*(1-protect)*(1-.82*profile)).clamp(0, .8)
    change = change - stars*reduction[..., None]
    if knobs.star_color != 1:
        change = change + (1-knobs.star_color)*(stars.mean(-1, keepdim=True)-stars)*(1-reduction[..., None])
    return (_shoulder(original, change)/255).clamp(0, 1)
