"""Branch strengths relative to the learned rendering, not separate style models."""
from typing import NamedTuple


class Strengths(NamedTuple):
    overall: float = 1.
    background: float = 1.
    denoise: float = 1.
    nebula: float = 1.
    contrast: float = 1.
    color: float = 1.
    shrink: float = 1.
    star_color: float = 1.
    protect: float = 1.


KNOBS = Strengths._fields
PRESETS = {
    'natural': Strengths(),
    'cinematic': Strengths(1., 1., .85, 1., .95, .75, .85, .65),
    'vivid': Strengths(1., .85, .75, 1., .8, 1., .7, 1.),
    'detail': Strengths(1., .8, .55, 1., 1., .7, .9, .7),
    'custom': Strengths(),
}
BRANCHES = ('priors', 'scene', 'wavelet', 'contrast', 'grade', 'stars', 'spatial')


def strengths(values):
    if values is None:
        return PRESETS['natural']
    if len(values) not in (8, len(KNOBS)) or not all(0 <= v <= 1 for v in values):
        raise ValueError('V6 expects eight strengths plus optional protect, all in [0, 1]')
    return Strengths(*values)
