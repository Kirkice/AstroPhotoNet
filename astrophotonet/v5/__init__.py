"""AstroFusion for stretched RGB images."""

ARCHITECTURE = 'joint-astrofusion-star-guard-v5'
KNOBS = ('overall', 'denoise', 'nebula', 'detail', 'color', 'background')
PRESETS = {
    'natural': (0.8, 0.7, 0.8, 0.6, 0.7, 0.75),
    'deep-sky': (1., 0.8, 1., 0.9, 0.85, 0.8),
    'cinematic': (1., 0.7, 0.95, 0.85, 1., 1.),
    'denoise-only': (1., 1., 0., 0., 0., 0.),
    'full': (1.,) * 6,
}
