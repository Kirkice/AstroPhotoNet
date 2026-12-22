# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2005-2011 Francois Meyer (dulle at free.fr)
# Copyright (C) 2012-2021 team free-astro
# Wavelet algorithm Copyright (C) 1993, 1995 European Southern Observatory
# (Jean-Luc Starck, ESO-MIDAS, GPL-2.0-or-later).
# Modified 2026-12-22: standalone NumPy/OpenCV port of the RGB operations
# from https://github.com/gnthibault/siril at 5a77075076b8cc4265639d5c5d8f87508c9c20d9:
# src/filters/{asinh,saturation}.c and src/algos/{pave,background_extraction}.c.
# No GUI, FITS globals, GSL or external executables. Multiplicative RL below
# implements the Gaussian recipe, not Siril's RawTherapee deconvolution code.
# This program is distributed WITHOUT ANY WARRANTY; see LICENSE.md.
"""Process a stretched three-channel PNG, independently of AstroPhotoNet."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def _stretch(image, beta):
    # asinhlut_float: common gain from the channel mean, black point zero.
    # Bound it by the brightest channel instead of clipping hues separately.
    for start in range(0, len(image), 256):
        rows = image[start:start+256]
        mean = rows.mean(axis=2)
        gain = np.arcsinh(beta * mean)
        np.divide(gain, mean * math.asinh(beta), out=gain, where=mean > 0)
        rows *= (gain / np.maximum(1, rows.max(axis=2)*gain))[..., None]


def _saturate(image, amount):
    # enhance_saturation_float, full hue range and background factor 1.
    green = image[..., 1]
    threshold = np.median(green) + green.std(dtype=np.float64)
    for start in range(0, len(image), 256):
        rows = image[start:start+256]
        hls = cv2.cvtColor(rows, cv2.COLOR_BGR2HLS)
        saturation = hls[..., 2]
        np.multiply(saturation, 1+amount, out=saturation, where=hls[..., 1] > threshold)
        np.minimum(saturation, 1, out=saturation)
        cv2.cvtColor(hls, cv2.COLOR_HLS2BGR, dst=rows)


def _wavelet(plane, gains):
    # pave_2d_tfo / pave_2d_build: accumulate weighted detail as we go,
    # retaining only the current B3-spline approximation and the output.
    result = np.zeros_like(plane)
    for level, gain in enumerate(gains):
        step = 1 << level
        kernel = np.zeros(4*step+1, np.float32)
        kernel[::step] = (.0625, .25, .375, .25, .0625)
        smooth = cv2.sepFilter2D(plane, -1, kernel, kernel, borderType=cv2.BORDER_REPLICATE)
        plane -= smooth
        cv2.addWeighted(result, 1, plane, gain, 0, dst=result)
        plane = smooth
    result += plane
    return result


def _deconvolve(observed):
    # For a symmetric PSF the adjoint uses the same separable kernel.
    sigma = 1.6 / math.sqrt(8 * math.log(2))
    kernel = cv2.getGaussianKernel(9, sigma, cv2.CV_32F)
    estimate = observed.copy()
    for _ in range(2):
        ratio = cv2.sepFilter2D(estimate, -1, kernel, kernel)
        np.maximum(ratio, 1e-7, out=ratio)
        np.divide(observed, ratio, out=ratio)
        estimate *= cv2.sepFilter2D(ratio, -1, kernel, kernel)
    return estimate


def _gradient(image):
    # generate_samples / computeBackground / remove_gradient, degree one.
    # Use complete 25px samples, including on narrow portrait frames.
    height, width = image.shape[:2]
    light = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    median = np.median(light)
    limit = median + math.e * np.median(np.abs(light-median))
    points, values = [], []
    step = max(1, min(width//20, (height-25)//2))
    for y in range((height-25) % step // 2, height-24, step):
        for x in range((width-25) % step // 2, width-24, step):
            if 0 < np.median(light[y:y+25, x:x+25]) <= limit:
                points.append((1, x+12, y+12))
                values.append(np.median(image[y:y+25, x:x+25], axis=(0, 1)))
    if len(points) < 3:
        raise ValueError('insufficient background samples for a plane')
    coeff, _, rank, _ = np.linalg.lstsq(points, values, rcond=None)
    if rank < 3:
        raise ValueError('background samples do not span a plane')
    intercept, dx, dy = coeff.astype(np.float32)
    mean = image.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    image += mean - intercept - np.arange(width, dtype=np.float32)[:, None]*dx
    image -= np.arange(height, dtype=np.float32)[:, None, None]*dy


def process(image, args):
    if args.profile == 'gradient':
        _gradient(image)
        return
    detail = args.profile == 'detail'
    color = args.profile == 'color'
    if not detail and args.stretch:
        _stretch(image, args.stretch)
    if not color:
        gain = args.contrast * (.18 if detail else .09)
        gains = (1-.15*args.denoise, 1+gain, 1+.6*gain)
        for channel in range(3):
            plane = cv2.extractChannel(image, channel)
            if detail and args.contrast:
                plane = _deconvolve(plane)
            image[..., channel] = _wavelet(plane, gains)
    if args.color:
        np.clip(image, 0, 1, out=image)
        _saturate(image, (.22 if color else .08)*args.color)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--profile', choices=('balanced', 'detail', 'color', 'gradient'), default='balanced')
    cli.add_argument('--stretch', type=float, default=1.3, help='Asinh beta, 0 to disable')
    for key in ('color', 'contrast', 'denoise'):
        cli.add_argument('--'+key, type=float, default=1.)
    args = cli.parse_args()
    if not (0 <= args.stretch <= 1000 and all(0 <= k <= 1 for k in (args.color, args.contrast, args.denoise))):
        cli.error('expected stretch in [0,1000] and strengths in [0,1]')
    if args.output.suffix.lower() != '.png':
        cli.error('output must be a new PNG')
    try:
        data = cv2.imdecode(np.fromfile(args.source, np.uint8), cv2.IMREAD_UNCHANGED)
        if (data is None or data.ndim != 3 or data.shape[2] != 3 or min(data.shape[:2]) < 64
                or data.dtype not in (np.uint8, np.uint16)):
            cli.error('expected a three-channel 8/16-bit image of at least 64 x 64')
        image = np.divide(data, np.iinfo(data.dtype).max, dtype=np.float32)
        del data
        process(image, args)
        np.clip(image, 0, 1, out=image)
        image *= 65535
        np.rint(image, out=image)
        ok, encoded = cv2.imencode('.png', image.astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            cli.error('PNG encoding failed')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('xb') as stream:
            stream.write(encoded)
    except (OSError, ValueError, cv2.error) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
