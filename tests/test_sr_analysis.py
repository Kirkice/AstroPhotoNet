import unittest

import numpy as np

from astrophotonet.superres.analyzer import analyze


def _moffat(frame, x, y, width, beta=3, amplitude=0.6, aspect=1):
    dy, dx = np.ogrid[:frame.shape[0], :frame.shape[1]]
    r2 = ((dx - x) / aspect)**2 + (dy - y)**2
    alpha2 = (width / 2)**2 / (2**(1 / beta) - 1)
    frame += amplitude * (1 + r2 / alpha2)**-beta


class AnalysisTests(unittest.TestCase):
    def test_noise_and_subpixel_moffat_widths(self):
        rng = np.random.default_rng(42)
        for beta, width, white in ((2.1, 2.0, 255), (4.5, 3.2, 65535)):
            with self.subTest(beta=beta):
                frame = rng.normal(0.1, 0.004, (288, 96)).astype(np.float32)
                for y in (32, 128, 255.7):
                    for x in (24.3, 70.6):
                        _moffat(frame, x, y, width, beta)
                # One anomalous source must not determine the frame PSF.
                _moffat(frame, 36, 90, 4.5)
                frame = np.rint(frame * white) / np.float32(white)
                quality = analyze(frame, 'quality')
                np.testing.assert_allclose(quality.sigma, width * 0.4 / 2.355, atol=0.025)
                self.assertGreater(quality.stars[256, 24], 0.8)
                self.assertGreater(quality.stars[256, 25], quality.stars[256, 27])
                fast = analyze(frame, 'fast')
                self.assertFalse(fast.sigma.any())
                np.testing.assert_array_equal(fast.stars, quality.stars)
                # Insufficient spatial support: retain the robust global fit.
                np.testing.assert_array_equal(analyze(frame, 'pro').sigma, quality.sigma)

    def test_blends_clipping_streaks_and_hot_pixels_do_not_seed_psf(self):
        frame = np.full((96, 112), 0.12, np.float32)
        for y in (16, 48, 80):
            _moffat(frame, 12, y, 2.2, amplitude=1.2)
            _moffat(frame, 36, y, 1.6, aspect=3)
            _moffat(frame, 60, y, 2)
            _moffat(frame, 64, y, 2)
            frame[y, 88] = 0.8
        np.minimum(frame, 1, out=frame)
        result = analyze(frame, 'pro')
        self.assertFalse(result.stars.any())
        self.assertFalse(result.sigma.any())
        # Two real isolated stars still provide interpolation guidance but
        # cannot establish a reliable blur for deconvolution.
        _moffat(frame, 88, 32, 2.4)
        _moffat(frame, 88, 64, 2.4)
        result = analyze(frame, 'quality')
        self.assertGreater(result.stars[32, 88], 0.9)
        self.assertFalse(result.sigma.any())

    def test_spatial_width_is_smooth_and_tracks_local_seeing(self):
        frame = np.full((96, 192), 0.1, np.float32)
        for y in range(16, 96, 32):
            for x in range(16, 192, 32):
                _moffat(frame, x, y, 2 if x < 96 else 3.3)
        for quality in ('pro', 'ultra'):
            with self.subTest(quality=quality):
                sigma = analyze(frame, quality).sigma
                self.assertGreater(sigma[48, 144] - sigma[48, 48], 0.1)
                self.assertLess(abs(np.diff(sigma, axis=1)).max(), 0.01)
                self.assertGreater(sigma.min(), 0)
                self.assertLessEqual(sigma.max(), 0.65)

    def test_confidence_and_tangent_respond_to_structure_not_sky_noise(self):
        rng = np.random.default_rng(31)
        frame = rng.normal(0.25, 0.01, (96, 160)).astype(np.float32)
        frame[:, 80:] += 0.3
        result = analyze(frame, 'fast')
        self.assertGreater(result.confidence[:, 80].mean(), 0.95)
        self.assertLess(result.confidence[:, :50].mean(), 0.03)
        self.assertLess(result.cos2[:, 80].mean(), -0.95)
        self.assertLess(abs(result.sin2[:, 80]).mean(), 0.1)
        diagonal = analyze(np.tri(48, dtype=np.float32), 'fast')
        self.assertGreater(diagonal.sin2[24, 24], 0.95)

    def test_flat_and_tiny_inputs_disable_all_guidance(self):
        for shape in ((1, 1), (2, 7), (11, 11), (275, 89)):
            with self.subTest(shape=shape):
                result = analyze(np.full(shape, 0.5, np.float32), 'ultra')
                for field in vars(result).values():
                    self.assertEqual(field.shape, shape)
                    self.assertEqual(field.dtype, np.float32)
                    self.assertFalse(field.any())
