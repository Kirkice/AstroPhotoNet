import unittest

import numpy as np

from astrophotonet.sky import sky_grid


def _priors(shape):
    return (np.full(shape, 65535, np.uint16), np.zeros(shape, np.uint16), np.zeros(shape, np.uint16))


class SkyGridTests(unittest.TestCase):
    def test_color_gradient_survives_cloud_stars_and_missed_emission(self):
        h, w = 288, 384

        def background(y, x):
            return np.stack((4000 + 12*x + 5*y, 8000 - 4*x + 6*y, 9000 - 9*y + 2*x), axis=-1)

        rgb = background(*np.indices((h, w))).astype(np.uint16)
        sky, nebula, stars = _priors((h, w))
        cloud = np.s_[h//3:2*h//3, w//3:2*w//3]
        core = np.s_[:h//6, -w//6:]
        for area, mask in ((cloud, nebula), (core, stars)):
            rgb[area] = [48000, 31000, 26000]
            sky[area] = 0
            mask[area] = 65535
        rgb[h//6:h//3, w//6:w//3, 0] += 18000  # unmasked red emission
        grid = sky_grid(rgb, (sky, nebula, stars))
        y, x = np.indices(grid.shape[:2])
        y = (y + 0.5) / grid.shape[0]
        x = (x + 0.5) / grid.shape[1]
        expected = background(y*h - 0.5, x*w - 0.5)
        np.testing.assert_allclose(grid[..., :3] * 65535, expected, atol=12)
        confidence = grid[..., 3]
        self.assertGreater(confidence[-1, 0], 0.8)
        self.assertEqual(confidence[0, -1], 0)
        self.assertEqual(confidence[(abs(y - 0.5) < 0.16) & (abs(x - 0.5) < 0.16)].max(), 0)
        self.assertEqual(confidence[(abs(y - 0.25) < 0.08) & (abs(x - 0.25) < 0.08)].max(), 0)
        self.assertLess(grid[..., 4].max(), 1 / 65535)

    def test_noise_is_local_luma_sigma_even_over_diffuse_signal(self):
        h, w = 256, 384
        sky, nebula, stars = _priors((h, w))
        sky[:, w//2:] = 0
        nebula[:, w//2:] = 65535
        sigma = np.where(np.arange(w) < w//2, 0.004, 0.025)
        green = 0.2 + np.arange(h)[:, None] / 1024 + np.random.default_rng(13).normal(size=(h, w)) * sigma
        rgb = np.full((h, w, 3), 12000, np.uint16)
        rgb[..., 1] = np.rint(green * 65535)
        noise = sky_grid(rgb, (sky, nebula, stars))[..., 4]
        self.assertAlmostEqual(np.median(noise[:, :noise.shape[1]//2]), 0.004 * 0.7152, delta=0.0005)
        self.assertAlmostEqual(np.median(noise[:, -noise.shape[1]//2:]), 0.025 * 0.7152, delta=0.003)

    def test_small_rgb_view_and_absent_sky(self):
        rgb = np.array([[[51, 34, 17]]], dtype=np.uint8)[..., ::-1]
        grid = sky_grid(rgb, _priors((1, 1)))
        self.assertEqual(grid.dtype, np.float32)
        self.assertTrue(grid.flags.c_contiguous)
        np.testing.assert_allclose(grid[0, 0, :3], rgb[0, 0] / 255)
        self.assertLess(grid[0, 0, 3], 0.05)
        self.assertEqual(grid[0, 0, 4], 0)

        for shape in ((1, 77), (73, 1), (31, 29)):
            blank = np.zeros((*shape, 3), np.uint16)
            np.testing.assert_array_equal(sky_grid(blank, _priors(shape)), 0)
        source = np.full((95, 113, 3), 127, np.uint8)
        stars, sky, nebula = _priors(source.shape[:2])
        np.testing.assert_array_equal(sky_grid(source, (sky, nebula, stars)), 0)
