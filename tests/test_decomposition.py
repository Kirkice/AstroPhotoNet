import unittest

import numpy as np

from astrophotonet.decomposition import decompose


class DecompositionTests(unittest.TestCase):
    def test_additive_rgb_and_partition_on_odd_noisy_field(self):
        y, x = np.mgrid[:153, :211]
        rng = np.random.default_rng(7)
        rgb = rng.normal(0.12, 0.008, (153, 211, 3))
        rgb += np.exp(-((x - 95)**2 + (y - 71)**2) / 800)[..., None] * [0.3, 0.1, 0.05]
        for cx, cy in ((0, 30), (96, 73), (101, 74), (210, 152)):
            rgb += np.exp(-((x - cx)**2 + (y - cy)**2) / 6)[..., None] * 0.87
        rgb = rgb.clip(0, 1).astype(np.float32)
        original = rgb.copy()
        layers = decompose(rgb)
        np.testing.assert_array_equal(rgb, original)
        for name, layer in layers.items():
            self.assertEqual(layer.shape, x.shape if name.endswith('_mask') else rgb.shape)
            self.assertEqual(layer.dtype, np.float32)
            self.assertGreaterEqual(layer.min(), 0)
            self.assertLessEqual(layer.max(), 1)
        np.testing.assert_allclose(layers['stars'] + layers['nebula'] + layers['sky'], rgb, atol=1e-7, rtol=0)
        total = layers['star_mask'] + layers['nebula_mask'] + layers['sky_mask']
        np.testing.assert_allclose(total, 1, atol=1e-7, rtol=0)
        self.assertGreater(layers['stars'][30, 0, 0], 0.6)
        self.assertGreater(layers['stars'][73, 96, 1], 0.5)

    def test_stars_leave_a_colored_sky_under_core_and_wings(self):
        y, x = np.mgrid[:129, :129]
        sky = np.array([0.12, 0.16, 0.2], np.float32)
        profile = np.exp(-((x - 64)**2 + (y - 64)**2) / 8)
        rgb = (sky + profile[..., None] * [0.65, 0.4, 0.22]).astype(np.float32)
        layers = decompose(rgb)
        residual = layers['nebula'] + layers['sky']
        np.testing.assert_allclose(residual[64, 64], sky, atol=0.005)
        self.assertGreater(layers['stars'][64, 68, 0], 0.07)
        self.assertTrue(np.all(residual >= sky - 1e-6))
        self.assertTrue(np.any((layers['star_mask'] > 0) & (layers['star_mask'] < 1)))

    def test_undersampled_pair_on_a_nebula_is_not_left_in_diffuse_light(self):
        y, x = np.mgrid[:192, :256]
        cloud = np.exp(-((x - 128)**2 + (y - 96)**2) / 2700)
        base = 0.12 + cloud[..., None] * [0.24, 0.06, 0.15]
        rgb = base.copy()
        for cx in (123, 127):
            rgb += 0.31 * np.exp(-((x - cx)**2 + (y - 94)**2) / (2 * 0.53**2))[..., None]
        result = decompose(rgb.astype(np.float32))
        for cx in (123, 127):
            np.testing.assert_allclose(result['stars'][94, cx], 0.31, atol=0.02)
            self.assertGreater(result['nebula'][94, cx, 0], 0.20)
        self.assertLess(result['star_mask'][96, 153], 0.05)

    def test_small_star_does_not_take_its_reflection_nebula_with_it(self):
        y, x = np.mgrid[:192, :192]
        r2 = (x - 94)**2 + (y - 94)**2
        cloud = 0.12 + 0.6 * np.exp(-r2 / (2 * 13**2))
        field = np.minimum(1, cloud + 0.32 * np.exp(-r2 / 2))
        result = decompose(np.repeat(field[..., None], 3, axis=2).astype(np.float32))
        self.assertGreater(result['nebula'][94, 104, 0], 0.38)
        self.assertLess(result['star_mask'][94, 104], 0.05)

    def test_saturated_star_with_wings_is_not_a_nebula(self):
        y, x = np.mgrid[:256, :256]
        profile = np.exp(-((x - 130)**2 + (y - 121)**2) / (2 * 8**2))
        rgb = np.repeat(np.minimum(0.14 + 1.4 * profile, 1)[..., None], 3, axis=2)
        result = decompose(rgb.astype(np.float32))
        self.assertLess(result['nebula'][121, 130, 0], 0.02)
        self.assertGreater(result['stars'][121, 146, 0], 0.16)
        self.assertLess(result['star_mask'][40, 40], 0.01)

    def test_oblique_spikes_but_not_a_nearby_filament(self):
        y, x = np.mgrid[-144:145, -144:145]
        angle = np.deg2rad(27.3)
        d = x * np.sin(angle) - y * np.cos(angle)
        r = np.hypot(x, y)
        core = 1.5 * np.exp(-r**2 / 32)
        spike = 0.19 * np.exp(-d**2 / 1.5 - r / 95)
        filament = 0.21 * np.exp(-(y - 41)**2 / 3 - (x + 64)**2 / 800)
        image = np.minimum(1, 0.13 + core + spike + filament)
        layers = decompose(np.repeat(image[..., None], 3, axis=2).astype(np.float32))
        ray = (np.abs(d) < 0.55) & (r > 42) & (r < 90)
        self.assertGreater(layers['stars'][ray, 0].mean(), 0.065)
        self.assertLess(layers['stars'][185, 80, 0], 0.01)
        self.assertGreater(layers['nebula'][185, 80, 0], 0.17)

    def test_full_scale_saturated_star_with_long_spikes(self):
        y, x = np.ogrid[-240:241, -820:821]
        r = np.hypot(x, y)
        spike = 0.12 * np.exp(-y**2 / 7 - r / 900)
        image = np.minimum(1, 0.15 + 1.6 * np.exp(-r**2 / (2 * 20**2)) + spike)
        layers = decompose(np.repeat(image[..., None], 3, axis=2).astype(np.float32))
        self.assertGreater(layers['stars'][240, 820, 0], 0.8)
        self.assertLess(layers['nebula'][240, 820, 0], 0.02)
        self.assertGreater(layers['stars'][240, 1220, 0], 0.065)

    def test_saturated_core_preserves_curved_colour_gradient(self):
        y, x = np.mgrid[-160:161, -160:161]
        radius = np.hypot(x, y)
        bend = (x*x - y*y) / 160**2
        field = 0.22 + bend[..., None] * [0.18, -0.10, 0.08]
        image = np.minimum(field + 1.35 * np.exp(-radius[..., None]**2 / 288), 1)
        layers = decompose(image.astype(np.float32))
        restored = layers['nebula'] + layers['sky']
        # A uniform or planar core loses the opposing curvatures in red/green.
        measured = restored[160, 190] + restored[160, 130] - restored[190, 160] - restored[130, 160]
        np.testing.assert_allclose(measured, 4 * (30 / 160)**2 * np.array([0.18, -0.10, 0.08]), atol=0.005)
        self.assertLess(np.max(np.abs(restored[radius < 60] - field[radius < 60])), 0.008)
        np.testing.assert_allclose(restored + layers['stars'], image, atol=1.5e-7)

    def test_wide_halo_keeps_asymmetric_blue_dust(self):
        y, x = np.mgrid[-144:145, -144:145]
        r = np.hypot(x, y)
        halo = 0.24 / (1 + (r / 24)**2)
        source = 0.1 + 1.3 * np.exp(-r**2 / 32) + halo
        dust = np.exp(-((x - 52)**2 / 400 + (y - 10)**2 / 120))
        rgb = source[..., None] + dust[..., None] * [0.025, 0.07, 0.22]
        layers = decompose(rgb.clip(0, 1).astype(np.float32))
        ring = (r > 36) & (r < 55)
        self.assertGreater(layers['stars'][ring, 0].mean(), 0.65 * halo[ring].mean())
        self.assertGreater(layers['nebula'][154, 196, 2], 0.18)
        self.assertLess(layers['stars'][154, 196, 2], 0.07)
        np.testing.assert_allclose(layers['stars'] + layers['sky'] + layers['nebula'],
                                   rgb.clip(0, 1), atol=1.5e-7)

    def test_emission_and_absorption_against_a_gradient(self):
        y, x = np.mgrid[:192, :256]
        sky = 0.16 + 0.08 * x / 255 + 0.03 * y / 191
        cloud = np.exp(-((x - 65)**2 + (y - 96)**2) / 600)
        dust = np.exp(-((x - 190)**2 + (y - 96)**2) / 450)
        rgb = (sky - 0.09 * dust)[..., None] + cloud[..., None] * [0.26, 0.04, 0.01]
        layers = decompose(rgb.astype(np.float32))
        for cx in (65, 190):
            self.assertGreater(layers['nebula_mask'][96, cx], 0.8)
            self.assertLess(layers['star_mask'][96, cx], 0.05)
        self.assertGreater(layers['sky_mask'][30, 128], 0.9)
        self.assertGreater(layers['nebula'][96, 65, 0], 0.2)
        np.testing.assert_allclose(layers['sky'][96, 65], sky[96, 65], atol=0.02)
        np.testing.assert_allclose(layers['sky'][96, 190], rgb[96, 190], atol=0.005)

    def test_wide_faint_emission_does_not_raise_sky(self):
        y, x = np.mgrid[:320, :448]
        sky = (0.11 + x * 0.00012 + y * 0.00007)[..., None]
        cloud = np.exp(-0.5 * (((x - 235) / 95)**2 + ((y - 155) / 61)**2))
        emission = cloud[..., None] * [0.04, 0.012, 0.025]
        noise = np.random.default_rng(62).normal(0, 0.006, emission.shape)
        layers = decompose((sky + emission + noise).astype(np.float32))
        for region in (cloud > 0.6, (cloud > 0.14) & (cloud < 0.28)):
            recovered = layers['nebula'][region, 0].mean()
            self.assertGreater(recovered, 0.75 * emission[region, 0].mean())
            self.assertLess(abs((layers['sky'][region, 0] - sky[region, 0]).mean()), 0.003)

    def test_empty_curved_sky_is_not_diffuse_emission(self):
        y, x = np.mgrid[-1:1:320j, -1:1:448j]
        sky = (0.17 + 0.034 * x - 0.026 * y - 0.04 * (x*x + y*y))[..., None]
        noise = np.random.default_rng(19).normal(0, 0.007, (*x.shape, 3))
        layers = decompose((sky + noise).astype(np.float32))
        self.assertLess(layers['nebula_mask'].mean(), 0.05)
        self.assertLess(layers['nebula'].mean(), 0.0005)

    def test_hot_pixel_and_thin_filament_are_not_stars(self):
        y, x = np.mgrid[:128, :192]
        ridge = np.exp(-(x - 96)**2 / 8 - (y - 64)**2 / 800)
        rgb = np.repeat((0.1 + 0.4 * ridge)[..., None], 3, axis=2).astype(np.float32)
        rgb[32, 32] = 1
        layers = decompose(rgb)
        self.assertEqual(layers['star_mask'][32, 32], 0)
        self.assertEqual(layers['star_mask'][64, 96], 0)
        self.assertGreater(layers['nebula_mask'][64, 96], 0.5)

    def test_flat_fields_including_tiny_frames_stay_sky(self):
        for shape, value in (((1, 1, 3), 0), ((7, 2, 3), 1), ((65, 81, 3), 0.17)):
            with self.subTest(shape=shape):
                rgb = np.full(shape, value, np.float32)
                layers = decompose(rgb)
                np.testing.assert_array_equal(layers['sky'], rgb)
                np.testing.assert_array_equal(layers['sky_mask'], 1)
