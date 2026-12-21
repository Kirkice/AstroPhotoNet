import unittest

import numpy as np
import torch

from astrophotonet.psf import psf_centers, psf_loss


def _detect(field, noise, dtype=np.uint16):
    pixels = np.rint(field * np.iinfo(dtype).max).astype(dtype)
    rgb = np.repeat(pixels[..., None], 3, axis=2)[..., ::-1]
    empty = np.zeros(field.shape, np.uint16)
    grid = np.zeros((*noise.shape, 5), np.float32)
    grid[..., 4] = noise
    return psf_centers(rgb, (empty, empty, np.full_like(empty, 65535)), grid)


class PsfTests(unittest.TestCase):
    def test_isolated_star_not_defect_streak_or_clipped_core(self):
        y, x = np.mgrid[-15:16, :80]
        field = 0.12 + 0.5 * np.exp(-((x - 10)**2 + y**2) / 2)
        field += 0.5 * np.exp(-((x - 30)**2 / 20 + y**2 / 0.5))
        field += np.minimum(0.88, 1.1 * np.exp(-((x - 50)**2 + y**2) / 3))
        field[15, 70] = 0.8
        for dtype in (np.uint8, np.uint16):
            with self.subTest(dtype=dtype):
                centers = _detect(field, np.array([[0.005]]), dtype)
                self.assertEqual(centers.dtype, np.uint8)
                self.assertEqual(np.argwhere(centers).tolist(), [[15, 10]])

    def test_local_noise_and_single_detection_across_stripe_boundary(self):
        y, x = np.mgrid[:280, :48]
        field = 0.25 + 0.04 * sum(np.exp(-((x - col)**2 + (y - 258.5)**2) / 2) for col in (12, 36))
        centers = _detect(field, np.array([[0.002, 0.03]]))
        self.assertEqual(np.argwhere(centers).tolist(), [[258, 12]])

    def test_equal_flux_width_roundness_and_centroid_changes(self):
        # All profiles have the same aperture flux. The diagonal pair also
        # has exactly the same x/y variances as the reference square.
        profiles = torch.zeros(5, 3, 13, 16)
        for dy in (-1, 1):
            for dx in (-1, 1):
                profiles[0, :, 9 + dy, 12 + dx] = 0.25
                profiles[1, :, 9 + 2 * dy, 12 + 2 * dx] = 0.25
                profiles[2, :, 9 + dy, 13 + dx] = 0.25
            profiles[3, :, 9 + dy, 12 + dy] = 0.5
        profiles[4] = profiles[0] + 0.125
        centers = torch.zeros_like(profiles[:, :1])
        centers[:, :, 9, 12] = 1
        losses = psf_loss(profiles, profiles[:1].expand_as(profiles), centers)
        self.assertEqual(losses.shape, (5,))
        self.assertEqual(losses[0].item(), 0)
        self.assertTrue((losses[1:4] > 0).all())
        self.assertAlmostEqual(losses[4].item(), 0, places=6)

    def test_missing_star_has_recovery_gradient_only_at_supported_apertures(self):
        prediction = torch.zeros(3, 3, 8, 8, requires_grad=True)
        target = torch.zeros_like(prediction)
        target[:, :, 4, 4] = 0.3
        centers = torch.zeros_like(target[:, :1])
        centers[0, :, 4, 4] = 1
        centers[1, :, 2, 4] = 1  # incomplete background ring
        loss = psf_loss(prediction, target, centers)
        loss.sum().backward()
        self.assertGreater(loss[0].item(), 0)
        self.assertEqual(loss[1:].tolist(), [0, 0])
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertTrue((prediction.grad[0, :, 4, 4] < 0).all())
        self.assertEqual(prediction.grad[1:].abs().max().item(), 0)

    def test_confidence_weighting_ignores_unselected_sources(self):
        prediction = torch.zeros(1, 3, 16, 28)
        target = torch.zeros_like(prediction)
        target[:, :, 7, 4] = 0.5
        target[:, :, 7, 22] = 1
        centers = torch.zeros_like(target[:, :1])
        centers[:, :, 7, 4] = 1
        full = psf_loss(prediction, target, centers)
        centers[:, :, 7, 13] = 0.5
        reduced = psf_loss(prediction, target, centers)
        self.assertAlmostEqual(reduced.item(), full.item() / 1.5)
        self.assertAlmostEqual(full.item(), 0.5 / 25)
