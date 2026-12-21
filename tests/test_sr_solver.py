import unittest

import torch
from torch.nn import functional as F

from astrophotonet.superres.solver import _Camera, refine


class SolverTests(unittest.TestCase):
    def test_fractional_pixel_footprints(self):
        camera = _Camera((3, 3), torch.zeros(2, 2))
        # The upper-left detector covers one whole pixel, two half pixels
        # and one quarter pixel. The central sample reaches all detectors.
        weights = torch.tensor([[4., 2., 0.], [2., 1., 0.], [0., 0., 0.]]) / 9
        torch.testing.assert_close(camera.adjoint(torch.tensor([[1., 0.], [0., 0.]])), weights)
        image = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        expected = torch.tensor([[4., 8.], [16., 20.]]) / 3
        torch.testing.assert_close(camera.forward(image), expected)

    def test_spatial_psf_preserves_dc_and_has_matched_backprojection(self):
        rng = torch.Generator().manual_seed(14)
        sigma = torch.linspace(0, 0.65, 48).reshape(6, 8)
        residual = torch.randn(sigma.shape, generator=rng)
        for scale in (1.5, 2, 3, 4):
            with self.subTest(scale=scale):
                image = torch.randn(int(6 * scale), int(8 * scale), generator=rng)
                camera = _Camera(image.shape, sigma)
                torch.testing.assert_close(camera.forward(torch.ones_like(image)), torch.ones_like(sigma))
                lhs = (camera.forward(image) * residual).sum()
                rhs = (image * camera.adjoint(residual)).sum()
                torch.testing.assert_close(lhs, rhs, rtol=1e-5, atol=2e-6)

    def test_blur_acts_only_where_requested(self):
        sigma = torch.zeros(8, 16)
        sigma[:, 8:] = 0.65
        stars = torch.zeros(16, 32)
        stars[8, 8] = stars[8, 24] = 1
        measured = _Camera(stars.shape, sigma).forward(stars)
        self.assertAlmostEqual(measured[4, 4].item(), 0.25)
        self.assertEqual(measured[4, 3].item(), 0)
        self.assertLess(measured[4, 12].item(), 0.20)
        self.assertGreater(measured[4, 11].item(), 0.01)

    def test_smooth_ramp_survives_including_endpoints(self):
        ramp = 0.12 + torch.arange(24)[None] / 40 + torch.arange(16)[:, None] / 90
        observed = F.avg_pool2d(ramp[None, None], 2)[0, 0]
        zeros = torch.zeros_like(observed)
        result = refine(ramp, observed, zeros, zeros, 25)
        torch.testing.assert_close(result, ramp, rtol=0, atol=2e-6)

    def test_regularization_damps_unobservable_checkerboard(self):
        observed = torch.full((8, 12), 0.25)
        checker = (torch.arange(16)[:, None] + torch.arange(24)[None]) % 2
        initial = 0.25 + 0.002 * (2 * checker - 1)
        zeros = torch.zeros_like(observed)
        result = refine(initial, observed, zeros, zeros, 25)
        self.assertLess((result - 0.25).square().mean(), (initial - 0.25).square().mean() * 0.25)

    def test_isolated_clipping_does_not_drive_unbounded_updates(self):
        observed = torch.full((8, 12), 0.1)
        observed[4, 6] = 1
        initial = torch.full((16, 24), 0.1)
        result = refine(initial, observed, torch.zeros_like(observed), torch.ones_like(observed), 8)
        self.assertGreater(result.max(), 0.12)
        self.assertLess(result.max(), 0.35)

    def test_recovers_a_smooth_star_from_known_blur(self):
        # Generate the observation analytically, independently of _Camera:
        # convolving a Gaussian with a unit-width PSF adds one to its variance.
        r2 = (torch.arange(32)[:, None] - 15.5).square() + (torch.arange(40)[None] - 19.5).square()
        truth = 0.1 + 0.7 * torch.exp(-r2 / 18)
        blurred = 0.1 + 0.63 * torch.exp(-r2 / 20)
        observed = F.avg_pool2d(blurred[None, None], 2)[0, 0]
        result = refine(blurred, observed, torch.full_like(observed, 0.5), torch.ones_like(observed), 25)
        self.assertLess((result - truth).square().mean(), (blurred - truth).square().mean() * 0.5)
        self.assertGreaterEqual(result.min(), 0)
        self.assertLessEqual(result.max(), 1)
