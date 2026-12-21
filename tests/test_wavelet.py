import unittest

import numpy as np
import torch

from astrophotonet.joint import JointRestorer, render_frame
from astrophotonet.model import predict_tiled
from astrophotonet.wavelet import WaveletGains, band_errors, decompose


class WaveletTests(unittest.TestCase):
    def test_reconstruction_and_linear_ramp_interior(self):
        ramp = torch.linspace(0.03, 0.3, 235).expand(1, 1, 37, -1)
        planes = tuple(decompose(ramp))
        torch.testing.assert_close(sum(planes), ramp)
        for detail in planes[:-1]:
            self.assertLess(detail[..., 62:-62].abs().max().item(), 2e-7)
        flat = torch.full((1, 1, 8, 8), 0.125)
        self.assertEqual([t.item() for t in band_errors(flat)], [0, 0, 0.125])

    def test_missing_faint_star_and_diffuse_cloud_have_recovery_gradients(self):
        y, x = torch.meshgrid(torch.arange(-64, 65), torch.arange(-64, 65), indexing='ij')
        radius = x.square() + y.square()
        pair = 0.03 * torch.stack([torch.exp(-radius/3), torch.exp(-radius/600)])[:, None]
        pred = torch.zeros_like(pair, requires_grad=True)
        fine, diffuse, base = band_errors(pred - pair)
        self.assertGreater(fine[0], base[0])
        self.assertGreater(diffuse[1], fine[1])
        (fine + diffuse + base).sum().backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue((pred.grad[:, 0, 64, 64] < 0).all())

    def test_gain_step_cannot_create_detail_in_a_flat_field(self):
        head = WaveletGains(1)
        features = torch.ones(1, 1, 16, 32)
        features[..., :16] = -1
        with torch.no_grad():
            head.weight[:, 0] = 10
            rgb = torch.full((1, 3, 16, 32), 0.125)
            self.assertLess(head(features, rgb).abs().max().item(), 1e-6)

    def test_nonzero_gain_matches_across_tile_boundaries(self):
        rng = np.random.default_rng(37)
        image = rng.integers(25, 95, (89, 147, 3), dtype=np.uint8)
        src = np.zeros((*image.shape[:2], 15), np.float32)
        src[..., :3] = image / 255
        model = JointRestorer(2).eval()
        with torch.no_grad():
            model.wavelet.bias.fill_(0.4)
            model.wavelet.weight[:, -1] = 0.5
        device = torch.device('cpu')

        def predict(tile):
            delta = predict_tiled(model.correction, src, device, tile, 96)
            return render_frame(image, delta, device)

        tiled = predict(256)
        self.assertGreater(np.abs(tiled - src[..., :3]).max(), 0.01)
        np.testing.assert_allclose(tiled, predict(352), atol=2e-6, rtol=0)
