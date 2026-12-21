import unittest
from types import SimpleNamespace

import torch

from sirlimax.v6.losses import objective


class AestheticLossTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(chroma_weight=0.6, star_weight=0.15, low_freq_weight=0.5,
                                    wavelet_weight=0.25, tone_weight=0.3)
        self.source = torch.zeros(3, 19, 32, 32)
        self.source[:, 3] = 1
        self.source[:, 5, 12:16, 12:16] = 1
        self.confidence = torch.ones(3, 1, 32, 32)
        self.confidence[1] *= 0.5
        self.confidence[2] = 0
        self.target = torch.full((3, 3, 32, 32), 0.25)
        self.reference = torch.full((3, 3, 16, 16), 0.5)

    def evaluate(self, pred, mapped):
        return objective(self.source, self.target, pred, self.confidence, mapped, self.reference, self.args)

    def test_mixed_batch_and_finite_gradients_at_black(self):
        pred = torch.zeros_like(self.target)
        pred[:, 0, 12:16, 12:16] = 1
        pred[:, 2, :8, ::2] = 0.4
        pred.requires_grad_()
        mapped = torch.zeros_like(self.reference, requires_grad=True)
        result = self.evaluate(pred, mapped)
        for name, values in result.items():
            self.assertEqual(values.shape, (3,), name)
            self.assertTrue(torch.isfinite(values).all(), name)
            if name not in ('loss', 'tone', 'low_freq'):
                self.assertGreater(values[0].item(), 0, name)
                self.assertGreater(values[1].item(), 0, name)
                self.assertLess(values[1].item(), values[0].item(), name)
                self.assertEqual(values[2].item(), 0, name)
        result['loss'].sum().backward()
        for x in (pred, mapped):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue((x.grad.abs().sum((1, 2, 3)) > 0).all())
        # A coarse RGB correction cannot choose individual pixels in a block.
        grad = pred.grad[2, :, :16, :16]
        torch.testing.assert_close(grad, grad[:, :1, :1].expand_as(grad))

    def test_equal_block_means_hide_reference_texture_only_for_c(self):
        pred = self.target.clone()
        pred[:, :, ::2] = 0.5
        pred[:, :, 1::2] = 0
        result = self.evaluate(pred, self.reference)
        self.assertEqual(result['loss'][2].item(), 0)
        self.assertGreater(result['ms_ssim'][0].item(), 0)
        self.assertGreater(result['wavelet'][0].item(), 0)
        self.assertGreater(result['contrast'][0].item(), 0)

    def test_untrusted_region_does_not_affect_neighboring_losses(self):
        self.confidence[1, :, :, 13:] = 0
        pred = self.target.clone()
        baseline = self.evaluate(pred, self.reference)
        self.target[1, :, :, 13:] = 0.95
        changed = self.evaluate(pred, self.reference)
        for name in baseline:
            torch.testing.assert_close(changed[name][1], baseline[name][1])

    def test_dust_and_structure_excluded_from_sky_regularization(self):
        self.source[0, 16] = 1
        self.source[1, 18] = 1
        self.confidence.fill_(1)
        pred = self.target.clone()
        pred[:, 0, :16, ::2] = 0.75
        result = self.evaluate(pred, self.reference)
        for name in ('sky_gradient', 'chroma_noise'):
            self.assertEqual(result[name][:2].tolist(), [0, 0])
            self.assertGreater(result[name][2].item(), 0)
