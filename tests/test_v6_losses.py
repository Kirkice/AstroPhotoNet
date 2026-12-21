import unittest
from types import SimpleNamespace

import torch

from astrophotonet.v6.losses import _continuity, loss_weights, objective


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

    def evaluate(self, pred, mapped, baseline=None):
        return objective(self.source, self.target, pred, self.confidence, mapped, self.reference,
                         self.args, baseline=baseline)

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
            if name in ('psf', 'faint', 'ring', 'sky_bias', 'continuity', 'clipping', 'nebula'):
                # A broad color mask without measured PSF centers is not photometry.
                self.assertEqual(values.tolist(), [0., 0., 0.])
            elif name not in ('loss', 'tone', 'low_freq'):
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

    def test_nebula_recovers_dim_ridges_and_dust_without_copying_stars(self):
        self.args.nebula_weight = .5
        self.source[:, 4] = 1
        self.source[:, 5] = 0
        self.target[..., 9:13] += .02
        self.target[..., 19:23] -= .02
        flat = torch.full_like(self.target, .25, requires_grad=True)
        loss = self.evaluate(flat, self.reference)['nebula']
        self.assertGreater(loss[0], 0)
        torch.testing.assert_close(loss[1], loss[0] / 2)
        self.assertEqual(loss[2], 0)
        loss.sum().backward()
        self.assertLess(flat.grad[0, :, :, 9:13].mean(), 0)
        self.assertGreater(flat.grad[0, :, :, 19:23].mean(), 0)
        self.assertTrue(torch.isfinite(flat.grad).all())
        self.assertFalse(self.evaluate(self.target, self.reference)['nebula'].any())
        self.source[0, 14, :, 8::16] = 1
        self.confidence[1, :, :, 9:23] = 0
        self.assertFalse(self.evaluate(flat, self.reference)['nebula'].any())

    def test_proposal_penalty_has_gradient_before_saturation_and_ignores_tier_c(self):
        self.args.clipping_weight = .25
        proposal = self.target.clone()
        proposal[:, 0] = -.1
        proposal[:, 2] = 1.1
        proposal.requires_grad_()
        terms = objective(self.source, self.target, self.target, self.confidence,
                          self.reference, self.reference, self.args, proposal=proposal)
        torch.testing.assert_close(terms['clipping'], torch.tensor([.08, .04, 0.]))
        terms['loss'].sum().backward()
        self.assertTrue((proposal.grad[0, 0] < 0).all())
        self.assertTrue((proposal.grad[0, 2] > 0).all())
        self.assertEqual(proposal.grad[2].abs().sum(), 0)

    def test_broad_gradient_is_measured_at_every_octave(self):
        target = torch.full((1, 3, 256, 256), .3)
        trust = torch.ones_like(target[:, :1])
        delta = torch.arange(256).float().view(1, 1, 1, 256).expand_as(target) / 4096
        for n in range(1, 8):
            # Horizontal block means differ by size/4096. Vertical differences vanish.
            expected = (2**(n+1) - 2) / (2 * n * 4096)
            self.assertAlmostEqual(_continuity(delta, target, trust, 2**n).item(), expected, places=6)
        self.assertEqual(_continuity(delta, target, trust * 0, 128).item(), 0)

    def test_continuity_targets_faint_color_steps_not_stars_or_real_edges(self):
        self.args.continuity_weight = .5
        self.source[:, 16] = 1
        self.target[:, 2] += torch.arange(32) * .001
        pred = self.target.clone()
        pred[:, 2, :, 16:] += .04
        pred.requires_grad_()
        loss = self.evaluate(pred, self.reference)['continuity']
        self.assertGreater(loss[0], 0)
        torch.testing.assert_close(loss[1], loss[0] * .5)
        self.assertEqual(loss[2], 0)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(pred.grad[0, 2, :, 16:].sum(), 0)
        self.assertEqual(pred.grad[:, :, 12:16, 12:16].abs().sum(), 0)
        self.target[:, 2, :, 16:] += .15
        with torch.no_grad():
            altered = self.target.clone()
            altered[:, 2, :, 16:] += .1
            altered[:, :, 12:16, 12:16] = 1.
            torch.testing.assert_close(self.evaluate(altered, self.reference)['continuity'], torch.zeros(3))

    def test_faint_floor_uses_mapped_signed_aperture_flux_and_recovers_erased_stars(self):
        self.confidence.fill_(1)
        self.source[:, 14, 12, 14] = 1
        self.source[:, :3] = 0.25
        self.source[:, :3, 11:14, 13:16] += 0.125
        baseline = (self.source[:, :3] * 0.5).requires_grad_()
        pred = torch.full_like(self.target, 0.375)
        # Different sky level, but the last two retain 80% and 150% of the
        # tone-mapped flux. Neither should be pushed back to the input level.
        pred[1:, :, 11:14, 13:16] += torch.tensor([0.8, 1.5])[:, None, None, None] * 0.0625
        pred.requires_grad_()
        self.args.psf_weight = 0.
        result = self.evaluate(pred, self.reference, baseline)
        torch.testing.assert_close(result['faint'], torch.tensor([0.75 * 0.0625 * 9 / 25, 0., 0.]))
        result['faint'].sum().backward()
        self.assertIsNone(baseline.grad)
        self.assertTrue((pred.grad[0, :, 12, 14] < 0).all())
        self.assertTrue((pred.grad[0, :, 12, 17] > 0).all())
        self.assertEqual(pred.grad[1:].abs().max(), 0)
        self.args.faint_floor = 0.9
        self.assertGreater(self.evaluate(pred, self.reference, baseline)['faint'][1], 0)

    def test_geometry_tracks_shift_at_constant_flux_and_bright_loss_is_not_faint(self):
        self.source[:, 14, 12, 14] = 1
        self.source[:, :3, 11:14, 13:16] = 0.5
        pred = torch.zeros_like(self.target)
        pred[0, :, 11:14, 14:17] = 0.5
        pred.requires_grad_()
        result = self.evaluate(pred, self.reference)
        self.assertGreater(result['psf'][0], 0)
        self.assertGreater(result['psf'][1], 0)
        self.assertEqual(result['psf'][2], 0)
        self.assertEqual(result['faint'].abs().max(), 0)
        result['psf'].sum().backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(pred.grad[0].abs().sum(), 0)
        self.assertEqual(pred.grad[2].abs().sum(), 0)
        self.args.psf_weight = 0.
        disabled = self.evaluate(pred, self.reference)
        torch.testing.assert_close(result['loss'] - disabled['loss'], 0.05 * result['psf'])

    def test_faint_centers_require_complete_and_trusted_apertures(self):
        self.source[:, 14, 12, 14] = 1
        self.source[:, :3, 12, 14] = 0.05
        self.source[1, 14, 12, 14] = 0
        self.source[1, 14, 2, 14] = 1
        self.source[1, :3, 2, 14] = 0.05
        self.confidence[2].fill_(1)
        self.confidence[2, 0, 12, 14] = 0
        pred = torch.zeros_like(self.target)
        self.args.faint_weight = 0.4
        result = self.evaluate(pred, self.reference)
        self.assertGreater(result['faint'][0], 0)
        self.assertEqual(result['faint'][1:].tolist(), [0., 0.])
        weights = loss_weights(self.args)
        self.assertEqual(set(weights), set(result) - {'loss'})
        self.args.faint_weight = 0.
        disabled = self.evaluate(pred, self.reference)
        torch.testing.assert_close(result['loss'] - disabled['loss'], 0.4 * result['faint'])

    def test_dark_ring_is_one_sided_and_excludes_untrusted_stars(self):
        self.args.ring_weight = 0.3
        self.source[:, 14, 16, 16] = 1
        y, x = torch.meshgrid(torch.arange(32), torch.arange(32), indexing='ij')
        ring = ((x - 16).float().square() + (y - 16).float().square()).sqrt().round() == 5
        pred = self.target.clone()
        pred[:, :, ring] -= .05
        base = self.target.clone()
        base[1, :, ring] -= .06
        pred.requires_grad_()
        result = self.evaluate(pred, self.reference, base)
        torch.testing.assert_close(result['ring'], torch.tensor([.049, 0., 0.]))
        result['ring'].sum().backward()
        self.assertTrue((pred.grad[0, :, ring] < 0).all())
        self.source[:, 14].zero_()
        self.source[:, 14, 8, 16] = 1
        self.assertEqual(self.evaluate(pred, self.reference, base)['ring'].sum(), 0)

    def test_background_bias_detects_flat_cast_but_excludes_dust_and_tier_c(self):
        self.args.sky_bias_weight = .5
        self.source[1, 16] = 1
        pred = self.target.clone()
        pred[:, 0] += .09
        result = self.evaluate(pred, self.reference)
        torch.testing.assert_close(result['sky_bias'], torch.tensor([.03, 0., 0.]))
        self.assertLess(result['sky_gradient'][0], 1e-6)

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
