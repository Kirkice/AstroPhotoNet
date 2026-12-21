import unittest

import torch

from astrophotonet.v6.controls import strengths
from astrophotonet.v6.detail import DetailHeads, contrast_delta, guard_wavelet, star_delta


def _star():
    y, x = torch.meshgrid(torch.arange(-24, 25), torch.arange(-26, 27), indexing='ij')
    radius = x.square() + y.square()
    scene = torch.zeros(1, 19, *radius.shape)
    scene[:, :3] = 0.125 + torch.tensor([0.6, 0.42, 0.28])[:, None, None] * torch.exp(-radius / 5)
    scene[:, 5] = (radius <= 9).float()
    scene[:, 15] = 0.8
    scene[:, 17] = 1 - scene[:, :3].amax(dim=1)
    return scene


class DetailTests(unittest.TestCase):
    def test_guard_reduces_new_steps_but_not_denoising_or_star_cores(self):
        source = torch.zeros(3, 19, 32, 32)
        source[1, :3, :, 16:] = .2
        source[2, 5] = 1
        detail = torch.zeros(3, 1, 32, 32)
        detail[:, :, :, 16:] = .05
        detail[1].neg_()
        detail.requires_grad_()
        result = guard_wavelet(source, detail, .8)
        self.assertLess(result[0, 0, 0, 16] - result[0, 0, 0, 15], .04)
        self.assertTrue((result[0] >= 0).all())
        faint = guard_wavelet(source[:1], detail[:1] * .02, .8)
        torch.testing.assert_close(faint, detail[:1] * .02, atol=1e-6, rtol=0)
        torch.testing.assert_close(result.sum(), detail.sum())
        torch.testing.assert_close(result[..., :15], detail[..., :15])
        torch.testing.assert_close(result[1:], detail[1:])
        result.sum().backward()
        self.assertTrue(torch.isfinite(detail.grad).all())

    def test_guard_does_not_diffuse_existing_structure_next_to_new_step(self):
        source = torch.zeros(1, 19, 32, 32)
        source[:, :3, :, 14:] = .04
        source[:, 4, :16] = .5
        detail = torch.zeros_like(source[:, :1])
        detail[..., 16:] = .08
        legacy = guard_wavelet(source, detail, .8)
        self.assertGreater(legacy[..., 13].mean(), 0)
        result = guard_wavelet(source, detail, .8, 1.)
        torch.testing.assert_close(result[..., :16, :15], detail[..., :16, :15])
        torch.testing.assert_close(result[..., 16:, :], legacy[..., 16:, :])
        self.assertLess(result[..., 16].mean(), .08)
        torch.testing.assert_close(result.sum(), detail.sum())

    def test_zero_heads_exact_identity_and_all_gains_trainable(self):
        x = _star()
        x[:, :3] += torch.linspace(0, 0.1, x.size(3))
        heads = DetailHeads(2)
        detail = heads(torch.ones_like(x[:, :2]), x)
        wave, contrast, stars = detail.split((1, 4, 4), dim=1)
        changes = (wave, contrast_delta(x[:, :3], contrast), star_delta(x, stars))
        for change in changes:
            self.assertTrue((change == 0).all())
        probe = torch.rand(x[:, :3].shape, generator=torch.Generator().manual_seed(21))
        (sum(changes) * probe).sum().backward()
        for param in heads.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertTrue((param.grad.reshape(param.size(0), -1).abs().sum(1) > 0).all())

    @torch.no_grad()
    def test_flat_fields_do_not_reveal_gain_edges_even_on_tiny_frames(self):
        heads = DetailHeads(1)
        heads.weight.fill_(3)
        for h, w in ((1, 1), (2, 13), (35, 47)):
            x = torch.full((1, 19, h, w), 0.25)
            features = torch.ones_like(x[:, :1])
            features[..., :w // 2] = -1
            wave, contrast, stars = heads(features, x).split((1, 4, 4), dim=1)
            for change in (wave, contrast_delta(x[:, :3], contrast), star_delta(x, stars)):
                self.assertEqual(change.shape[-2:], (h, w))
                self.assertLess(change.abs().max().item(), 1e-6)

    @torch.no_grad()
    def test_wavelet_only_boosts_supported_detail_and_cuts_noise(self):
        x = torch.zeros(4, 19, 25, 27)
        x[:, :3, 12, 13] = 1
        x[1::2, 15] = 1
        features = torch.ones_like(x[:, :1])
        features[2:] = -1
        heads = DetailHeads(1)
        heads.weight.fill_(1)
        change = heads(features, x)[:, 0]
        self.assertTrue((change[[0, 3]] == 0).all())
        self.assertGreater(change[1, 12, 13], 0)
        self.assertLess(change[2, 12, 13], 0)

    @torch.no_grad()
    def test_low_snr_caps_sharpening_but_allows_smoothing(self):
        x = torch.zeros(3, 19, 25, 27)
        x[:, :3, 12, 13] = 1
        x[:, 15] = torch.tensor([0., 0.1, 1.])[:, None, None]
        # Even a high dust score should not bypass a lack of signal.
        x[:, 16] = 1
        heads = DetailHeads(1)
        heads.weight.fill_(10)
        features = torch.ones_like(x[:, :1])
        boosted = heads(features, x)
        legacy = heads(features, x, legacy=True)
        self.assertTrue((boosted[0, :5] == 0).all())
        self.assertLess(boosted[1, 0, 12, 13], legacy[1, 0, 12, 13])
        self.assertLess(boosted[1, 1:5].max(), 0.12)
        torch.testing.assert_close(boosted[2], legacy[2])
        torch.testing.assert_close(heads(-features, x), heads(-features, x, legacy=True))

    def test_stitched_contrast_uses_distant_surround_and_preserves_odd_size(self):
        # Noncontiguous RGB and gain views as in a channel-last stitched frame.
        frame = torch.zeros(4, 109, 173, 9)
        frame[..., :3] = 0.25
        frame[:, :, 125:, :3] += 0.4
        frame[..., 4:8] = torch.eye(4)[:, None, None, :]
        x = frame.permute(0, 3, 1, 2)
        change = contrast_delta(x[:, :3], x[:, 4:8])
        self.assertEqual(change.shape, (4, 1, 109, 173))
        self.assertTrue((change[:, 0, 54, 120] < 0).all())
        self.assertTrue((change[:, 0, 54, 130] > 0).all())
        self.assertEqual(change[0, 0, 54, 80], 0)
        self.assertLess(change[3, 0, 54, 80], 0)
        torch.testing.assert_close(contrast_delta(x[:, :3], -x[:, 4:8]), -change)

    def test_star_profile_flux_halo_and_color_are_independent(self):
        x = _star().expand(4, -1, -1, -1)
        gains = torch.eye(4)[:, :, None, None].expand(-1, -1, *x.shape[-2:])
        shape = star_delta(x, gains, star_color=0)
        color = star_delta(x, gains, shrink=0)
        self.assertTrue((shape[3] == 0).all())
        self.assertTrue((color[:3] == 0).all())
        self.assertGreater(shape[0, 0, 24, 26], 0)
        self.assertLess(shape[0, 0, 24, 28], 0)
        self.assertGreater(shape[1, 0, 24, 26], 0)
        self.assertEqual(shape[2, 0, 24, 26], 0)
        self.assertLess(shape[2, 0, 24, 29], 0)
        self.assertGreater(color[3, 0, 24, 26], 0)
        self.assertLess(color[3, 2, 24, 26], 0)

    def test_protection_distinguishes_faint_flux_and_bright_cores_without_recoloring(self):
        x = _star().repeat(2, 1, 1, 1)
        x[0, :3] = 0.125 + 0.1 * (x[0, :3] - 0.125)
        gains = torch.zeros_like(x[:, :4])
        gains[:, 1] = -10
        unguarded = star_delta(x, gains, protect=0)
        guarded = star_delta(x, gains)
        self.assertLess(unguarded[0, 0, 24, 26], guarded[0, 0, 24, 26])
        self.assertLess(guarded[0, 0, 24, 26], 0)
        torch.testing.assert_close(guarded[1], unguarded[1])
        self.assertLess(star_delta(x, -gains)[1, 0, 24, 26],
                        star_delta(x, -gains, protect=0)[1, 0, 24, 26])
        gains[:, 3] = 1
        torch.testing.assert_close(star_delta(x, gains, shrink=0), star_delta(x, gains, shrink=0, protect=0))

    def test_protection_blocks_low_snr_narrowing_not_broadening(self):
        x = _star()
        x[:, 15] = 0
        gains = torch.zeros_like(x[:, :4])
        gains[:, 0] = 1
        self.assertEqual(star_delta(x, gains).abs().max(), 0)
        self.assertGreater(star_delta(x, gains, protect=0)[0, 0, 24, 26], 0)
        self.assertLess(star_delta(x, -gains)[0, 0, 24, 26], 0)

    def test_legacy_strengths_keep_star_color_and_accept_independent_protect(self):
        legacy = (1.,) * 6 + (0.6, 0.2)
        self.assertEqual(strengths(legacy).star_color, 0.2)
        self.assertEqual(strengths((*legacy, 0.)), strengths(legacy)._replace(protect=0.))
        for invalid in (-0.1, float('nan'), 1.1):
            with self.assertRaises(ValueError):
                strengths((*legacy, invalid))

    def test_extreme_stellar_gains_cannot_dig_a_ring_or_act_without_prior(self):
        x = _star()
        gains = torch.tensor([20., -20., 20., 20.])[None, :, None, None].expand_as(x[:, :4])
        for signed in (gains, -gains):
            result = x[:, :3] + star_delta(x, signed)
            self.assertGreaterEqual(result.min(), 0.125)
            self.assertLessEqual(result.max(), 1)
        x[:, 5] = 0
        self.assertTrue((star_delta(x, gains) == 0).all())
