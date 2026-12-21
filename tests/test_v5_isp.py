import unittest

import torch

from astrophotonet.tone import apply_tone
from astrophotonet.v5.isp import WaveletGains, global_tone, render
from astrophotonet.wavelet import decompose


def _scene(base):
    b, _, h, w = base.shape
    x = torch.zeros(b, 24, h, w)
    x[:, :3] = x[:, 15:18] = base
    x[:, 19:21] = 1
    x[:, 22] = 1 - base.amax(dim=1)
    x[:, 23] = 0.8
    return (x, torch.zeros(b, 4, h, w), torch.zeros(b, 12, 1, 1),
            torch.zeros(b, 4, h, w), torch.ones(b, 6, 1, 1))


class IspTests(unittest.TestCase):
    def test_zero_controls_exact_identity_and_all_controls_trainable(self):
        rng = torch.Generator().manual_seed(76)
        rgb = 0.1 + 0.6 * torch.rand(1, 3, 13, 17, generator=rng)
        x, delta, controls, field, strengths = _scene(rgb)
        for t in (controls, field, delta):
            t.requires_grad_()
        output, proposal = render(x, delta, controls, field, strengths)
        for t in (output, proposal, global_tone(rgb, controls, strengths)):
            self.assertTrue(torch.equal(t, rgb))
        (output * torch.rand(output.shape, generator=rng)).sum().backward()
        for t in (controls, field, delta):
            self.assertTrue(torch.isfinite(t.grad).all())
            self.assertTrue((t.grad.abs().sum((0, 2, 3)) > 0).all())

    def test_denoise_only_keeps_rgb_noise_residual_and_disables_style(self):
        base = torch.full((2, 3, 11, 11), 0.3)
        base[:, 0, 5, 5] = 0.6
        x, delta, controls, field, strengths = _scene(base)
        strengths[:, 2:] = 0
        controls[0] = field[0] = 1
        controls[1, 11] = field[1, 3] = 1
        delta[:, 1] = 0.02
        delta[0, 3] = 0.4
        out, _ = render(x, delta, controls, field, strengths)
        torch.testing.assert_close(out[0], out[1])
        self.assertLess(out[0, 0, 5, 5], 0.6)
        self.assertAlmostEqual(out[0, 1, 0, 0].item(), 0.32, places=6)
        thumb = global_tone(base, controls, strengths)
        torch.testing.assert_close(thumb[0], thumb[1])

    def test_star_recomposition_and_uncertain_halo(self):
        base = torch.full((2, 3, 21, 21), 0.125)
        x, delta, controls, field, strengths = _scene(base)
        star = torch.tensor([0.55, 0.4, 0.3])
        x[:, :3, 10, 10] += star
        x[:, 5, 10, 10] = x[:, 18, 10, 10] = 1
        x[:, 22] = 1 - x[:, :3].amax(dim=1)
        x[1, 19, 10, 10] = 0
        controls[:, 1] = 0.6
        out, _ = render(x, delta, controls, field, strengths)
        plate = apply_tone(base, controls[:, :6])
        torch.testing.assert_close(out[0, :, 10, 10] - plate[0, :, 10, 10], star)
        self.assertTrue(torch.equal(out[1, :, 10, 10], x[1, :3, 10, 10]))
        self.assertLess(out[1, 0, 10, 12], out[0, 0, 10, 12])
        torch.testing.assert_close(out[1, :, 0, 0], plate[1, :, 0, 0])
        strengths[:, 0] = 0
        for t in render(x, delta + 0.1, controls, field + 1, strengths):
            self.assertTrue(torch.equal(t, x[:, :3]))
        self.assertTrue(torch.equal(global_tone(base, controls, strengths), base))

    def test_brilliant_red_core_limits_all_channels_and_preserves_stellar_floor(self):
        x, delta, controls, field, strengths = _scene(torch.full((2, 3, 1, 1), 0.1))
        x[:, :3, 0, 0] = torch.tensor([0.999, 0.65, 0.35])
        x[:, 5] = 1
        x[:, 22] = 0.001
        delta[0, :3] = 0.8
        delta[1, :3] = -0.8
        out, proposal = render(x, delta, controls, field, strengths)
        self.assertGreater(proposal.max(), 1)
        self.assertLess(proposal.min(), 0)
        self.assertTrue((out[0] < 1).all())
        self.assertLess((out[0] - x[0, :3]).max(), 0.001)
        self.assertTrue((out[1] >= x[1, :3] - x[1, 15:18]).all())

    def test_star_neighborhood_limits_field_gradient_not_star_gradient(self):
        x, delta, controls, field, strengths = _scene(torch.full((2, 3, 21, 21), 0.25))
        x[0, 5, 10, 10] = x[0, 18, 10, 10] = 1
        field[:, 0, :, :10], field[:, 0, :, 10:] = -1, 1
        out, _ = render(x, delta, controls, field, strengths)
        step = out[:, 0, 10, 10] - out[:, 0, 10, 9]
        self.assertGreater(step[1], 0.05)
        self.assertLess(step[0], 0.4 * step[1])

    def test_no_fine_checkerboard_on_featureless_plate(self):
        base = torch.full((1, 3, 25, 25), 0.25)
        x, delta, controls, field, strengths = _scene(base)
        y, z = torch.meshgrid(torch.arange(25), torch.arange(25), indexing='ij')
        delta[:, :3] = (y + z) % 2 - 0.5
        out, _ = render(x, delta, controls, field, strengths)
        self.assertLess((out - base).abs()[..., 5:-5, 5:-5].max(), 0.001)

    def test_stitched_render_needs_no_frame_statistics_or_long_halo(self):
        rng = torch.Generator().manual_seed(92)
        x, delta, controls, field, strengths = _scene(torch.rand(1, 3, 55, 37, generator=rng))
        x[:, 5, 19, 7] = 1
        x[:, 19, 19, 7] = 0
        controls.uniform_(-1, 1, generator=rng)
        field.uniform_(-1, 1, generator=rng)
        delta.uniform_(-0.1, 0.1, generator=rng)
        full = render(x, delta, controls, field, strengths)
        stripe = render(x[:, :, 6:47], delta[:, :, 6:47], controls, field[:, :, 6:47], strengths)
        for a, b in zip(full, stripe):
            torch.testing.assert_close(a[:, :, 18:35], b[:, :, 12:-12])


class WaveletGainTests(unittest.TestCase):
    def test_each_band_limited_by_snr_in_both_directions(self):
        base = torch.zeros(4, 3, 17, 17)
        base[:, :, 8, 8] = 1
        x, *_ = _scene(base)
        x[2:, 20] = 0
        features = torch.ones_like(base[:, :1])
        features[1::2] = -1
        head = WaveletGains(1)
        limits = ((0.4, 1.05), (0.55, 1.15), (0.75, 1.35), (0.85, 1.45), (0.9, 1.35))
        with torch.no_grad():
            for i, ((lower, upper), band) in enumerate(zip(limits, decompose(base[:, :1]))):
                head.weight.zero_()
                head.weight[i, 0] = 20
                detail = head(features, x)
                expected = torch.tensor([upper - 1, 0, 0, lower - 1])[:, None, None, None] * band
                torch.testing.assert_close(detail, expected, atol=1e-7, rtol=1e-5)

    def test_zero_gain_can_learn_on_both_noise_and_signal(self):
        base = torch.zeros(1, 3, 17, 17)
        base[:, :, 8, 8] = 1
        x, *_ = _scene(base)
        features = torch.ones_like(base[:, :1])
        for snr in (0, 1):
            head = WaveletGains(1)
            x[:, 20] = snr
            detail = head(features, x)
            self.assertTrue((detail == 0).all())
            detail[0, 0, 8, 8].backward()
            self.assertTrue((head.bias.grad > 0).all())

    def test_raw_star_never_supplies_wavelet_detail(self):
        x, *_ = _scene(torch.full((1, 3, 17, 17), 0.125))
        x[:, :3, 8, 8] = 1
        head = WaveletGains(1)
        with torch.no_grad():
            head.bias.fill_(1)
            detail = head(torch.ones_like(x[:, :1]), x)
            self.assertLess(detail.abs().max(), 1e-7)
