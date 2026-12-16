import argparse
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sirlimax.denoise import _joint_stars, _joint_terms, _low_frequency, load_denoiser, predict_png, train_png
from sirlimax.images import write_finished
from sirlimax.joint import JointRestorer
from sirlimax.png_data import PngPair
from sirlimax.train_config import resolve_training_args


class JointTests(unittest.TestCase):
    def test_faint_star_survives_noise_rejection_and_has_a_recovery_gradient(self):
        axis = torch.arange(-12, 13, dtype=torch.float32)
        profile = torch.exp(-(axis[:, None].square() + axis.square()) / 2)[None, None]
        target = (0.1 + 0.025 * profile).expand(-1, 3, -1, -1)
        erased = (-0.025 * profile).requires_grad_()
        shape, dim = _joint_stars(erased, target, profile)
        _, bright = _joint_stars(-erased, target, profile)
        self.assertGreater(dim.item(), bright.item())
        (shape + dim).sum().backward()
        self.assertLess(erased.grad[0, 0, 12, 12].item(), 0)
        shifted = 0.025 * (profile.roll(1, dims=3) - profile)
        self.assertGreater(_joint_stars(shifted, target, profile)[0].item(), 0)
        for term in _joint_stars(torch.full_like(profile, 0.05), target, profile):
            self.assertAlmostEqual(term.item(), 0, places=6)

    def test_hot_pixel_and_blank_crop_do_not_dilute_bright_star_protection(self):
        signal = torch.zeros(3, 1, 24, 24)
        signal[1, :, 12, 12] = 1
        signal[2, :, 11:14, 11:14] = 0.9
        ref = signal.expand(-1, 3, -1, -1)
        for term in _joint_stars(-signal, ref, torch.zeros_like(signal)):
            self.assertEqual(term[:2].tolist(), [0, 0])
            self.assertGreater(term[2].item(), 0)

    def test_gradient_loss_penalizes_flattened_ramp_more_than_equal_mae_bias(self):
        ramp = torch.linspace(-0.08, 0.08, 128).expand(1, 3, 128, 128)
        self.assertGreater(_low_frequency(ramp).item(), _low_frequency(ramp.abs().mean().expand_as(ramp)).item())
        self.assertEqual(_low_frequency(torch.zeros_like(ramp)).item(), 0)

    def test_clipping_loss_reaches_saturated_proposals_but_respects_true_endpoints(self):
        target = torch.tensor([0.0, 0.1, 0.9, 1.0]).repeat(1, 3, 8, 2)
        proposal = torch.tensor([0.0, -0.5, 1.5, 1.0]).repeat(1, 3, 8, 2).requires_grad_()
        terms = {'loss': torch.zeros(1)}
        _joint_terms(proposal, target, proposal.clamp(0, 1) - target, argparse.Namespace(low_freq_weight=0.5), terms)
        terms['clipping'].sum().backward()
        self.assertEqual(proposal.grad[0, 0, 0, :4].sign().tolist(), [0, -1, 1, 0])

    def test_joint_split_rejects_hidden_narrowband_and_luminance(self):
        for name in ('ngc7000', 'M27/SHO', 'M20/L'):
            with self.assertRaisesRegex(ValueError, 'SHO'):
                resolve_training_args(argparse.Namespace(png=True, task='joint', train=[Path(name)],
                                                        val=[Path('M78')], run=Path('run')))

    def test_joint_resume_routing_and_odd_frame_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            y, x = np.mgrid[:41, :53]
            rgb = np.stack([x / 100, y / 100, (x + y) / 100], axis=-1).astype(np.float32)
            for field in ('A', 'B'):
                write_finished(root / field / 'light.png', rgb)
                write_finished(root / field / 'truth.png', rgb * 0.85)
            pair = PngPair(root / 'A', 16, True, 'joint')
            src, _, _ = pair.crop(0, 16, None)
            torch.testing.assert_close(src[3:6].sum(0), torch.ones(16, 16), atol=3 / 65535, rtol=0)
            frame = pair.scene.crop(pair.inputs, 0, 0)
            i, j = pair.coords[0]
            np.testing.assert_allclose(src.permute(1, 2, 0).numpy(), frame[i:i+16, j:j+16], atol=1e-6)
            with torch.no_grad():
                torch.testing.assert_close(JointRestorer(4)(src[None])[0], src[:3], atol=0, rtol=0)
            args = resolve_training_args(argparse.Namespace(
                png=True, task='joint', train=[root / 'A'], val=[root / 'B'], run=root / 'run',
                patch=16, width=4, batch=1, steps=1, epochs=1, val_patches=1, device='cpu'))
            train_png(args)
            args.resume = args.run / 'last.pt'
            train_png(args)
            device = torch.device('cpu')
            model = load_denoiser(args.resume, device, 'joint')
            self.assertGreater(model.gate.weight.abs().max().item(), 0)
            pred = predict_png(model, root / 'A/light.png', device, 32, 8)
            self.assertEqual(pred.shape, rgb.shape)
            self.assertTrue(np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1)
            self.assertGreater(np.max(np.abs(pred - rgb)), 1 / 65535)
            with self.assertRaisesRegex(ValueError, 'RGB'):
                predict_png(model, root / 'SHO/light.png', device, 32, 8)
            # A legacy best with a numerically smaller score cannot win under the new loss.
            old = torch.load(args.resume, weights_only=True)
            for row in old['history']:
                row.pop('val_star_aperture')
                row['val_loss'] = 0.0
            torch.save(old, args.resume)
            args.run = root / 'new-objective'
            train_png(args)
            self.assertEqual(torch.load(args.run / 'best.pt', weights_only=True)['epoch'], 3)
            args.resume = args.run / 'last.pt'
            train_png(args)
            self.assertGreaterEqual(torch.load(args.run / 'best.pt', weights_only=True)['epoch'], 3)
            args.low_freq_weight = 0.2
            with self.assertRaisesRegex(ValueError, 'low_freq_weight'):
                train_png(args)
