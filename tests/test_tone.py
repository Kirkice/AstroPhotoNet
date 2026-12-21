import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from astrophotonet.denoise import predict_png
from astrophotonet.images import write_finished
from astrophotonet.joint import JointRestorer
from astrophotonet.png_data import PngPair
from astrophotonet.tone import FrameTone, apply_tone


class ToneTests(unittest.TestCase):
    def test_extreme_curves_keep_black_white_and_distinct_shadow_steps(self):
        settings = torch.tensor(list(itertools.product((-1., 1.), repeat=3)))
        knobs = torch.cat((settings, torch.zeros_like(settings)), 1)[:, :, None, None]
        ramp = torch.linspace(0, 1, 4097).expand(8, 3, 1, -1)
        out = apply_tone(ramp, knobs)
        self.assertTrue((out.diff(dim=-1) > 0).all())
        torch.testing.assert_close(out[..., (0, -1)], ramp[..., (0, -1)])
        self.assertTrue(torch.equal(out[:, 0], out[:, 2]))

    def test_asinh_preserves_rgb_ratios_and_saturation_stays_in_gamut(self):
        rgb = torch.tensor([0.8, 0.4, 0.1]).view(1, 3, 1, 1)
        controls = torch.zeros(1, 6, 1, 1)
        controls[:, 2] = 1
        adjusted = apply_tone(rgb, controls)
        self.assertGreater(adjusted[0, 0].item(), 0.8)
        torch.testing.assert_close(adjusted / rgb, (adjusted / rgb)[:, :1].expand_as(rgb))
        controls[:, 3] = 1
        vivid = apply_tone(rgb, controls)
        self.assertLess(vivid[0, 2], adjusted[0, 2])
        self.assertEqual(vivid[0, 0], adjusted[0, 0])
        palette = torch.tensor(list(itertools.product((0., 0.001, 0.3, 0.99, 1.), repeat=3))).T[None, :, None]
        extremes = torch.tensor(list(itertools.product((-1., 1.), repeat=6)))[:, :, None, None]
        out = apply_tone(palette, extremes)
        self.assertTrue((out >= 0).all() and (out <= 1 + 2e-7).all())

    def test_identity_has_finite_learning_signal_in_all_six_controls(self):
        rgb = torch.linspace(0., 1., 768).reshape(1, 3, 16, 16)
        head = FrameTone()
        y = apply_tone(rgb, head(rgb))
        torch.testing.assert_close(y, rgb, atol=0, rtol=0)
        y.mean().backward()
        grad = head.head.bias.grad
        self.assertTrue(torch.isfinite(grad).all() and (grad.abs() > 1e-6).all())

    def test_nonzero_frame_controls_shared_between_crops_and_inference_tiles(self):
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            root = Path(tmp)
            image = np.broadcast_to(np.linspace(0.02, 0.6, 139, dtype=np.float32)[None, :, None], (81, 139, 3))
            write_finished(root / 'light.png', image)
            write_finished(root / 'truth.png', image * 0.7)
            pair = PngPair(root, 32, True, 'joint')
            source, _, (thumb, _) = pair.crop(0, 32, None)
            torch.testing.assert_close(thumb, pair.crop(-1, 32, np.random.default_rng(8))[2][0])
            model = JointRestorer(2).eval()
            model.band_mode = 'RGB'
            model.tone.head.bias[2] = 0.6
            model.tone.head.weight[1].fill_(0.05)
            controls = model.tone(thumb[None])
            prediction = model(source[None], controls=controls)[0].permute(1, 2, 0).numpy()
            y, x = pair.coords[0]
            for tile in (64, 96):
                result = predict_png(model, root / 'light.png', torch.device('cpu'), tile, 16)
                np.testing.assert_allclose(result[y:y+32, x:x+32], prediction, atol=1e-6)
                self.assertTrue((np.diff(result, axis=1) > 0).all())
                self.assertGreater(np.abs(result - image).max(), 0.02)
