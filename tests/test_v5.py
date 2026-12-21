import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from astrophotonet.denoise import _initialize_v5, load_denoiser, predict_png, train_png
from astrophotonet.evaluation import evaluate
from astrophotonet.images import write_finished
from astrophotonet.joint import JointRestorer, JOINT
from astrophotonet.masks import MASK_VERSION, read_rgb
from astrophotonet.model import PNG_PREPROCESSING
from astrophotonet.train_config import resolve_training_args
from astrophotonet.v5 import PRESETS
from astrophotonet.v5.metrics import star_metrics
from astrophotonet.v5.model import AstroFusion


class AstroFusionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        y, x = np.mgrid[:49, :67]
        self.rgb = np.repeat((0.1 + 0.55 * np.exp(-((x-32)**2 + (y-24)**2)/2))[..., None], 3, 2).astype('f')

    def pair(self, name):
        path = self.root / name
        write_finished(path / 'light.png', self.rgb)
        write_finished(path / 'truth.png', self.rgb * 0.75)
        return path

    def test_shifted_missing_and_blank_stars(self):
        path = self.pair('test') / 'light.png'
        light = read_rgb(path)
        shifted = star_metrics(path, light, np.roll(self.rgb, 1, axis=1))
        self.assertEqual(shifted['matched'], 1)
        self.assertAlmostEqual(shifted['centroid_shift_p95_px'], 1., places=4)
        self.assertAlmostEqual(shifted['moment_fwhm_relative_change_p95'], 0., places=4)
        erased = star_metrics(path, light, np.zeros_like(self.rgb))
        self.assertEqual(erased['match_fraction'], 0.)
        self.assertIsNone(erased['centroid_shift_p95_px'])
        blank = star_metrics(path, np.zeros_like(light), self.rgb)
        self.assertIsNone(blank['match_fraction'])
        self.assertEqual(blank['unmatched_prediction'], 1)

    def test_migration_rejects_leak_and_keeps_only_compatible_layers(self):
        path = self.root / 'v4.pt'
        original = JointRestorer(4)
        torch.save(dict(architecture=JOINT, width=4, weights=original.state_dict(),
                        preprocessing=PNG_PREPROCESSING, mask_version=MASK_VERSION,
                        settings=dict(band_mode='RGB', train=['M45 昴星团 IMG_8555'], val=['M78'])), path)
        model = AstroFusion(4)
        with self.assertRaisesRegex(ValueError, 'validation'):
            _initialize_v5(model, path, 4, ['m45'])
        _initialize_v5(model, path, 4, ['m78'])
        torch.testing.assert_close(model.stem[0].weight, original.stem[0].weight)
        self.assertEqual(model.experts.sky[-1].weight.count_nonzero().item(), 0)

    def test_train_resume_stage_transfer_and_held_out_odd_frame(self):
        a, b, c, d, e = map(self.pair, 'ABCDE')
        def fit(stage, train, val, **kwargs):
            args = resolve_training_args(argparse.Namespace(
                png=True, task='v5', stage=stage, train=train, val=val, run=self.root / stage,
                patch=32, width=4, batch=1, accumulate=2, steps=3, epochs=1, val_patches=1,
                device='cpu', **kwargs))
            with redirect_stdout(io.StringIO()):
                train_png(args)
            return args.run / 'last.pt'
        first = fit('restore', [a], [b])
        resumed = fit('restore', [a], [b], resume=first)
        state = torch.load(resumed, weights_only=True)
        self.assertEqual(state['epoch'], 2)
        self.assertEqual(max(v['step'].item() for v in state['optimizer']['state'].values()), 4)
        with self.assertRaisesRegex(ValueError, 'validation'):
            fit('style', [c], [a], init_from=resumed)
        style = fit('style', [c], [d], init_from=resumed)
        styled = torch.load(style, weights_only=True)
        self.assertEqual(styled['metrics']['val_wavelet'], 0.)
        self.assertEqual(styled['epoch'], 1)
        torch.testing.assert_close(styled['weights']['stem.0.weight'], state['weights']['stem.0.weight'])
        final = fit('joint', [a, c], [b, d], init_from=style, style_pairs=[c, d])
        cpu = torch.device('cpu')
        model = load_denoiser(final, cpu, 'v5')
        source = e / 'light.png'
        original = read_rgb(source).astype('f') / 65535
        pred = predict_png(model, source, cpu, 96, 16)
        self.assertEqual(pred.shape, original.shape)
        self.assertTrue(np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1)
        self.assertGreater(abs(pred - original).mean(), 1e-5)
        zero = predict_png(model, source, cpu, 96, 16, strengths=(0, 1, 1, 1, 1, 1))
        np.testing.assert_array_equal(zero, original)
        for preset in PRESETS.values():
            actual = predict_png(model, source, cpu, 160, 64, strengths=preset)
            whole = predict_png(model, source, cpu, 160, 16, strengths=preset)
            np.testing.assert_allclose(actual, whole, atol=3e-6)
        with self.assertRaises(ValueError):
            predict_png(model, source, cpu, 96, 16, strengths=(1, 1, 1, 1, -1, 1))
        args = argparse.Namespace(task='v5', pairs=[e], checkpoint=final, device='cpu', tile=96, halo=16,
                                  output=self.root / 'eval.json')
        with redirect_stdout(io.StringIO()):
            evaluate(args)
        report = json.loads(args.output.read_text())
        self.assertEqual(report['fields'][0]['stars_vs_light']['matched'], 1)
        args.checkpoint, args.pairs = style, [a]
        with self.assertRaisesRegex(ValueError, 'leakage'):
            evaluate(args)
