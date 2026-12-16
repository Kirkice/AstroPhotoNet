import argparse
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from sirlimax.evaluation import _score, evaluate
from sirlimax.images import write_finished
from sirlimax.model import DENOISER, PNG_PREPROCESSING, ResidualUNet


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.pair = root / 'M20' / 'RGB'
        self.args = argparse.Namespace(pairs=[self.pair], checkpoint=root / 'model.pt', task='full',
                                       device='cpu', tile=32, halo=8, output=root / 'results' / 'score.json')
        model = ResidualUNet(2, DENOISER)
        with torch.no_grad():
            model.output.bias.fill_(16384 / 65535)
        torch.save(dict(architecture=DENOISER, width=2, preprocessing=PNG_PREPROCESSING,
                        weights=model.state_dict(), settings=dict(train=[r'C:\data\M16\SHO'], val=['/data/M78'])),
                   self.args.checkpoint)

    def test_full_frame_includes_last_pixel_and_reports_prediction_separately(self):
        light = np.zeros((17, 33, 3), dtype=np.float32)
        truth = np.full_like(light, 16384 / 65535)
        truth[-1, -1] = 1
        write_finished(self.pair / 'light.png', light)
        write_finished(self.pair / 'truth.png', truth)
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            evaluate(self.args)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report, json.loads(self.args.output.read_text(encoding='utf-8')))
        field, = report['fields']
        self.assertEqual(field['field'], 'm20')
        baseline, predicted = field['baseline'], field['predicted']
        self.assertEqual(baseline['false_clip_fraction'], 1)
        self.assertEqual(predicted['false_clip_fraction'], 0)
        error = 1 - 16384 / 65535
        self.assertAlmostEqual(predicted['mae'], error / (17 * 33))
        self.assertAlmostEqual(predicted['psnr_db'], 10 * math.log10(17 * 33 / error**2), places=5)
        self.assertLess(predicted['mae'], baseline['mae'])

    def test_rejects_test_field_used_in_either_split_before_reading_images(self):
        for split, name in [('train', 'm16/RGB'), ('val', 'M78/L')]:
            with self.subTest(split=split):
                self.args.pairs = [self.pair.parent / name]
                with self.assertRaisesRegex(ValueError, f'sky-field leakage.*{split}'):
                    evaluate(self.args)
        self.assertFalse(self.args.output.exists())

    def test_reference_star_across_strip_boundary_and_color_gradient(self):
        truth = np.zeros((273, 32, 3), dtype=np.uint8)
        truth[256, 15] = 255
        moved = _score(np.roll(truth, -1, axis=0), truth)
        self.assertEqual(moved['star_peak_pixels'], 1)
        self.assertAlmostEqual(moved['star_contrast_mae'], 1, places=6)
        truth.fill(128)
        changed = truth.copy()
        changed[:, 16:, 0] += 51
        scores = _score(changed, truth)
        self.assertAlmostEqual(scores['low_frequency_rgb_mae'], 0.1 / 3, places=6)
        self.assertGreater(scores['rgb_gradient_mae'], 0)
        self.assertIsNone(scores['star_contrast_mae'])
        perfect = _score(truth, truth)
        self.assertEqual(perfect['rgb_gradient_mae'], 0)
        self.assertIsNone(perfect['psnr_db'])
        json.dumps(perfect, allow_nan=False)

    def test_invalid_predictions_are_not_clamped_or_broadcast(self):
        truth = np.zeros((16, 16, 3), dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, 'shape'):
            _score(truth[:1], truth)
        for value in (np.nan, -0.1, 1.1):
            with self.assertRaisesRegex(ValueError, 'finite prediction'):
                _score(np.full(truth.shape, value, dtype=np.float32), truth)
