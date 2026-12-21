import argparse
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from astrophotonet.cli import main
from astrophotonet.comparison import compare
from astrophotonet.evaluation import _score, evaluate
from astrophotonet.images import read_cv, write_cv, write_finished
from astrophotonet.joint import JOINT, JointRestorer
from astrophotonet.masks import MASK_VERSION
from astrophotonet.model import DENOISER, PNG_PREPROCESSING, ResidualUNet
from astrophotonet.quality import Diagnostics
from astrophotonet.star_metrics import StarReference
from astrophotonet.v6.migration import migrate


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


def _priors(shape):
    sky = np.full(shape, 65535, np.uint16)
    return sky, np.zeros_like(sky), np.zeros_like(sky)


class DiagnosticTests(unittest.TestCase):
    def test_faint_star_shift_loss_color_and_new_rings(self):
        y, x = np.indices((67, 71), np.float32)
        r = np.hypot(y - 31, x - 27)
        profile = np.exp(-r*r / 2)
        light = np.rint(65535 * (.14 + .06 * profile[..., None] * np.ones(3))).astype(np.uint16)
        stars = StarReference(light, _priors(r.shape))
        moved = stars.measure(np.roll(light, 1, axis=1))
        self.assertEqual(moved['faint_count'], 1)
        self.assertEqual(moved['faint_retention'], 1)
        self.assertAlmostEqual(moved['centroid_offset_px'], 1, places=4)
        self.assertAlmostEqual(moved['fwhm_px'], 2.35, delta=.35)
        self.assertAlmostEqual(moved['color_fraction_mae'], 0, places=6)
        changed = light.copy()
        changed[..., 0] += np.rint(2000 * profile).astype(np.uint16)
        self.assertGreater(stars.measure(changed)['color_fraction_mae'], .01)
        changed[np.rint(r) == 5] += 1600
        changed[np.rint(r) == 7] -= 1600
        stats = stars.measure(changed)
        self.assertEqual((stats['halo_count'], stats['dark_ring_count']), (1, 1))
        blank = np.full_like(light, 9175)
        erased = stars.measure(blank)
        self.assertEqual((erased['retention'], erased['faint_retention']), (0, 0))
        self.assertIsNone(erased['centroid_offset_px'])
        missing = StarReference(blank, _priors(r.shape)).measure(light)
        self.assertIsNone(missing['faint_retention'])
        self.assertIsNone(missing['fwhm_px'])
        self.assertEqual(missing['detected_count'], 1)
        json.dumps(missing, allow_nan=False)

    def test_jump_and_repeated_staircase_across_strip_boundary(self):
        y = np.arange(305, dtype=np.float32)[:, None, None]
        truth = np.broadcast_to(.1 + y * .001, (305, 59, 3)).copy()
        priors = _priors(truth.shape[:2])

        def score(image, reference=truth):
            return _score(image, reference, Diagnostics(priors))

        jump = truth.copy()
        jump[256:] += .07
        scores = score(jump)
        # A single row of edge pixels, excluding endpoints with too little support.
        self.assertGreater(scores['hard_jump_edges'], 50)
        self.assertLessEqual(scores['hard_jump_edges'], truth.shape[1])
        self.assertTrue(scores['hard_jump_detected'])
        self.assertFalse(scores['banding_detected'])
        self.assertLess(scores['ms_ssim'], 1)
        self.assertFalse(score(jump, jump)['hard_jump_detected'])
        steps = score(np.round(truth, 2))
        self.assertTrue(steps['banding_detected'])
        self.assertFalse(steps['hard_jump_detected'])
        smooth = score(truth * 1.4)
        self.assertFalse(smooth['hard_jump_detected'] or smooth['banding_detected'])
        self.assertAlmostEqual(score(truth)['ms_ssim'], 1, places=6)

    def test_faint_nebula_sky_noise_neutrality_and_rgb_channel_clipping(self):
        y, x = np.indices((73, 91), np.float32)
        truth = np.repeat((.15 + .02 * np.sin(x * .34))[..., None], 3, axis=2)
        sky, cloud, stars = _priors(y.shape)
        sky[:, 44:] = 0
        cloud[:, 44:] = 65535
        priors = sky, cloud, stars
        exact = _score(truth, truth, Diagnostics(priors))
        self.assertAlmostEqual(exact['faint_nebula_structure'], 1, places=6)
        self.assertAlmostEqual(exact['background_noise_rms'], 0, places=6)
        changed = np.full_like(truth, .15)
        changed[:, :30, 0] += .04
        changed[::2, :30:2] += .01
        changed[-1, -1] = (0, 1, .5)
        scores = _score(changed, truth, Diagnostics(priors))
        self.assertLess(scores['faint_nebula_structure'], .1)
        self.assertGreater(scores['background_noise_rms'], .001)
        self.assertGreater(scores['background_rgb_spread'], .01)
        self.assertEqual(scores['highlight_clip_fraction'], 1 / truth.size)
        self.assertEqual(scores['shadow_clip_fraction'], 1 / truth.size)
        self.assertEqual(scores['false_clip_fraction'], 2 / truth.size)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.v4, self.v6, self.ema = root / 'v4.pt', root / 'best.pt', root / 'best_ema.pt'
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            model = JointRestorer(4)
            torch.save(dict(task='joint', architecture=JOINT, width=4, preprocessing=PNG_PREPROCESSING,
                            mask_version=MASK_VERSION, weights=model.state_dict(),
                            settings=dict(train=['M16'], val=['M78'], band_mode='RGB')), self.v4)
            migrate(self.v4, self.v6)
        self.state = torch.load(self.v6, map_location='cpu', weights_only=True)
        for i in range(3):
            self.state['weights'][f'experts.{i}.2.bias'].fill_(.04)
        torch.save(self.state, self.ema)
        self.pair = root / 'M20' / 'RGB'
        self.output = root / 'report'
        self.args = argparse.Namespace(pairs=[self.pair], output=self.output, tile=64, halo=8, device='cpu',
                                       model=[('V4', self.v4), ('V6', self.v6), ('EMA', self.ema)])

    def test_rejects_inherited_leakage_and_unsafe_labels_before_opening_frames(self):
        self.state['settings']['ancestor_val'] = [r'C:\data\M20\SHO']
        torch.save(self.state, self.ema)
        with self.assertRaisesRegex(ValueError, 'sky-field leakage.*ancestor_val'):
            compare(self.args)
        self.state['settings']['ancestor_val'] = 'M20'
        torch.save(self.state, self.ema)
        with self.assertRaisesRegex(ValueError, 'invalid checkpoint settings.ancestor_val'):
            compare(self.args)
        for label in ('v4', 'Light', '../result'):
            self.args.model[-1] = label, self.ema
            with self.assertRaisesRegex(ValueError, 'model label'):
                compare(self.args)
        self.assertFalse(self.output.exists())

    def test_cli_mixed_models_and_aligned_zoom_pngs(self):
        self.pair.mkdir(parents=True)
        light = np.full((37, 45, 3), (44, 55, 77), np.uint8)
        for name in ('truth.png', 'light.png'):
            write_cv(self.pair / name, light)
        cmd = ['astrophotonet', 'compare-png', '--pairs', str(self.pair), '--output', str(self.output),
               '--device', 'cpu', '--tile', '64', '--halo', '8']
        for label, path in self.args.model:
            cmd.extend(['--model', label, str(path)])
        with patch.object(sys, 'argv', cmd), redirect_stdout(io.StringIO()):
            main()
        report = json.loads((self.output / 'report.json').read_text(encoding='utf-8'))
        markdown = (self.output / 'report.md').read_text(encoding='utf-8')
        field, = report['fields']
        rows = field['results']
        self.assertEqual(list(rows), ['light', 'V4', 'V6', 'EMA'])
        self.assertEqual(rows['light']['metrics']['mae'], 0)
        self.assertIsNone(rows['light']['stars_vs_light']['retention'])
        self.assertEqual(rows['V4']['metrics'], rows['V6']['metrics'])
        self.assertGreater(rows['EMA']['metrics']['mae'], .01)
        zoom, = field['zooms']
        panel = read_cv(self.output / zoom['png'])
        self.assertIn(zoom['png'], markdown)
        self.assertEqual(panel.shape[0] - 26, 2 * len(light))
        part = panel.shape[1] // 5  # truth, light, then each model in CLI order
        for i, (label, row) in enumerate(rows.items(), 1):
            self.assertIn(row['png'], markdown)
            result = read_cv(self.output / row['png'])
            self.assertEqual(result.shape, light.shape)
            self.assertEqual(result.dtype, np.uint16)
            x = i * part + part // 2 - light.shape[1]
            np.testing.assert_array_equal(panel[26::2, x:x + 2 * light.shape[1]:2], result)
            if label != 'light':
                self.assertIsNone(row['runtime']['gpu_peak_bytes'])
                self.assertGreaterEqual(row['runtime']['rss_peak_bytes'], row['runtime']['rss_start_bytes'])
                self.assertGreater(row['runtime']['seconds'], 0)
        with self.assertRaises(FileExistsError):
            compare(self.args)

    def test_v6_cli_protect_is_independent_and_range_checked(self):
        self.pair.mkdir(parents=True)
        source, dest = self.pair / 'light.png', self.pair / 'result.png'
        image = np.full((21, 33, 3), 16661, np.uint16)
        write_cv(source, image)
        cmd = ['astrophotonet', 'denoise', '--source', str(source), '--output', str(dest), '--task', 'v6',
               '--device', 'cpu', '--checkpoint', str(self.ema), '--overall', '0', '--protect']
        with patch.object(sys, 'argv', cmd + ['.7']), redirect_stderr(io.StringIO()):
            main()
        np.testing.assert_array_equal(read_cv(dest), image)
        with patch.object(sys, 'argv', cmd + ['1.1']), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main()
