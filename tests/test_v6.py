import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from astrophotonet.denoise import load_denoiser, predict_png, train_png
from astrophotonet.images import read_cv, write_cv
from astrophotonet.joint import JOINT, WAVELET_JOINT, JointRestorer
from astrophotonet.masks import MASK_VERSION
from astrophotonet.model import PNG_PREPROCESSING
from astrophotonet.train_config import resolve_training_args
from astrophotonet.v6 import ARCHITECTURE, BASELINE, LEGACY
from astrophotonet.v6.controls import BRANCHES, PRESETS, Strengths
from astrophotonet.v6.migration import migrate
from astrophotonet.v6.diagnostics import _limits, _touching, diagnose


class AstroPhotoNetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'v4.pt'
        self.output = self.root / 'models' / 'v6.pt'
        self.cpu = torch.device('cpu')
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(16)
            original = JointRestorer(4)
            # A fresh V4 is an identity; exercise every normally zero-initialized head.
            for parameter in original.parameters():
                parameter.add_(0.02 * torch.randn_like(parameter))
        self.state = dict(task='joint', architecture=JOINT, width=4, weights=original.state_dict(),
                          preprocessing=PNG_PREPROCESSING, mask_version=MASK_VERSION,
                          settings=dict(band_mode='RGB', width=4, train=['M45'], val=['M78']),
                          optimizer={'state': {}}, history=[{'epoch': 191}])
        torch.save(self.state, self.source)

    def test_pre_rename_v65_predictions_match_native_checkpoint(self):
        migrate(self.source, self.output)
        state = torch.load(self.output, weights_only=True)
        legacy = self.root / 'prior.pt'
        rgb = torch.linspace(0., 1., 32).expand(1, 19, 32, 32)
        with torch.inference_mode():
            expected = load_denoiser(self.output, self.cpu, 'v6')(rgb)
            for tag in ('astrobeauty-naf-unet-v6.5', 'astroloom-naf-unet-v6.5'):
                with self.subTest(tag=tag):
                    torch.save(dict(state, architecture=tag), legacy)
                    actual = load_denoiser(legacy, self.cpu, 'v6')(rgb)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_diagnostic_limits_and_directional_edges(self):
        base = torch.tensor([.1, .9, .5, 0., 0.])
        knee, deep = _limits(base, torch.tensor([-.08, .08, -.1, 0., -.1]))
        self.assertEqual(knee.tolist(), [True, True, False, False, True])
        self.assertEqual(deep.tolist(), [False, False, False, False, True])
        edges = np.array([[3, 0], [2, 0]], np.uint8)
        mask = np.array([[False, False], [True, True]])
        self.assertEqual(_touching(edges, mask), 2)

    def test_diagnostic_preserves_native_output_and_signed_float_residual(self):
        migrate(self.source, self.output)
        pair = self.root / 'nebula'
        pair.mkdir()
        rgb = np.random.default_rng(17).integers(0, 65536, (39, 53, 3), dtype=np.uint16)
        for filename in ('light.png', 'truth.png'):
            write_cv(pair / filename, rgb)
        out = self.root / 'trace'
        args = argparse.Namespace(pairs=[pair], checkpoint=self.output, output=out, device='cpu', tile=224, halo=96)
        diagnose(args)
        model = load_denoiser(self.output, self.cpu, 'v6')
        expected = predict_png(model, pair / 'light.png', self.cpu, 224, 96)
        folder = out / 'field-001'
        np.testing.assert_array_equal(read_cv(folder / 'result.png'), np.rint(expected[..., ::-1]*65535))
        np.testing.assert_array_equal(read_cv(folder / 'light.png'), rgb)
        residual = np.load(folder / 'raw_rgb.npy')
        self.assertLess(residual.min(), 0)
        self.assertGreater(residual.max(), 0)
        report = json.loads((out / 'report.json').read_text(encoding='utf8'))['fields'][0]
        self.assertEqual(report['saturation']['all']['channels'], rgb.size)
        self.assertEqual(report['versus_light']['added'], report['stages']['result']['hard'])
        with self.assertRaisesRegex(ValueError, 'new output'):
            diagnose(args)

    @torch.inference_mode()
    def test_direct_and_migrated_inference_keep_all_v4_weights_and_settings(self):
        migrate(self.source, self.output)
        saved = torch.load(self.output, map_location='cpu', weights_only=True)
        self.assertEqual((saved['task'], saved['architecture']), ('v6', ARCHITECTURE))
        self.assertNotIn('optimizer', saved)
        self.assertNotIn('history', saved)
        v4 = load_denoiser(self.source, self.cpu, 'joint')
        x = torch.rand((1, 15, 24, 32), generator=torch.Generator().manual_seed(4))
        expected = v4(x)
        self.assertGreater((expected - x[:, :3]).abs().max().item(), 1e-3)
        legacy = self.root / 'v6-base.pt'
        torch.save({**self.state, 'task': 'v6', 'architecture': BASELINE}, legacy)
        expanded = torch.cat((x, torch.rand_like(x[:, :4])), 1)
        for path in (self.source, self.output, legacy):
            with self.subTest(path=path):
                model = load_denoiser(path, self.cpu, 'v6')
                self.assertEqual(model.architecture, ARCHITECTURE)
                self.assertEqual(model.png_settings, self.state['settings'])
                current = model.state_dict()
                for key, value in self.state['weights'].items():
                    torch.testing.assert_close(current[key], value, atol=0, rtol=0)
                torch.testing.assert_close(model(expanded), expected, atol=0, rtol=0)

    def test_odd_rgb_frames_match_v4_with_one_or_multiple_tiles(self):
        migrate(self.source, self.output)
        v4 = load_denoiser(self.source, self.cpu, 'joint')
        direct = load_denoiser(self.source, self.cpu, 'v6')
        native = load_denoiser(self.output, self.cpu, 'v6')
        rng = np.random.default_rng(6)
        for dtype in (np.uint8, np.uint16):
            with self.subTest(dtype=dtype):
                path = self.root / f'{dtype.__name__}.png'
                write_cv(path, rng.integers(0, np.iinfo(dtype).max + 1, (29, 43, 3), dtype=dtype))
                expected = predict_png(v4, path, self.cpu, 224, 96)
                actual = predict_png(direct, path, self.cpu, 224, 96)
                np.testing.assert_array_equal(actual, expected)
                whole = predict_png(native, path, self.cpu, 240, 96)
                np.testing.assert_allclose(whole, expected, atol=3e-6, rtol=0)

    @torch.no_grad()
    def test_spatial_film_on_padded_edge_tiles_matches_one_field(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(37)
            model = load_denoiser(self.source, self.cpu, 'v6')
            model.disabled = frozenset({'scene', 'grade'})
            model.spatial.quarter.weight.normal_(std=.5)
            model.spatial.eighth.weight.normal_(std=.5)
        path = self.root / 'gradient.png'
        y, x = np.mgrid[:29, :43]
        write_cv(path, np.stack((20 + 5*x, 50 + 4*y, 90 + x + y), -1).astype(np.uint8))
        whole = predict_png(model, path, self.cpu, 240, 96)
        calls = []
        with model.spatial.register_forward_hook(lambda *_: calls.append(1)):
            tiled = predict_png(model, path, self.cpu, 224, 96)
        self.assertEqual(len(calls), 1)
        np.testing.assert_allclose(tiled, whole, atol=3e-6, rtol=0)
        model.disabled |= {'spatial'}
        without = predict_png(model, path, self.cpu, 224, 96)
        self.assertGreater(np.max(np.abs(tiled - without)), 1e-5)

    @torch.no_grad()
    def test_v64_transfer_is_lossless_and_only_adds_spatial_weights(self):
        model = load_denoiser(self.source, self.cpu, 'v6')
        model.scene.film.bias.fill_(.15)
        model.scene.grade.bias[2] = .3
        model.details.bias.fill_(-.6)
        model.legacy_details = True
        model.disabled = frozenset({'spatial'})
        x = torch.rand((1, 19, 32, 48), generator=torch.Generator().manual_seed(32))
        expected = model(x, knobs=Strengths(protect=0.))
        weights = {k: v for k, v in model.state_dict().items() if not k.startswith('spatial.')}
        state = {**self.state, 'task': 'v6', 'architecture': LEGACY, 'weights': weights}
        torch.save(state, self.source)
        upgraded = load_denoiser(self.source, self.cpu, 'v6')
        torch.testing.assert_close(upgraded(x), expected, atol=0, rtol=0)
        torch.testing.assert_close(upgraded(x, knobs=(1.,) * 8), expected, atol=0, rtol=0)
        self.assertGreater((upgraded(x, knobs=Strengths()) - expected).abs().max().item(), 1e-6)
        for patch, error in [
            ({'architecture': ARCHITECTURE}, 'spatial.quarter.weight'),
            ({'weights': model.state_dict()}, 'unexpected'),
            ({'weights': {k: v for k, v in weights.items() if k != 'details.bias'}}, 'details.bias'),
        ]:
            with self.subTest(error=error):
                torch.save({**state, **patch}, self.source)
                with self.assertRaisesRegex(ValueError, error):
                    load_denoiser(self.source, self.cpu, 'v6')

    def test_rejects_incompatible_metadata_and_non_strict_weights_before_saving(self):
        weights = self.state['weights']
        missing = weights.copy()
        del missing['tone.head.weight']
        for patch, error in [
            ({'architecture': WAVELET_JOINT}, 'architecture'),
            ({'task': 'v6'}, 'task'),
            ({'architecture': ARCHITECTURE}, 'architecture'),
            ({'preprocessing': 'other'}, 'preprocessing'),
            ({'mask_version': 'other'}, 'mask version'),
            ({'settings': {'band_mode': 'SHO'}}, 'RGB'),
            ({'width': 8}, 'width'),
            ({'weights': missing}, 'tone.head.weight'),
            ({'weights': dict(weights, unexpected=torch.zeros(1))}, 'unexpected'),
            ({'weights': {**weights, 'wavelet.bias': torch.zeros(4)}}, 'wavelet.bias'),
        ]:
            with self.subTest(error=error):
                torch.save({**self.state, **patch}, self.source)
                with self.assertRaisesRegex(ValueError, error):
                    migrate(self.source, self.output)
                self.assertFalse(self.output.exists())
                with self.assertRaisesRegex(ValueError, error):
                    load_denoiser(self.source, self.cpu, 'v6')

    def test_native_checkpoint_requires_all_new_weights(self):
        migrate(self.source, self.output)
        state = torch.load(self.output, weights_only=True)
        del state['weights']['priors.weight']
        torch.save(state, self.output)
        with self.assertRaisesRegex(ValueError, 'priors.weight'):
            load_denoiser(self.output, self.cpu, 'v6')

    @torch.no_grad()
    def test_controls_and_ablation_on_nonzero_adapters(self):
        model = load_denoiser(self.source, self.cpu, 'v6')
        x = torch.rand((1, 19, 32, 48), generator=torch.Generator().manual_seed(51))
        base = model(x)
        model.details.bias.fill_(0.7)
        model.details.bias[-3] = -1.  # Faint-star protection limits negative flux.
        model.scene.grade.bias[2] = 0.5
        model.scene.routing.bias[0] = 1.0
        model.priors.weight.fill_(0.02)
        adjusted = model(x)
        for knob in Strengths._fields:
            with self.subTest(knob=knob):
                changed = model(x, knobs=Strengths()._replace(**{knob: 0.}))
                self.assertGreater((adjusted - changed).abs().max().item(), 1e-6)
        model.disabled = frozenset(BRANCHES)
        torch.testing.assert_close(model(x), base, atol=0, rtol=0)
        path = self.root / 'input.png'
        src = np.random.default_rng(8).integers(0, 65536, (37, 41, 3), dtype=np.uint16)
        write_cv(path, src)
        raw = predict_png(model, path, self.cpu, 64, 8, strengths=(0.,) * 8)
        np.testing.assert_array_equal(np.rint(raw * 65535), src[..., ::-1])
        with self.assertRaisesRegex(ValueError, 'strengths'):
            predict_png(model, path, self.cpu, 64, 8, strengths=Strengths(protect=-1.))

    def test_grade_exclusion_resume_and_joint_transfer(self):
        a, b, c, d = (self.root / n for n in 'abcd')
        for i, path in enumerate((a, b, c)):
            path.mkdir()
            src = np.random.default_rng(i).integers(10, 150, (39, 45, 3), dtype=np.uint8)
            write_cv(path / 'light.png', src)
            write_cv(path / 'truth.png', src + 20)
        run = self.root / 'adapter'
        options = dict(png=True, task='v6', train=[a, b, d], val=[c], run=run, grade_b=[b],
                       exclude=[d], grade_c=[c], init_from=self.source, device='cpu', width=4,
                       steps=1, epochs=1, patch=32, batch=2, val_patches=1)
        def args(**changes):
            return resolve_training_args(argparse.Namespace(**{**options, **changes}))

        with self.assertRaisesRegex(ValueError, 'unique pair'):
            args(grade_b=[b, c])
        with self.assertRaisesRegex(ValueError, 'validation fields'):
            train_png(args(val=[self.root / 'M45'], grade_c=[]))
        train_png(args())
        state = torch.load(run / 'last.pt', weights_only=True)
        self.assertNotIn(str(d), state['settings']['train'])
        for key, value in self.state['weights'].items():
            torch.testing.assert_close(state['weights'][key], value, atol=0, rtol=0)
        self.assertGreater(state['weights']['priors.weight'].abs().max().item(), 0)
        self.assertGreater(state['weights']['spatial.quarter.weight'].abs().max().item(), 0)
        self.assertEqual(state['metrics']['val_ms_ssim'], 0.)
        train_png(args(init_from=None, resume=run / 'last.pt'))
        self.assertEqual(torch.load(run / 'last.pt', weights_only=True)['epoch'], 2)
        joint = self.root / 'joint'
        train_png(args(run=joint, stage='joint', init_from=run / 'last.pt'))
        trained = load_denoiser(joint / 'best.pt', self.cpu, 'v6')
        self.assertFalse(torch.equal(trained.stem[0].weight, self.state['weights']['stem.0.weight']))
        for controls in PRESETS.values():
            image = predict_png(trained, a / 'light.png', self.cpu, 64, 8, strengths=controls)
            self.assertTrue(np.isfinite(image).all() and image.min() >= 0 and image.max() <= 1)

    def test_migration_is_one_way_and_cannot_overwrite_the_original(self):
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            migrate(self.source, self.source)
        migrate(self.source, self.output)
        with self.assertRaisesRegex(ValueError, 'V4'):
            migrate(self.output, self.root / 'again.pt')
        with self.assertRaisesRegex(ValueError, 'task'):
            load_denoiser(self.output, self.cpu, 'joint')
