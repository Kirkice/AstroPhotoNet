import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from astrophotonet.denoise import _components, _expert_loss, load_denoiser, train_png
from astrophotonet.images import read_finished, write_finished
from astrophotonet.masks import EXPERTS, MASK_VERSION
from astrophotonet.model import DENOISER, ResidualUNet, predict_tiled, read_checkpoint
from astrophotonet.png_data import PngPair
from astrophotonet.train_config import add_training_arguments, resolve_training_args


class DenoiseTests(unittest.TestCase):
    def test_star_contrast_is_not_a_background_penalty(self):
        target = torch.full((1, 3, 16, 16), 0.1)
        target[:, :, 8, 8] = 0.85
        y, color, star = _components(torch.full_like(target, 0.1), target)
        self.assertAlmostEqual(y.item(), 0.1)
        self.assertLess(color.item(), 1e-6)
        self.assertLess(star.item(), 1e-6)
        diff = torch.zeros_like(target)
        diff[:, 0, 8, 8] = -0.5
        _, color, star = _components(diff, target)
        self.assertGreater(color.item(), 0)
        self.assertGreater(star.item(), 0)
        self.assertEqual(_components(diff, torch.zeros_like(target))[2].item(), 0)

    def test_empty_masks_protect_rgb_instead_of_learning_the_reference(self):
        source = torch.zeros(1, 4, 16, 16)
        for task in EXPERTS:
            with self.subTest(task=task):
                args = argparse.Namespace(task=task, chroma_weight=1, star_weight=0.2)
                raw = torch.full((1, 3, 16, 16), 0.1, requires_grad=True)
                terms = _expert_loss(raw, source, torch.ones_like(raw), args)
                self.assertAlmostEqual(terms['loss'].item(), 0.1)
                terms['loss'].mean().backward()
                self.assertTrue(torch.all(raw.grad > 0))

    def test_star_centroid_distinguishes_displacement_from_dimming(self):
        target = torch.zeros(1, 3, 16, 16)
        target[:, :, 8, 8] = 0.8
        source = torch.cat((target, torch.ones_like(target[:, :1])), dim=1)
        args = argparse.Namespace(task='stars', chroma_weight=1, star_weight=0.2)
        shifted = _expert_loss(target.roll(1, dims=3), source, target, args)
        dimmed = _expert_loss(target * 0.5, source, target, args)
        self.assertAlmostEqual(shifted['flux'].item(), 0, places=6)
        self.assertAlmostEqual(shifted['centroid'].item(), 1, places=6)
        self.assertGreater(dimmed['flux'].item(), 0)
        self.assertAlmostEqual(dimmed['centroid'].item(), 0, places=6)

    def test_sky_bias_and_nebula_detail_ignore_pixels_outside_the_layer(self):
        source = torch.zeros(1, 4, 16, 16)
        source[:, 3, :, :8] = 1
        target = torch.zeros_like(source[:, :3])
        target[:, :, :, 8:] = 1
        args = argparse.Namespace(task='sky', chroma_weight=1, star_weight=0.2)
        raw = source[:, :3].clone()
        self.assertEqual(_expert_loss(raw, source, target, args)['loss'].item(), 0)
        raw[:, 0, :, :8] = 0.2
        flat = _expert_loss(raw, source, target, args)
        self.assertGreater(flat['background'].item(), 0)
        self.assertEqual(flat['gradient'].item(), 0)
        self.assertAlmostEqual(flat['structure'].item(), 0, places=6)
        args.task = 'nebula'
        raw[:, 0, ::2, :8] = 0
        textured = _expert_loss(raw, source, target, args)
        self.assertGreater(textured['gradient'].item(), 0)
        self.assertGreater(textured['structure'].item(), 0)

    def test_zero_initialized_denoiser_keeps_odd_sized_rgb_images(self):
        model = ResidualUNet(2, DENOISER)
        image = np.random.default_rng(8).random((17, 23, 3), dtype=np.float32)
        result = predict_tiled(model, image, torch.device('cpu'), 32, 8)
        np.testing.assert_array_equal(image, result)

    def _args(self, root, run, *flags):
        parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
        add_training_arguments(parser, png=True)
        return resolve_training_args(parser.parse_args([
            '--train', str(root / 'M20/RGB'), '--val', str(root / 'M78'), '--run', str(root / run),
            '--device', 'cpu', '--steps', '1', '--patch', '16', '--batch', '1', '--val-patches', '1',
            '--width', '3', '--epochs', '1', *flags]))

    def test_rejects_same_target_across_filters_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'sky-field leakage'):
                train_png(self._args(root, 'run', '--val', str(root / 'm20/SHO')))
            with self.assertRaisesRegex(ValueError, 'star weight'):
                self._args(root, 'run', '--star-weight', 'nan')

    def test_resume_retains_best_and_preview_matches_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(5)
            for field in ['M20/RGB', 'M78']:
                source = rng.random((40, 40, 3), dtype=np.float32)
                write_finished(root / field / 'light.png', source)
                write_finished(root / field / 'truth.png', source ** 1.2)
            run = root / 'split'
            train_png(self._args(root, 'split'))
            train_png(self._args(root, 'split', '--resume', str(run / 'last.pt')))
            train_png(self._args(root, 'continuous', '--epochs', '2'))
            last = torch.load(run / 'last.pt', weights_only=True)
            full = torch.load(root / 'continuous/last.pt', weights_only=True)
            torch.testing.assert_close(last['weights'], full['weights'], rtol=0, atol=0)
            records = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([r['epoch'] for r in records], [1, 2])
            best = torch.load(run / 'best.pt', weights_only=True)
            self.assertEqual(best['metrics'], min(records, key=lambda r: r['val_loss']))
            with self.assertRaises(ValueError):
                read_checkpoint(run / 'last.pt')
            model = load_denoiser(run / 'last.pt', torch.device('cpu'))
            frame = run / 'previews/0002'
            source = read_finished(frame / 'light.png')
            np.testing.assert_array_equal(source, read_finished(run / 'previews/0001/light.png'))
            pred = model(torch.from_numpy(source.transpose(2, 0, 1)[None])).detach()[0].permute(1, 2, 0).numpy()
            np.testing.assert_allclose(read_finished(frame / 'prediction.png'), pred, atol=1/65535)
            np.testing.assert_allclose(read_finished(frame / 'residual.png'), np.clip(0.5+4*(pred-source), 0, 1), atol=2/65535)

    def test_expert_resume_and_single_mask_rgb_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Every possible training crop contains both the core and soft wings.
            y, x = np.mgrid[:24, :24]
            profile = np.exp(-((x - 12)**2 + (y - 12)**2) / 8)
            light = (0.15 + profile[..., None] * [0.65, 0.4, 0.22]).astype(np.float32)
            for field in ['M20/RGB', 'M78/RGB']:
                write_finished(root / field / 'light.png', light)
                write_finished(root / field / 'truth.png', light * 0.8)
            flags = ['--val', str(root / 'M78/RGB'), '--lr', '0.01']
            run = root / 'expert'
            path = run / 'last.pt'
            train_png(self._args(root, 'expert', *flags, '--task', 'stars'))
            with self.assertRaisesRegex(ValueError, 'task'):
                train_png(self._args(root, 'expert', *flags, '--task', 'sky', '--resume', str(path)))
            device = torch.device('cpu')
            with self.assertRaisesRegex(ValueError, 'task'):
                load_denoiser(path, device)
            train_png(self._args(root, 'expert', *flags, '--task', 'stars', '--resume', str(path)))
            state = torch.load(path, weights_only=True)
            self.assertEqual(state['task'], 'stars')
            self.assertEqual(state['mask_version'], MASK_VERSION)
            self.assertEqual([r['epoch'] for r in state['history']], [1, 2])
            model = load_denoiser(path, device, task='stars')
            source, target, _ = PngPair(root / 'M78/RGB', 16, False, task='stars').crop(0, 16, None)
            rgb, mask = source[:3], source[3:]
            with torch.no_grad():
                raw = model(source[None])[0]
            pred = rgb + mask * (raw - rgb)
            self.assertGreater(((1 - mask) * (pred - rgb)).abs().max().item(), 1/65535)
            self.assertAlmostEqual(state['metrics']['val_mae'], (pred - target).abs().mean().item())
            self.assertAlmostEqual(state['metrics']['baseline_val_mae'], (rgb - target).abs().mean().item())
            frame = run / 'previews/0002'
            for name, tensor in [('light', rgb), ('truth', target), ('prediction', pred)]:
                np.testing.assert_allclose(read_finished(frame / f'{name}.png'),
                                           tensor.permute(1, 2, 0).numpy(), atol=1/65535)
            state['mask_version'] = 'incompatible'
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, 'mask version'):
                load_denoiser(path, device, task='stars')
            with self.assertRaisesRegex(ValueError, 'mask version'):
                train_png(self._args(root, 'expert', *flags, '--task', 'stars', '--resume', str(path)))

    def test_flat_validation_early_stops_without_replacing_first_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.full((32, 32, 3), 0.2, dtype=np.float32)
            for field in ['M20/RGB', 'M78']:
                for name in ('light.png', 'truth.png'):
                    write_finished(root / field / name, image)
            train_png(self._args(root, 'flat', '--epochs', '4', '--patience', '1'))
            self.assertEqual(torch.load(root / 'flat/last.pt', weights_only=True)['epoch'], 2)
            self.assertEqual(torch.load(root / 'flat/best.pt', weights_only=True)['epoch'], 1)
