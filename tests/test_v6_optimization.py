import io
import unittest
from argparse import ArgumentParser, SUPPRESS
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from astrophotonet.denoise import _relocate_pairs, train_png
from astrophotonet.images import write_finished
from astrophotonet.joint import JOINT, JointRestorer
from astrophotonet.masks import MASK_VERSION
from astrophotonet.model import PNG_PREPROCESSING
from astrophotonet.png_data import png_field
from astrophotonet.train_config import add_training_arguments, resolve_training_args
from astrophotonet.training import _save_checkpoint
from astrophotonet.v6 import LEGACY
from astrophotonet.v6.model import AstroPhotoNet
from astrophotonet.v6.migration import load_v6
from astrophotonet.v6.optimization import Optimization, Schedule


def resolve(*flags):
    parser = ArgumentParser(argument_default=SUPPRESS)
    add_training_arguments(parser, png=True)
    return resolve_training_args(parser.parse_args(list(map(str, flags))))


class OptimizationTests(unittest.TestCase):
    def test_relocated_checkpoint_preserves_pair_grades_and_external_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            new = root / 'AstroPhotoNet'
            (new / 'res').mkdir(parents=True)
            old = root / 'previous' / 'res'
            external = str(root / 'external' / 'B')
            saved = dict(train=[str(old / 'A')], val=[external], grades={str(old / 'A'): 'B', external: 'A'})
            _relocate_pairs(saved, new / 'runs' / 'fit' / 'last.pt')
            self.assertEqual(saved['train'], [str(new / 'res' / 'A')])
            self.assertEqual(saved['val'], [external])
            self.assertEqual(saved['grades'], {str(new / 'res' / 'A'): 'B', external: 'A'})

    def test_warmup_peak_cosine_floor_and_constant(self):
        for warmup, kind, expected in [(2, 'cosine', [5, 10, 6, 2, 2]),
                                       (0, 'cosine', [10, 8, 4, 2, 2]),
                                       (2, 'constant', [5, 10, 10, 10, 10])]:
            plan = Schedule(10., 2., warmup, 4, kind)
            for rate in expected:
                self.assertAlmostEqual(plan.rate(), rate)
                plan.updates += 1

    def test_invalid_and_disabled_controls(self):
        config = Path(__file__).resolve().parents[1] / 'configs/v6_adapter.toml'
        for option, value in [('ema-decay', '1'), ('grad-clip', '-1'), ('warmup-epochs', '-2'),
                              ('grad-interval', '-1'), ('min-lr', '1'), ('scheduler', 'linear'),
                              ('psf-weight', 'nan'), ('faint-weight', '-1'), ('faint-floor', '1.1')]:
            with self.subTest(option=option), self.assertRaises(ValueError):
                resolve('--config', config, '--' + option, value)
        args = resolve('--config', config, '--grad-interval', 0, '--ema-decay', 0)
        runtime = Optimization(torch.nn.Linear(1, 1), args)
        runtime.observe({})
        self.assertEqual(runtime.diagnostics(), {})
        self.assertNotIn('ema', runtime.state_dict())

    def test_weighted_norms_leave_gradients_intact_and_clipping_precedes_ema(self):
        args = resolve('--task', 'v6', '--init-from', 'v4.pt', '--run', 'x', '--train', 'A', '--val', 'B',
                       '--lr', 1, '--warmup-epochs', 0, '--grad-clip', 2, '--ema-decay', .75)
        model = torch.nn.Linear(1, 1, bias=False)
        p = model.weight
        torch.nn.init.zeros_(p)
        opt = torch.optim.SGD(model.parameters(), lr=1)
        runtime = Optimization(model, args)
        p.grad = torch.ones_like(p)
        terms = {name: p * 5 for name in runtime.weights}
        runtime.observe(terms)
        self.assertAlmostEqual(runtime.diagnostics()['train_grad_chroma'], 3.)
        self.assertEqual(p.grad.item(), 1.)
        terms['chroma'].mean().backward()
        runtime.step(opt)
        self.assertAlmostEqual(p.item(), -2., places=5)
        self.assertAlmostEqual(runtime.ema.weight.item(), -.5, places=5)

    def test_decoder_split_preserves_training_and_reserves_a_test_field(self):
        configs = Path(__file__).resolve().parents[1] / 'configs'
        adapter = resolve('--config', configs / 'v6_adapter.toml')
        decoder = resolve('--config', configs / 'v6_decoder.toml')
        self.assertEqual(decoder.train, adapter.train)
        for pair in adapter.train:
            self.assertEqual(decoder.grades[str(pair)], adapter.grades[str(pair)])
        val = set(map(png_field, decoder.val))
        self.assertEqual(val, {'m45', 'm78'})
        self.assertFalse(val.intersection(map(png_field, decoder.train)))
        self.assertNotIn('lbn777', val | set(map(png_field, decoder.train)))
        with self.assertRaisesRegex(ValueError, 'peak lr'):
            resolve('--config', configs / 'v6_decoder.toml', '--lr', 3e-5)

    def test_continuity_rebalance_preserves_validation_and_survives_resume(self):
        config = Path(__file__).resolve().parents[1] / 'configs/v6_p0.toml'
        args = resolve('--config', config, '--ema-decay', 0, '--grad-interval', 1)
        for key, value in [('grad-interval', 0), ('balance-ratio', 1.1), ('wavelet-guard', 2),
                           ('continuity-max-scale', 48), ('clipping-weight', -1),
                           ('slope-preserve', 1.1), ('nebula-weight', -1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                resolve('--config', config, '--' + key, value)
        model = torch.nn.Linear(1, 1, bias=False)
        runtime = Optimization(model, args)
        p = model.weight
        terms = {name: p * 0 for name in runtime.weights}
        terms.update(low_freq=p * 100, continuity=p, loss=p * 100.5)
        runtime.observe(terms)
        self.assertGreater(runtime.continuity_scale, 1)
        runtime.balanced_loss(terms).sum().backward()
        self.assertGreater(p.grad.item(), 100.5)
        torch.testing.assert_close(terms['loss'], p * 100.5)
        restored = Optimization(model, args, runtime.state_dict())
        restored.observe(terms | {'continuity': p * 0})
        self.assertEqual(restored.continuity_scale, runtime.continuity_scale)

    def test_two_stage_decoder_config(self):
        config = Path(__file__).resolve().parents[1] / 'configs/v6_decoder2.toml'
        args = resolve('--config', config)
        self.assertEqual((args.stage, args.lr, args.continuity_weight), ('decoder2', 3e-6, .5))
        with self.assertRaisesRegex(ValueError, 'peak lr'):
            resolve('--config', config, '--lr', 3.1e-6)

    def test_decoder_only_and_equal_field_votes_on_resume(self):
        self.check_decoder('decoder', {'2'})
        self.check_decoder('decoder2', {'1', '2'})

    def check_decoder(self, stage, expected):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]), redirect_stdout(io.StringIO()):
            root = Path(tmp)
            torch.random.default_generator.manual_seed(33)
            rng = np.random.default_rng(33)
            for name, factor in [('A', .9), ('M78', .6), ('M45 first', .9), ('M45 second', .95)]:
                light = rng.uniform(.05, .5, (48, 48, 3)).astype(np.float32)
                write_finished(root / name / 'light.png', light)
                write_finished(root / name / 'truth.png', light * factor)
            model = AstroPhotoNet(4)
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(.01 * torch.randn_like(p))
            initial = root / 'init.pt'
            torch.save(dict(task='v6', architecture=model.architecture, width=4, weights=model.state_dict(),
                            preprocessing=PNG_PREPROCESSING, mask_version=MASK_VERSION,
                            settings=dict(train=['A'], val=['M78'], band_mode='RGB', width=4)), initial)
            run = root / 'decoder'
            flags = ('--task', 'v6', '--stage', stage, '--run', run, '--train', root / 'A', '--val',
                     root / 'M78', root / 'M45 first', root / 'M45 second', '--steps', 1, '--batch', 1,
                     '--epochs', 1, '--device', 'cpu', '--patch', 32, '--val-patches', 1, '--width', 4)
            if stage == 'decoder2':
                flags += ('--balance-ratio', .2, '--continuity-max-scale', 128, '--clipping-weight', .25,
                          '--wavelet-guard', .8, '--grad-interval', 1, '--slope-preserve', 1, '--nebula-weight', .5)
            train_png(resolve(*flags, '--init-from', initial))
            train_png(resolve(*flags, '--resume', run / 'last.pt'))
            saved = torch.load(run / 'last.pt', weights_only=True)
            changed = {k for k, p in model.state_dict().items() if not torch.equal(p, saved['weights'][k])}
            self.assertEqual({tuple(k.split('.')[:2]) for k in changed}, {('up', i) for i in expected})
            first, last = saved['history']
            if stage == 'decoder2':
                self.assertEqual(load_v6(run / 'best_ema.pt').wavelet_guard, .8)
                self.assertEqual(load_v6(run / 'best_ema.pt').slope_preserve, 1.)
                self.assertEqual(saved['continuity_scale'], last['continuity_scale'])
                self.assertTrue(np.isfinite(last['train_optimized_loss']))
            self.assertEqual(first['initial_validation'], last['initial_validation'])
            self.assertEqual(first['initial_validation']['val_tone'], last['val_tone'])
            for prefix in ('', 'ema_'):
                loss = last[prefix + 'val_loss']
                self.assertAlmostEqual(loss, sum(last[prefix + 'val_field_' + f + '_loss']
                                                 for f in ('m45', 'm78')) / 2)

    def test_legacy_joint_resume_keeps_backbone_optimizer_moments(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]), redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve()
            torch.random.default_generator.manual_seed(37)
            rng = np.random.default_rng(22)
            for field in ('A', 'B'):
                light = rng.uniform(.05, .45, (40, 40, 3)).astype(np.float32)
                write_finished(root / field / 'light.png', light)
                write_finished(root / field / 'truth.png', light * .8)
            path = root / 'legacy.pt'
            args = resolve('--task', 'v6', '--train', root / 'A', '--val', root / 'B', '--steps', 1,
                           '--batch', 1, '--patch', 32, '--width', 4, '--device', 'cpu', '--stage', 'joint',
                           '--epochs', 1, '--resume', path, '--accumulate', 1, '--run', root / 'new',
                           '--grad-interval', 0, '--ema-decay', 0)
            model = AstroPhotoNet(4)
            backbone = list(model.backbone())
            old = set(backbone) | set(model.spatial.parameters())
            adapters = [p for p in model.parameters() if p not in old]
            optimizer = torch.optim.AdamW([dict(params=adapters), dict(params=backbone, lr_ratio=1/3)])
            for param in adapters + backbone:
                param.grad = torch.ones_like(param)
            optimizer.step()
            settings = {key: getattr(args, key) for key in ('stage', 'steps', 'accumulate', 'batch', 'patch',
                        'width', 'seed', 'val_patches', 'grades', 'disable', 'tone_weight', 'wavelet_weight',
                        'low_freq_weight', 'star_weight', 'chroma_weight')}
            settings.update(band_mode='RGB', train=[str(root / 'A')], val=[str(root / 'B')],
                            ancestor_train=[], ancestor_val=[])
            weights = {k: v for k, v in model.state_dict().items() if not k.startswith('spatial.')}
            history = [dict(epoch=1, train_loss=0., val_loss=0., baseline_val_mae=0., val_mae=0.)]
            torch.save(dict(task='v6', architecture=LEGACY, settings=settings, width=4, weights=weights,
                            preprocessing=PNG_PREPROCESSING, mask_version=MASK_VERSION, history=history,
                            optimizer=optimizer.state_dict()), path)
            train_png(args)
            state = torch.load(root / 'new/best.pt', weights_only=True)
            self.assertEqual(state['epoch'], 2)  # Old objective must not participate in selection.
            opt = state['optimizer']
            for i in (0, 1):
                first = opt['param_groups'][i]['params'][0]
                self.assertEqual(opt['state'][first]['step'].item(), 2)
            self.assertFalse((root / 'new/best_ema.pt').exists())

    def test_resume_matches_uninterrupted_partial_accumulation_and_ema_ranking(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]), redirect_stdout(io.StringIO()):
            torch.random.default_generator.manual_seed(71)
            root = Path(tmp)
            rng = np.random.default_rng(103)
            for field in ('A', 'B'):
                light = rng.uniform(.05, .45, (40, 40, 3)).astype(np.float32)
                write_finished(root / field / 'light.png', light)
                write_finished(root / field / 'truth.png', light * .8)
            initial = root / 'v4.pt'
            torch.save(dict(task='joint', architecture=JOINT, width=4, weights=JointRestorer(4).state_dict(),
                            preprocessing=PNG_PREPROCESSING, mask_version=MASK_VERSION,
                            settings=dict(train=['A'], val=['B'], band_mode='RGB', width=4)), initial)
            full, resumed = root / 'full', root / 'resumed'
            flags = ('--task', 'v6', '--train', root / 'A', '--val', root / 'B', '--steps', 3, '--batch', 1,
                     '--patch', 32, '--width', 4, '--device', 'cpu', '--accumulate', 2, '--warmup-epochs', 1,
                     '--ema-decay', .75, '--grad-interval', 2, '--val-patches', 1, '--stage', 'joint')
            snapshot = root / 'first.pt'

            def save(path, checkpoint):
                _save_checkpoint(path, checkpoint)
                if path == full / 'last.pt' and checkpoint['epoch'] == 1:
                    _save_checkpoint(snapshot, checkpoint)

            with patch('astrophotonet.denoise._save_checkpoint', save):
                train_png(resolve(*flags, '--run', full, '--init-from', initial, '--epochs', 2))
            train_png(resolve(*flags, '--run', resumed, '--resume', snapshot, '--epochs', 1))
            state = torch.load(resumed / 'last.pt', weights_only=True)
            reference = torch.load(full / 'last.pt', weights_only=True)
            self.assertEqual(state['history'], reference['history'])
            self.assertEqual(state['scheduler']['updates'], 4)
            self.assertEqual(state['metrics']['lr'], 1e-6)
            self.assertEqual(state['metrics']['grad_samples'], 1)
            self.assertAlmostEqual(state['optimizer']['param_groups'][1]['lr'], 1e-6 / 3)
            for key in ('weights', 'ema'):
                torch.testing.assert_close(state[key], reference[key], atol=0, rtol=0)
            self.assertFalse(torch.equal(state['weights']['priors.weight'], state['ema']['priors.weight']))
            best = min(state['history'], key=lambda row: row['ema_val_loss'])
            expected = torch.load(snapshot, weights_only=True) if best['epoch'] == 1 else state
            exported = load_v6(resumed / 'best_ema.pt')
            torch.testing.assert_close(exported.state_dict(), expected['ema'], atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, 'init-from'):
                train_png(resolve(*flags, '--run', root / 'other', '--resume', resumed / 'best_ema.pt'))
