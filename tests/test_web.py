import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qsl, urlsplit

import cv2
import numpy as np
import torch

from astrophotonet.joint import JOINT, JointRestorer
from astrophotonet.masks import MASK_VERSION
from astrophotonet.model import PNG_PREPROCESSING
from astrophotonet.web import Dashboard


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        data = root / 'data'
        for pair in ('A/RGB', 'A/SHO', 'B', 'C/L'):
            folder = data / pair
            folder.mkdir(parents=True)
            for name in ('light', 'truth'):
                shape = (32, 32) if pair == 'C/L' else (32, 32, 3)
                cv2.imwrite(str(folder / f'{name}.png'), np.full(shape, 16384, np.uint16))
        config = root / 'params.toml'
        config.write_text('train=["data/A/RGB"]\nval=["data/B"]\nrun="runs/default"\n'
                          'device="cpu"\npatch=16\nwidth=2\nsteps=1\nbatch=1\nepochs=1\n')
        self.app = Dashboard(config, data, root / 'runs')
        self.addCleanup(self.app.shutdown)
        self.request = dict(name='first', roles=self.app.roles.copy(), options=self.app.options.copy())

    def test_rejects_invalid_groups_and_paths(self):
        for roles in ({'A/RGB':'train'}, {'A/RGB':'train', 'A/SHO':'val'},
                      {'A/RGB':'train', 'C/L':'val'}, {'A/RGB':'train', '../B':'val'}):
            with self.subTest(roles=roles), self.assertRaises(ValueError):
                self.app.start(dict(self.request, roles=roles))
        with self.assertRaises(ValueError):
            self.app.start(dict(self.request, name='../outside'))
        with self.assertRaises(ValueError):
            self.app.image({'pair':'../outside', 'kind':'light'})
        with self.assertRaises(ValueError):
            self.app.start(dict(self.request, options=dict(self.app.options, patch=31)))

    def test_layers_include_mono_and_reject_unknown_inputs(self):
        for q in (dict(pair='../A', kind='light'), dict(pair='A/RGB', kind='../truth'),
                  dict(pair='B', kind='truth', layer='missing')):
            with self.assertRaises(ValueError):
                self.app.layers(q)
        q = dict(pair='C/L', kind='light')
        info, _ = self.app.layers(q)
        self.assertLess(info['max_error'], 1e-6)
        raw, _ = self.app.layers(dict(q, layer='reconstruction'))
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), -1)
        np.testing.assert_array_equal(image, np.full((32, 32, 3), 64, np.uint8))

    def test_history_resume_and_preview(self):
        app = self.app
        for epoch in (1, 2):
            app.start(dict(self.request, resume=epoch == 2))
            with self.assertRaises(ValueError):
                app.start(dict(self.request, name='duplicate'))
            process = app.process
            if process:
                process.wait(timeout=30)
            result = app.state('first')
            self.assertEqual(result['job']['status'], 'done', result['logs'])
            self.assertEqual(result['records'][-1]['epoch'], epoch)
            self.assertTrue(result['resume'])
            frame, _ = app.image(dict(name='first', kind='truth', epoch=epoch))
            pixels = cv2.imdecode(np.frombuffer(frame, np.uint8), -1)
            np.testing.assert_array_equal(pixels, np.full((16, 16, 3), 16384, np.uint16))
        with self.assertRaises(ValueError):
            app.start(self.request)
        with self.assertRaises(ValueError):
            app.start(dict(self.request, resume=True, options=dict(app.options, width=4)))

    def test_legacy_history_defaults_to_full_image(self):
        meta = self.app.directory / 'old.json'
        options = self.app.options.copy()
        del options['task']
        del options['low_freq_weight']
        del options['wavelet_weight']
        del options['tone_weight']
        meta.write_text(json.dumps(dict(name='old', started=1, status='done', options=options)))
        self.assertEqual(self.app.state('old')['job']['options'], self.app.options)

    def test_seestar_split_keeps_captures_together_and_decodes_unicode_paths(self):
        data = self.app.root
        root = data.parent
        names = ('M42 猎户座大星云', 'M42 猎户座大星云 IMG_8559')
        for name in names:
            shutil.copytree(data / 'B', root / name)
        split = root / 'pairs.toml'
        split.write_text(f'train={json.dumps(names, ensure_ascii=False)}\nval=["data/B"]\n', encoding='utf-8')
        cfg = data / 'joint.toml'
        cfg.write_text('split="../pairs.toml"\ntask="joint"\nrun="../runs/sky"\ndevice="cpu"\n'
                       'patch=16\nwidth=4\nsteps=1\nbatch=1\nepochs=1\n')
        with patch('astrophotonet.web._DEFAULT_ROOT', data):
            app = Dashboard(cfg, data, root / 'runs')
            self.addCleanup(app.shutdown)
            self.assertEqual({k for k, role in app.roles.items() if role == 'train'}, set(names))
            self.assertEqual(app.image(dict(pair=names[0], kind='light'))[1], 'image/jpeg')
            with self.assertRaisesRegex(ValueError, '同一天区'):
                app.start(dict(name='leak', options=app.options, roles={names[0]: 'train', names[1]: 'val'}))
            app.start(dict(name='seestar', options=app.options, roles=app.roles))
            if process := app.process:
                process.wait(timeout=30)
            state = app.state('seestar')
            self.assertEqual(state['job']['status'], 'done', state['logs'])

    def test_joint_project_pairs_are_scoped_and_not_individual_experts(self):
        data = self.app.root
        root = data.parent
        for name in ('m8_t1p1', 'rosette_p1', 'lbn777', 'ngc7000', 'unrelated'):
            shutil.copytree(data / 'B', root / name)
        config = root / 'joint.toml'
        config.write_text('task="joint"\ntrain=["m8_t1p1","rosette_p1"]\nval=["data/B"]\n'
                          'run="runs/joint"\ndevice="cpu"\npatch=16\nwidth=4\nsteps=1\nbatch=1\nepochs=1\n')
        custom = Dashboard(config, data, root / 'runs')
        self.addCleanup(custom.shutdown)
        self.assertNotIn('m8_t1p1', custom.pairs)
        with patch('astrophotonet.web._DEFAULT_ROOT', data):
            app = Dashboard(config, data, root / 'runs')
            self.addCleanup(app.shutdown)
            self.assertEqual({k for k, v in app.roles.items() if v == 'train'}, {'m8_t1p1', 'rosette_p1'})
            self.assertEqual(app.pairs['ngc7000']['mode'], 'SHO')
            self.assertEqual(app.pairs['lbn777']['mode'], 'RGB')
            self.assertEqual(app.image(dict(pair='lbn777', kind='truth'))[1], 'image/jpeg')
            for key in ('unrelated', '../m8_t1p1'):
                with self.assertRaises(ValueError):
                    app.image(dict(pair=key, kind='light'))
            with self.assertRaises(ValueError):
                app.start(dict(name='mixed', options=app.options, roles=dict(app.roles, ngc7000='val')))
            app.start(dict(name='joint', options=app.options, roles=app.roles))
            if process := app.process:
                process.wait(timeout=30)
            state = app.state('joint')
            self.assertEqual(state['job']['status'], 'done', state['logs'])
            self.assertTrue(state['resume'])
            self.assertEqual(app.experts(), {'sky': [], 'stars': [], 'nebula': []})

    def test_expert_run_selection_and_lossless_fusion_download(self):
        app = self.app
        self.request['options']['task'] = 'sky'
        for key in ('A/RGB', 'B'):
            cv2.imwrite(str(app.root / key / 'truth.png'), np.full((32, 32, 3), 12000, np.uint16))
        app.start(self.request)
        if process := app.process:
            process.wait(timeout=30)
        state = app.state('first')
        self.assertEqual(state['job']['status'], 'done', state['logs'])
        self.assertEqual(app.experts(), {'sky': ['first'], 'stars': [], 'nebula': []})
        config = dict(pair='B', models={'sky': 'first'}, strengths=dict(sky=1, stars=0, nebula=0))
        for invalid in ({'sky': '../first'}, {'nebula': 'first'}):
            with self.assertRaises(ValueError):
                app.fuse(dict(config, models=invalid))
        result = app.fuse(config)
        query = dict(parse_qsl(urlsplit(result['download']).query))
        png, mime = app.fusion_image(query)
        self.assertEqual(mime, 'image/png')
        output = cv2.imdecode(np.frombuffer(png, np.uint8), -1)
        self.assertEqual(output.dtype, np.uint16)
        self.assertEqual(output.shape, (32, 32, 3))
        self.assertLess(output.mean(), 16384)
        with self.assertRaises(ValueError):
            app.fusion_image({'id': 'outdated'})

    def _v6_dashboard(self):
        data = self.app.root
        root = data.parent
        shutil.copytree(data / 'B', data / 'D')
        (data / 'split.toml').write_text('train=["D","A/SHO","A/RGB"]\nval=["B"]\n')
        cfg = root / 'v6.toml'
        cfg.write_text('task="v6"\nsplit="data/split.toml"\nrun="runs/beauty"\ninit_from="v4.pt"\n'
                       'grade_b=["data/D"]\ngrade_c=["data/B"]\nexclude=["data/A/SHO"]\n'
                       'disable=["contrast"]\nstage="finetune"\naccumulate=2\ndevice="cpu"\n'
                       'width=4\npatch=32\nbatch=1\nsteps=1\nepochs=1\nval_patches=1\n'
                       'scheduler="constant"\nwarmup_epochs=0\nmin_lr=0.000002\nlr=0.00004\n'
                       'ema_decay=0.9\ngrad_clip=0.7\ngrad_interval=1\n'
                       'psf_weight=0.03\nfaint_weight=0.04\nfaint_floor=0.8\n')
        app = Dashboard(cfg, data, self.app.runs)
        self.addCleanup(app.shutdown)
        return app

    def test_v6_rejects_unauthorized_initialization_and_invalid_supervision(self):
        app = self._v6_dashboard()
        options = app.options
        for change, message in [
            (dict(init_from=None), '初始化'),
            (dict(init_from=str(app.root.parent / 'v6.toml')), '初始化'),
            (dict(grades=options['grades'] | {'A/SHO': 'B'}), '级'),
            (dict(grades=options['grades'] | {'B': 'D'}), '级'),
            (dict(disable=['--resume']), '分支'),
            (dict(stage='adapter', disable=list(app.catalog()['branches'])), '分支'),
            (dict(scheduler='linear'), 'scheduler'),
            (dict(grad_interval=False), 'grad_interval'),
            (dict(ema_decay=1.0), 'ema_decay'),
        ]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                app.start(dict(name='bad', roles=app.roles, options=options | change))

    def test_v6_resume_uses_original_order_grades_and_schedule_without_initializer(self):
        app = self._v6_dashboard()
        source = app.root.parent / 'v4.pt'
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            torch.save(dict(task='joint', architecture=JOINT, width=4, weights=JointRestorer(4).state_dict(),
                            preprocessing=PNG_PREPROCESSING, mask_version=MASK_VERSION,
                            settings=dict(band_mode='RGB', width=4, train=[], val=[])), source)
        catalog = app.catalog()
        self.assertEqual(catalog['roles']['A/SHO'], 'off')
        self.assertEqual(catalog['options']['grades'], {'D': 'B', 'A/RGB': 'A', 'B': 'C'})
        request = dict(name=catalog['suggested_name'], roles=dict(sorted(catalog['roles'].items())),
                       options=catalog['options'])
        for epoch in (1, 2):
            if epoch == 2:
                source.unlink()
                with self.assertRaisesRegex(ValueError, '续训'):
                    app.start(dict(request, resume=True, options=dict(app.options, lr=0.00008)))
            app.start(dict(request, resume=epoch == 2))
            if process := app.process:
                process.wait(timeout=30)
            state = app.state('beauty')
            self.assertEqual(state['job']['status'], 'done', state['logs'])
            record = state['records'][-1]
            self.assertEqual(record['epoch'], epoch)
            self.assertAlmostEqual(record['lr'], 0.00004)
            self.assertTrue(np.isfinite([record['ema_val_loss'], record['ema_val_mae']]).all())
            self.assertTrue(any(k.startswith('train_grad_') for k in record))
        run = app.runs / 'beauty'
        self.assertTrue(app.catalog()['checkpoints'][str(run / 'best_ema.pt')])
        settings = torch.load(run / 'last.pt', map_location='cpu', weights_only=True)['settings']
        self.assertEqual(settings['train'], [str(app.root / k) for k in ('D', 'A/RGB')])
        self.assertEqual(settings['grades'], {str(app.root / k): v for k, v in app.options['grades'].items()})
        for key in ('disable', 'stage', 'accumulate', 'scheduler', 'warmup_epochs', 'min_lr', 'ema_decay',
                    'grad_clip', 'psf_weight', 'faint_weight', 'faint_floor'):
            self.assertEqual(settings[key], app.options[key], key)

    def test_stop_before_checkpoint(self):
        self.app.start(self.request)
        self.app.stop('first')
        self.app.shutdown()
        state = self.app.state('first')
        self.assertEqual(state['job']['status'], 'stopped')
        self.assertFalse(state['resume'])
