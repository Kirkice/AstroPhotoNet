import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from sirlimax.web import Dashboard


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

    def test_stop_before_checkpoint(self):
        self.app.start(self.request)
        self.app.stop('first')
        self.app.shutdown()
        state = self.app.state('first')
        self.assertEqual(state['job']['status'], 'stopped')
        self.assertFalse(state['resume'])
