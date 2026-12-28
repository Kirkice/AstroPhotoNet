import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from astrophotonet.images import write_finished
from astrophotonet.v72 import finish, metrics, variants
from astrophotonet.v72_pairs import run


class HybridTests(unittest.TestCase):
    def test_all_profiles_process_a_gradient_without_external_siril(self):
        y, x = np.mgrid[:99, :129]
        frame = np.repeat((.1 + .001*x + .0005*y)[..., None], 3, axis=2).astype('f')
        frame[36:58, 60:80, 0] += .2
        with patch.dict(os.environ, PATH='', SIRIL_CLI='missing', ProgramFiles='missing'):
            outputs = dict(variants(frame))
        for name, image in outputs.items():
            self.assertEqual(image.shape, frame.shape)
            self.assertTrue(np.isfinite(image).all())
            self.assertGreater(float(np.abs(image-frame).max()), 1e-4, name)
        self.assertLess(np.ptp(outputs['gradient'][:, :, 1]), np.ptp(frame[:, :, 1]))
        self.assertGreater(outputs['color'][45, 70, 0], outputs['balanced'][45, 70, 0])

    def test_score_penalizes_clipping_and_stellar_changes(self):
        frame = np.full((100, 100, 3), .1, np.float32)
        frame[50, 50] = .9
        damaged = frame.copy()
        damaged[:10] = 1
        damaged[50, 50] = .1
        self.assertLess(metrics(frame, damaged)['score'], metrics(frame, frame)['score'])

    def test_nebula_lift_continues_under_stellar_wings(self):
        y, x = np.mgrid[-80:81, -80:81]
        r2 = x*x + y*y
        field = (.04 + .22*np.exp(-r2/2400)).astype('f')
        star = (.32*np.exp(-r2/8)).astype('f')
        rgb = np.repeat((field+star)[..., None], 3, axis=2)
        result = finish(rgb)
        wing = (r2 >= 6**2) & (r2 <= 9**2)
        outer = (r2 >= 14**2) & (r2 <= 17**2)
        change = (result-rgb).mean(2)
        self.assertGreater(change[outer].mean(), .005)
        self.assertGreater(change[wing].mean(), .7*change[outer].mean())
        self.assertLess(abs(change[80, 80]-change[wing].mean()), .01)
    def test_isp_odd_size_and_highlights(self):
        y, x = np.mgrid[-48:49, -64:65]
        frame = (.05 + np.exp(-(x*x + y*y)/800)[..., None]*[.6, .2, .2]).astype('f')
        frame[25, 35] = 1
        out = finish(frame)
        self.assertEqual(out.shape, frame.shape)
        self.assertTrue(out.min() >= 0 and out.max() <= 1)
        self.assertGreater(out[48, 64, 0], frame[48, 64, 0])
        self.assertGreater(out[25, 35].min(), .95)

    def test_publication_rejects_path_escape_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            capture = root/'0001'
            capture.mkdir()
            frame = np.full((64, 64, 3), .15, np.float32)
            for name in ('light.png', 'balanced.png'):
                write_finished(capture/name, frame)
            args = Namespace(select=root, pick=['0001=balanced'], output=root/'chosen', checkpoint=None)
            for field in ('../unsafe', 'm45'):
                (root/'review.json').write_text(json.dumps({'captures': {'0001': {'field': field}}}))
                if field == 'm45':
                    run(args)
                else:
                    with self.assertRaises(ValueError):
                        run(args)
                    self.assertFalse(args.output.exists())
            self.assertEqual((args.output/'0001/m45/RGB/truth.png').read_bytes(), (capture/'balanced.png').read_bytes())
            with self.assertRaises(FileExistsError):
                run(args)
