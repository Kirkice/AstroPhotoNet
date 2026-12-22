import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from astrophotonet.denoise import predict_png
from astrophotonet.images import read_cv, write_cv
from astrophotonet.joint import JOINT, JointRestorer
from astrophotonet.masks import MASK_VERSION
from astrophotonet.model import PNG_PREPROCESSING
from astrophotonet.render_job import main
from astrophotonet.superres.engine import upscale_bgr16
from astrophotonet.v6.migration import migrate


class RenderJobTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / '星.png'
        self.pixels = np.random.default_rng(4).integers(0, 65536, (35, 45, 3), dtype=np.uint16)
        write_cv(self.source, self.pixels)

    def run_job(self, task, checkpoint=None, *, status=0, **options):
        folder = self.root / task
        folder.mkdir()
        request = dict(source=str(self.source), task=task, checkpoint=checkpoint and str(checkpoint),
                       tile=48, halo=8, device='cpu', quality='fast', **options)
        (folder / 'request.json').write_text(json.dumps(request), encoding='utf-8')
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            result = main(folder)
        events = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(result, status, events)
        self.assertEqual(events[-1]['stage'], 'error' if status else 'done')
        return folder, events

    def assert_progress(self, events, stage, total):
        counts = [(e['done'], e['total']) for e in events if e['stage'] == stage and e['done']]
        self.assertEqual(counts, [(i, total) for i in range(1, total + 1)])

    def make_checkpoint(self):
        checkpoint = self.root / 'joint.pt'
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(3)
            model = JointRestorer(4)
            for parameter in model.parameters():
                parameter.add_(0.02 * torch.randn_like(parameter))
        torch.save(dict(task='joint', architecture=JOINT, width=4, weights=model.state_dict(),
                        preprocessing=PNG_PREPROCESSING, mask_version=MASK_VERSION,
                        settings=dict(band_mode='RGB')), checkpoint)
        return checkpoint, model.eval()

    def test_joint_and_v4_import_then_sr(self):
        checkpoint, model = self.make_checkpoint()
        joint, events = self.run_job('joint', checkpoint)
        self.assert_progress(events, 'infer', 4)
        self.assertFalse((joint / 'upscale.png').exists())
        restored = read_cv(joint / 'restored.png')
        self.assertFalse(np.array_equal(restored, self.pixels))
        imported, events = self.run_job('v6', checkpoint, scale=2)
        self.assert_progress(events, 'infer', 4)
        self.assert_progress(events, 'sr', 4)
        np.testing.assert_array_equal(read_cv(imported / 'restored.png'), restored)
        sr = read_cv(imported / 'upscale.png')
        self.assertEqual(sr.shape, (70, 90, 3))
        raw = predict_png(model, self.source, torch.device('cpu'), 48, 8)
        expected = upscale_bgr16(raw, 2, 'fast', 'cpu', tile=48)
        np.testing.assert_array_equal(sr, expected)

    def test_native_v6_zero_strength_preserves_source(self):
        checkpoint, _ = self.make_checkpoint()
        native = self.root / 'native.pt'
        migrate(checkpoint, native)
        folder, events = self.run_job('v6', native, preset='detail', controls={'overall': 0})
        self.assert_progress(events, 'infer', 0)
        np.testing.assert_array_equal(read_cv(folder / 'restored.png'), self.pixels)

    def test_v7_custom_strength_overrides_preset_on_v65_weights(self):
        checkpoint, _ = self.make_checkpoint()
        native = self.root / 'native.pt'
        migrate(checkpoint, native)
        for task in ('v7', 'v7.1'):
            folder, _ = self.run_job(task, native, preset='vivid', controls={'overall': 0})
            np.testing.assert_array_equal(read_cv(folder / 'restored.png'), self.pixels)

    def test_invalid_siril_profile_fails_before_inference(self):
        folder, events = self.run_job('v7.2', status=1, siril_profile='../siril.exe')
        self.assertIn('ISP', events[-1]['message'])
        self.assertFalse((folder / 'restored.png').exists())

    def test_standalone_fractional_sr(self):
        folder, events = self.run_job('sr', scale=1.5)
        self.assertFalse((folder / 'restored.png').exists())
        self.assert_progress(events, 'sr', 2)
        sr = read_cv(folder / 'upscale.png')
        self.assertEqual(sr.dtype, np.uint16)
        self.assertEqual(sr.shape, (53, 68, 3))

    def test_missing_checkpoint_returns_terminal_error(self):
        folder, events = self.run_job('joint', self.root / 'missing.pt', status=1)
        self.assertIn('missing.pt', events[-1]['message'])
        self.assertFalse((folder / 'restored.png').exists())
