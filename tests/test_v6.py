import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sirlimax.denoise import load_denoiser, predict_png
from sirlimax.images import write_cv
from sirlimax.joint import JOINT, WAVELET_JOINT, JointRestorer
from sirlimax.masks import MASK_VERSION
from sirlimax.model import PNG_PREPROCESSING
from sirlimax.v6 import ARCHITECTURE
from sirlimax.v6.migration import migrate


class AstroBeautyTests(unittest.TestCase):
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
        for path in (self.source, self.output):
            with self.subTest(path=path):
                model = load_denoiser(path, self.cpu, 'v6')
                self.assertEqual(model.architecture, ARCHITECTURE)
                self.assertEqual(model.png_settings, self.state['settings'])
                torch.testing.assert_close(model.state_dict(), self.state['weights'], atol=0, rtol=0)
                torch.testing.assert_close(model(x), expected, atol=0, rtol=0)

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

    def test_migration_is_one_way_and_cannot_overwrite_the_original(self):
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            migrate(self.source, self.source)
        migrate(self.source, self.output)
        with self.assertRaisesRegex(ValueError, 'V4'):
            migrate(self.output, self.root / 'again.pt')
        with self.assertRaisesRegex(ValueError, 'task'):
            load_denoiser(self.output, self.cpu, 'joint')
