import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from astrophotonet.fusion import Fusion, fuse_image
from astrophotonet.model import EXPERT, ResidualUNet, predict_tiled
from astrophotonet.train_config import validate_png_task


class FusionTests(unittest.TestCase):
    def test_partial_strengths_gate_once_and_keep_tile_alignment(self):
        image = np.full((19, 33, 3), 0.4, np.float32)
        y, x = np.mgrid[:19, :33].astype(np.float32)
        masks = (x / 64, y / 36, 1 - x / 64 - y / 36)
        strengths = (0.0, 0.75, 0.25)
        models = [ResidualUNet(2, EXPERT) for _ in masks]
        expected = image.copy()
        for i, (model, mask, strength) in enumerate(zip(models, masks, strengths)):
            with torch.no_grad():
                model.output.bias[i] = 0.1
            expected[..., i] += mask * strength * 0.1
        result = predict_tiled(Fusion(models, strengths), image, torch.device('cpu'), 32, 8, masks=masks)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-7)

    def test_zero_bypasses_cache_and_preserves_16bit_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'light.png'
            output = path.with_name('result.png')
            rgb = np.random.default_rng(54).integers(0, 65536, (21, 37, 3), dtype=np.uint16)
            cv2.imwrite(str(path), rgb)
            device = torch.device('cpu')
            fuse_image(path, output, {}, {'stars': 0}, device)
            np.testing.assert_array_equal(cv2.imread(str(output), -1), rgb)
            self.assertFalse((path.parent / 'masks').exists())
            for strengths in ({'sky': -1}, {'stars': 1.2}, {'sky': float('nan')}, {'stars': 0.5}):
                with self.subTest(strengths=strengths), self.assertRaises(ValueError):
                    fuse_image(path, output, {}, strengths, device)
            with self.assertRaises(ValueError):
                fuse_image(path, path, {}, {}, device)

    def test_task_validation_keeps_filter_families_separate(self):
        for task, pairs in [('stars', ['M16/SHO', 'M78']), ('sky', ['M20/L']), ('other', ['M16/RGB'])]:
            with self.subTest(task=task), self.assertRaises(ValueError):
                validate_png_task(task, pairs)
