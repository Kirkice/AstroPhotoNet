import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from astrophotonet.layers import export_layers


class LayerExportTests(unittest.TestCase):
    def test_export_preserves_color_and_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'input.png'
            folder = Path(tmp) / 'layers'
            pixels = np.random.default_rng(8).integers(0, 65536, (71, 93, 3), dtype=np.uint16)
            pixels[32, 32] = [0, 65535, 100]
            cv2.imwrite(str(source), pixels)
            export_layers(source, folder)

            def load(name):
                image = cv2.imread(str(folder / (name + '.png')), cv2.IMREAD_UNCHANGED)
                self.assertEqual(image.dtype, np.uint16)
                return image.astype(np.int32)

            np.testing.assert_array_equal(load('reconstruction'), pixels)
            total = sum(load(key) for key in ('stars', 'nebula', 'sky'))
            np.testing.assert_allclose(total, pixels, rtol=0, atol=1)
            weights = sum(load(key) for key in ('star_mask', 'nebula_mask', 'sky_mask'))
            np.testing.assert_allclose(weights, 65535, rtol=0, atol=1)
            with self.assertRaises(FileExistsError):
                export_layers(source, folder)
