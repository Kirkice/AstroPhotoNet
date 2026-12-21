import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from astrophotonet.cli import main
from astrophotonet.images import read_cv, write_cv
from astrophotonet.superres.engine import upscale_bgr16


class AstroSRTests(unittest.TestCase):
    device = torch.device('cpu')

    def test_odd_dimensions_and_uniform_colour(self):
        rgb = np.full((17, 31, 3), [0.02, 0.23, 0.97], np.float32)
        for scale, quality, shape in [(1, 'fast', (17, 31)), (1.5, 'quality', (26, 47)),
                                      (2, 'pro', (34, 62)), (3, 'ultra', (51, 93)), (4, 'fast', (68, 124))]:
            with self.subTest(scale=scale):
                out = upscale_bgr16(rgb, scale, quality, self.device)
                self.assertEqual(out.shape, (*shape, 3))
                self.assertEqual(out.dtype, np.uint16)
                self.assertLessEqual(np.max(np.abs(out - rgb[0, 0, ::-1] * 65535)), 0.51)

    def test_saturated_star_and_dark_sky_have_no_rings(self):
        rgb = np.full((41, 41, 3), 0.1, np.float32)
        rgb[20, 20] = 1
        out = upscale_bgr16(rgb, 3, 'pro', self.device)
        self.assertEqual(out[61, 61, 0], 65535)
        self.assertGreaterEqual(out.min(), 6553)
        self.assertLessEqual(out[:58].max(), 6554)
        np.testing.assert_array_equal(out[..., 0], out[..., 2])

    def test_overlap_matches_whole_frame_on_oblique_edge(self):
        y, x = np.indices((91, 111), dtype=np.float32)
        rgb = np.stack([x / 120, 0.1 + 0.6 * (x > y), np.exp(-((x - y) / 2)**2)], axis=2, dtype=np.float32)
        for scale, quality in [(1.5, 'fast'), (2, 'pro')]:
            with self.subTest(scale=scale):
                full = upscale_bgr16(rgb, scale, quality, self.device)
                tiled = upscale_bgr16(rgb, scale, quality, self.device, tile=80)
                error = cv2.absdiff(tiled, full)
                self.assertLessEqual(error.max(), 16)
                self.assertLess(error.mean(), 1)

    def test_diffuse_dust_gains_contrast_without_amplifying_blank_sky(self):
        rng = np.random.default_rng(442)
        y, x = np.indices((112, 192), dtype=np.float32)
        sky = rng.normal(0.22, 0.004, x.shape).astype(np.float32)
        dust = 0.08 * np.exp(-((x - 132 - 5 * np.sin(y / 12)) / 7)**2)
        rgb = np.repeat((sky - dust)[..., None], 3, axis=2)
        contrasts = []
        for mode in ('quality', 'pro', 'ultra'):
            out = upscale_bgr16(rgb, 2, mode, self.device)[..., 0].astype(np.float32) / 65535
            self.assertLess(out[:, :96].std(), 0.0045)
            contrasts.append(out[:, 200:224].mean() - out[:, 260:268].mean())
        self.assertGreater(contrasts[1], contrasts[0] * 1.08)
        self.assertGreater(contrasts[2], contrasts[1] * 1.03)

    def test_subpixel_star_position_survives_area_sampling(self):
        y, x = np.indices((92, 116), dtype=np.float32)
        hd = 0.8 * np.exp(-((x - 47.3)**2 + (y - 36.7)**2) / 18)
        lr = cv2.resize(hd, (58, 46), interpolation=cv2.INTER_AREA)
        rgb = np.repeat(lr[..., None], 3, axis=-1)
        sr = upscale_bgr16(rgb, 2, 'pro', self.device)[..., 1].astype(np.float32) / 65535
        self.assertAlmostEqual(float((sr * x).sum() / sr.sum()), 47.3, delta=0.15)
        self.assertAlmostEqual(float((sr * y).sum() / sr.sum()), 36.7, delta=0.15)
        nearest = cv2.resize(lr, (116, 92), interpolation=cv2.INTER_NEAREST)
        self.assertLess(np.mean((sr - hd)**2), np.mean((nearest - hd)**2))

    def test_png_cli_preserves_16bit_values_and_rejects_unsafe_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / '星云.png'
            output = root / 'result.png'
            bgr = np.full((17, 29, 3), (314, 751, 65534), np.uint16)
            write_cv(source, bgr)

            def run(dest):
                cmd = ['astrophotonet', 'superres', '--device', 'cpu', '--source', str(source),
                       '--output', str(dest), '--scale', '1']
                with patch.object(sys, 'argv', cmd), redirect_stderr(io.StringIO()):
                    main()

            run(output)
            np.testing.assert_array_equal(read_cv(output), bgr)
            for dest in (source, output.with_suffix('.jpg')):
                with self.assertRaises(SystemExit):
                    run(dest)
            np.testing.assert_array_equal(read_cv(source), bgr)
            write_cv(source, np.zeros((17, 29, 4), np.uint8))
            with self.assertRaises(SystemExit):
                run(output)
            np.testing.assert_array_equal(read_cv(output), bgr)
