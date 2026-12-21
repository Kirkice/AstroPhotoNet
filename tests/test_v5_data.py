import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from astrophotonet.png_data import PngPair, SceneInputs, frame_box, frame_thumbnail


class V5DataTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def write_pair(self, light, truth):
        for name, image in (("light.png", light), ("truth.png", truth)):
            self.assertTrue(cv2.imwrite(str(self.root / name), image[..., ::-1]))

    def test_portrait_thumbnail_and_crop_use_same_padding_and_scale(self):
        rgb = np.full((512, 200, 3), [65535, 1234, 0], np.uint16)
        thumb = frame_thumbnail(rgb)
        self.assertEqual(thumb.shape, (3, 256, 256))
        self.assertEqual(thumb[:, :, :78].count_nonzero(), 0)
        self.assertEqual(thumb[:, :, 178:].count_nonzero(), 0)
        color = torch.tensor([1, 1234 / 65535, 0])
        torch.testing.assert_close(thumb[:, :, 78:178], color[:, None, None].expand(3, 256, 100))
        torch.testing.assert_close(frame_box(rgb, 30, 14, 90, 70), torch.tensor([85, 15, 120, 60]) / 256)

    def test_augmented_crops_match_both_letterboxes_with_odd_padding(self):
        y, x = np.mgrid[:97, :256]
        light = np.stack((x, y, x // 2 + y), axis=-1).astype(np.uint8)
        self.write_pair(light, 255 - light)
        pair = PngPair(self.root, 32, True, "v5", style=True)
        rng = np.random.default_rng(42)
        orientations = set()
        for _ in range(32):
            source, target, (thumb, reference, box, style) = pair.crop(1, 32, rng)
            self.assertTrue(style.item())
            x0, y0, x1, y1 = (box * 256).round().int().tolist()
            torch.testing.assert_close(thumb[:, y0:y1, x0:x1], source[:3])
            torch.testing.assert_close(reference[:, y0:y1, x0:x1], target)
            torch.testing.assert_close(target, 1 - source[:3])
            orientations.add(tuple(source[:2, 0, [0, -1]].flatten().tolist()))
        self.assertEqual(len(orientations), 8)

    def test_stellar_split_and_diffuse_evidence_are_frame_registered(self):
        y, x = np.mgrid[:127, :171]
        light = 0.2 - 0.12 * np.exp(-(x - 120)**2 / 128)
        for row, col, flux in ((45, 49, 0.65), (80, 83, 1.1)):
            light += flux * np.exp(-((x - col)**2 + (y - row)**2) / 2.5)
        rgb = np.repeat(np.rint(light.clip(0, 1) * 65535).astype(np.uint16)[..., None], 3, axis=2)
        path = self.root / "light.png"
        scene = SceneInputs(path, rgb, v5=True)
        frame = scene.crop(rgb, 0, 0)
        self.assertEqual(frame.shape, (127, 171, 24))
        np.testing.assert_array_equal(frame[..., :15], SceneInputs(path, rgb).crop(rgb, 0, 0))
        tile = scene.crop(rgb[33:93, 29:147], 33, 29)
        np.testing.assert_allclose(tile[..., 15:], frame[33:93, 29:147, 15:], atol=1e-6)
        self.assertTrue(((frame[..., 15:] >= 0) & (frame[..., 15:] <= 1)).all())
        self.assertTrue((frame[..., 15:18] <= frame[..., :3]).all())
        self.assertLess(frame[45, 49, 15], 0.3)
        self.assertGreater(frame[45, 49, 18], 0.1)
        self.assertGreater(frame[45, 49, 19], frame[80, 83, 19])
        self.assertEqual(frame[80, 83, 22], 0)
        self.assertGreater(frame[64, 120, 20], 0.5)
        self.assertGreater(frame[64, 120, 21], frame[64, 100, 21])
        self.assertGreater(frame[64, 128, 23], 0.5)

    def test_replacing_reference_never_changes_source_features(self):
        light = np.full((32, 32, 3), 32, np.uint8)
        self.write_pair(light, light)
        original, _, (thumb, reference, box, style) = PngPair(self.root, 32, False, "v5").crop(0, 32, None)
        self.assertFalse(style.item())
        torch.testing.assert_close(original[15:18], original[:3])
        self.assertEqual(original[18].count_nonzero(), 0)
        self.write_pair(light, 255 - light)
        changed, _, (same, other, location, _) = PngPair(self.root, 32, False, "v5").crop(0, 32, None)
        torch.testing.assert_close(original, changed)
        torch.testing.assert_close(thumb, same)
        torch.testing.assert_close(box, location)
        self.assertFalse(torch.equal(reference, other))
