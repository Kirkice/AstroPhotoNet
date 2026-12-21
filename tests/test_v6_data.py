import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from astrophotonet.data import Patches
from astrophotonet.png_data import PngPair, SceneInputs, frame_thumbnail, tone_thumbnail
from astrophotonet.v6.data import CropSampler


class V6DataTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def write_pair(self, light, truth):
        for name, image in (("light.png", light), ("truth.png", truth)):
            self.assertTrue(cv2.imwrite(str(self.root / name), image[..., ::-1]))

    def test_v4_prefix_and_selected_v5_evidence_match_on_odd_tiles(self):
        y, x = np.mgrid[:91, :135]
        light = 0.22 - 0.14 * np.exp(-(x - 95)**2 / 125)
        light += 0.75 * np.exp(-((x - 35)**2 + (y - 40)**2) / 7)
        rgb = np.rint(light[..., None] * [65535, 30000, 10000]).astype(np.uint16)
        path = self.root / "light.png"
        scene = SceneInputs(path, rgb, v6=True)
        v5 = SceneInputs(path, rgb, v5=True)
        v4 = SceneInputs(path, rgb)
        frame = scene.crop(rgb, 0, 0)
        self.assertEqual(frame.shape, (91, 135, 19))
        self.assertEqual(frame.dtype, np.float32)
        tile = rgb[21:73, 17:109]
        crop = scene.crop(tile, 21, 17)
        np.testing.assert_array_equal(crop[..., :15], v4.crop(tile, 21, 17))
        np.testing.assert_allclose(crop[..., 15:], v5.crop(tile, 21, 17)[..., 20:24], atol=1e-6)
        np.testing.assert_allclose(crop[..., 15:], frame[21:73, 17:109, 15:], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "v5.*v6"):
            SceneInputs(path, rgb, v5=True, v6=True)

    def test_full_and_tone_only_grades_and_no_target_leakage(self):
        y, x = np.mgrid[:80, :128]
        light = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
        truth = light.astype(np.uint16) * 257
        self.write_pair(light, truth)
        source, target, (frame, tone, reference, confidence, box) = PngPair(
            self.root, 32, False, "v6", grade="A").crop(0, 32, None)
        torch.testing.assert_close(source[:3], target)
        torch.testing.assert_close(confidence, torch.ones(1, 32, 32))
        torch.testing.assert_close(frame, frame_thumbnail(light))
        x0, y0 = (source[:2, 0, 0] * 255).round()
        # The 128x80 field occupies rows 48:208 in the 256-square letterbox.
        origin = torch.stack((x0, y0 + 24))
        torch.testing.assert_close(box, torch.cat((origin, origin + 32)) / 128)
        torch.testing.assert_close(tone, tone_thumbnail(light))
        torch.testing.assert_close(reference, tone_thumbnail(truth))
        original = PngPair(self.root, 32, True, "v6", grade="B")
        self.write_pair(light, 65535 - truth)
        changed = PngPair(self.root, 32, True, "v6", grade="B")
        before, _, a = Patches([original], 32, 4, 42, True)[0]
        after, _, b = Patches([changed], 32, 4, 42, True)[0]
        torch.testing.assert_close(before, after)
        torch.testing.assert_close(a[:2], b[:2])
        self.assertFalse(torch.equal(a[2], b[2]))
        _, _, (_, _, other, zero, _) = PngPair(self.root, 32, False, "v6", grade="C").crop(0, 32, None)
        torch.testing.assert_close(zero, torch.zeros(1, 32, 32))
        torch.testing.assert_close(other, tone_thumbnail(65535 - truth))
        with self.assertRaisesRegex(ValueError, "grade"):
            PngPair(self.root, 32, True, "v6", grade="D")

    def test_regional_weights_and_all_thumbnails_follow_training_augmentation(self):
        y, x = np.mgrid[:128, :128]
        light = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
        truth = np.where(x[..., None] < 64, light, 255 - light)
        self.write_pair(light, truth)
        full = PngPair(self.root, 128, False, "v6", grade="B")
        _, _, (_, _, _, weights, _) = full.crop(0, 128, None)
        self.assertEqual(weights.shape, (1, 128, 128))
        self.assertEqual(weights.dtype, torch.float32)
        self.assertGreater(weights[0, :, :16].mean(), 0.9)
        self.assertLess(weights[0, :, -16:].mean(), 0.1)
        self.assertTrue(((weights > 0.05) & (weights < 0.95)).any())

        pair = PngPair(self.root, 32, True, "v6", grade="B")
        patches = Patches([pair], 32, 16, 9, True)
        orientations = set()
        for source, target, (frame, tone, reference, confidence, box) in (patches[i] for i in range(len(patches))):
            # R and G encode original frame coordinates, independent of the
            # training sampler and its rotation/reflection choices.
            ix, iy = (source[:2] * 255).round().long().numpy()
            np.testing.assert_allclose(target.numpy(), truth[iy, ix].transpose(2, 0, 1) / 255, atol=1e-7)
            np.testing.assert_allclose(confidence.numpy(), weights.numpy()[:, iy, ix], atol=1e-6)
            rgb = np.rint(frame.numpy()[:, ::2, ::2].transpose(1, 2, 0) * 255).astype(np.uint8)
            row, col = np.argwhere((rgb[..., 0] == ix[0, 0]) & (rgb[..., 1] == iy[0, 0]))[0]
            np.testing.assert_array_equal(rgb[row:row + 32, col:col + 32], light[iy, ix])
            torch.testing.assert_close(box, torch.tensor([col, row, col + 32, row + 32]) / 128)
            torch.testing.assert_close(tone, tone_thumbnail(rgb))
            torch.testing.assert_close(reference, tone_thumbnail(truth[rgb[..., 1], rgb[..., 0]]))
            orientations.add(tuple(rgb[0, 0, :2]))
        self.assertGreater(len(orientations), 1)

    def test_changed_star_color_and_width_keep_local_supervision(self):
        y, x = np.mgrid[:96, :96]
        radius2 = ((x - 48)**2 + (y - 48)**2)[..., None]
        light = 32 + np.exp(-radius2 / 5) * [210, 120, 50]
        truth = 32 + np.exp(-radius2 / 18) * [30, 110, 205]
        self.write_pair(light.astype(np.uint8), truth.astype(np.uint8))
        pair = PngPair(self.root, 96, False, "v6", grade="B")
        confidence = pair.crop(0, 96, None)[2][3]
        self.assertGreater(confidence[0, 40:56, 40:56].mean(), 0.9)

    def test_stratification_keeps_random_share_and_falls_back_on_empty_fields(self):
        coords = np.array([(0, x) for x in range(0, 80, 16)])
        sky, subject, stars = np.zeros((3, 16, 80), np.uint16)
        centers = np.zeros((16, 80), np.uint8)
        evidence = np.zeros((4, 20, 3), np.float32)
        rng = np.random.default_rng(44)
        uniform = CropSampler(coords, 16, (sky, subject, stars), centers, evidence)
        for i in range(100):
            self.assertEqual(uniform(i % 5, rng), i % 5)
        subject[:, :16] = 65535
        evidence[:, 4:8, 1] = 1
        sky[:, 32:48] = 65535
        centers[3::8, 51:64:8] = 255
        stars[:, 64:] = 65535  # a large halo is not a crowded field
        sample = CropSampler(coords, 16, (sky, subject, stars), centers, evidence)
        counts = np.bincount([sample(4, rng) for _ in range(5000)])
        np.testing.assert_allclose(counts / 5000, [0.35, 0.25, 0.20, 0.10, 0.10], atol=0.025)

    def test_validation_uses_uniform_grid_independent_of_epoch(self):
        y, x = np.mgrid[:96, :144]
        light = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
        self.write_pair(light, light)
        pair = PngPair(self.root, 32, False, "v6", grade="B")
        validation = Patches([pair], 32, 3, 22, False)
        first, last = validation[0], validation[2]
        self.assertLess(first[0][0].mean(), last[0][0].mean())
        validation.epoch = 20
        torch.testing.assert_close(first, validation[0])
        torch.testing.assert_close(last, validation[2])
