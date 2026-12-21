import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from astrophotonet.data import Patches
from astrophotonet.decomposition import decompose
from astrophotonet.masks import load_masks
from astrophotonet.png_data import PngPair, png_field


class PngDataTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.path = self.root / "M27" / "RGB"
        self.path.mkdir(parents=True)

    def write_pair(self, light, truth):
        for name, image in (("light.png", light), ("truth.png", truth)):
            if image.ndim == 3 and image.shape[2] == 3:
                image = image[..., ::-1]
            self.assertTrue(cv2.imwrite(str(self.path / name), image))

    def test_field_groups_filter_folders_and_resolved_aliases(self):
        alias = self.root / "other-name"
        alias.symlink_to(self.path, target_is_directory=True)
        for path in (alias, self.root / " m27 ", self.root / "M27" / "sho", self.root / "m27" / "L"):
            self.assertEqual(png_field(path), "m27")
        self.assertEqual(png_field(self.root / "M78" / "Rgb"), "m78")

    def test_exact_patch_preserves_rgb_order_and_independent_bit_depths(self):
        light = np.full((8, 8, 3), [0, 12345, 65535], dtype=np.uint16)
        truth = np.full((8, 8, 3), [255, 127, 0], dtype=np.uint8)
        self.write_pair(light, truth)
        pair = PngPair(self.path, 8, False)
        self.assertFalse((self.path / "masks").exists())
        self.assertEqual(pair.field, "m27")
        source, target, valid = Patches([pair], 8, 4, 0, False)[0]
        torch.testing.assert_close(source, torch.tensor([0, 12345 / 65535, 1])[:, None, None].expand(3, 8, 8))
        torch.testing.assert_close(target, torch.tensor([1, 127 / 255, 0])[:, None, None].expand(3, 8, 8))
        torch.testing.assert_close(valid, torch.ones(1, 8, 8, dtype=torch.bool))

    def test_training_keeps_asymmetric_features_registered(self):
        light = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        self.write_pair(light, 255 - light)
        samples = Patches([PngPair(self.path, 8, True)], 8, 16, 42, True)
        corners = set()
        for index in range(len(samples)):
            source, target, _ = samples[index]
            torch.testing.assert_close(target, 1 - source)
            corners.add(source[0, 0, 0].item())
        self.assertGreater(len(corners), 1)

    def test_registration_edges_excluded_and_validation_is_repeatable(self):
        light = np.zeros((160, 240, 3), dtype=np.uint8)
        light[8:-8, 12:-12] = np.arange(12, 228, dtype=np.uint8)[None, :, None]
        self.write_pair(light, light)
        holdout = PngPair(self.path, 32, False)
        for pair in (PngPair(self.path, 32, True), holdout):
            for pos in range(len(pair.coords)):
                source, _, _ = pair.crop(pos, 32, None)
                self.assertTrue(source.min() > 0)
        validation = Patches([holdout], 32, 3, 0, False)
        first, last = validation[0][0], validation[2][0]
        self.assertLess(first.mean(), last.mean())
        validation.epoch = 10
        torch.testing.assert_close(validation[0][0], first)
        torch.testing.assert_close(validation[2][0], last)

    def test_expert_crops_follow_rgb_and_truth_through_augmentation(self):
        y, x = np.mgrid[:128, :160]
        cloud = np.exp(-((y - 80)**2 + (x - 59)**2) / 600)
        star = np.exp(-((y - 51)**2 + (x - 93)**2) / 6)
        signal = 0.08 + cloud[..., None] * [0.37, 0.1, 0.02] + star[..., None] * [0.65, 0.7, 0.6]
        light = np.rint(signal * 65535).astype(np.uint16)
        # Truth encodes coordinates, independently identifying each transformed pixel.
        truth = np.stack((y, x, x + y), axis=-1).astype(np.uint8)
        self.write_pair(light, truth)
        rgb = light.astype(np.float32) / 65535
        layers = decompose(rgb)
        for task, key in (("stars", "star_mask"), ("nebula", "nebula_mask"), ("sky", "sky_mask")):
            pair = PngPair(self.path, 48, True, task)
            samples = Patches([pair], 48, 12, 34, True)
            for index in range(len(samples)):
                source, target, valid = samples[index]
                iy, ix = (target[:2] * 255).round().long().numpy()
                np.testing.assert_allclose(source[:3].numpy(), rgb[iy, ix].transpose(2, 0, 1))
                np.testing.assert_allclose(source[3].numpy(), layers[key][iy, ix], atol=1 / 65535)
                self.assertTrue(valid.all())

    def test_sparse_stars_bias_training_but_not_validation(self):
        y, x = np.mgrid[:128, :160]
        star = 18 + 220 * np.exp(-((y - 55)**2 + (x - 92)**2) / 6)
        light = np.repeat(star[..., None], 3, axis=2).astype(np.uint8)
        self.write_pair(light, light)
        fit = PngPair(self.path, 24, True, "stars")
        holdout = PngPair(self.path, 24, False, "stars")
        np.testing.assert_array_equal(holdout.coords, PngPair(self.path, 24, False).coords)
        self.assertEqual(holdout.crop(0, 24, None)[0][3].max(), 0)
        for index in range(len(fit.coords)):
            self.assertGreater(fit.crop(index, 24, None)[0][3].max(), 0)
        again = PngPair(self.path, 24, True, "stars")
        np.testing.assert_array_equal(again.coords, fit.coords)

    def test_cache_ignores_truth_and_invalidates_same_size_source_replacement(self):
        light = np.full((96, 96, 3), 24, np.uint8)
        truth = light.copy()
        truth[47:50, 47:50] = 235
        self.write_pair(light, truth)
        path = self.path / "light.png"
        options = [cv2.IMWRITE_PNG_COMPRESSION, 0]
        self.assertTrue(cv2.imwrite(str(path), light, options))
        stamp = path.stat()
        with patch("astrophotonet.masks.decompose", wraps=decompose) as split:
            blank = PngPair(self.path, 96, True, "stars")
            self.assertEqual(blank.crop(0, 96, None)[0][3].max(), 0)
            self.assertTrue(cv2.imwrite(str(self.path / "truth.png"), light))
            changed = PngPair(self.path, 96, True, "stars")
            torch.testing.assert_close(blank.crop(0, 96, None)[0], changed.crop(0, 96, None)[0])
            self.assertEqual(split.call_count, 1)
            self.assertTrue(cv2.imwrite(str(path), truth, options))
            self.assertEqual(path.stat().st_size, stamp.st_size)
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            masks = load_masks(path)
            self.assertGreater(masks["stars"][48, 48], 32767)
            for task, mask in masks.items():
                cached = cv2.imread(str(self.path / "masks" / f"{task}.png"), cv2.IMREAD_UNCHANGED)
                self.assertEqual(cached.dtype, np.uint16)
                np.testing.assert_array_equal(cached, mask)
            self.assertEqual(split.call_count, 2)
            load_masks(path, refresh=True)
            self.assertEqual(split.call_count, 3)
            with patch("astrophotonet.masks.MASK_VERSION", "changed"):
                load_masks(path)
                self.assertEqual(split.call_count, 4)

    def test_corrupt_cache_recovers_and_other_png_does_not_replace_training_masks(self):
        light = np.full((64, 64, 3), 24, np.uint8)
        self.write_pair(light, light)
        path = self.path / "light.png"
        original = load_masks(path)
        sky = self.path / "masks" / "sky.png"
        self.assertTrue(cv2.imwrite(str(sky), np.zeros((64, 64), np.uint16)))
        restored = load_masks(path)
        np.testing.assert_array_equal(restored["sky"], original["sky"])
        other = self.path / "stars.png"
        light[31:34, 31:34] = 225
        self.assertTrue(cv2.imwrite(str(other), light))
        self.assertGreater(load_masks(other)["stars"].max(), 0)
        np.testing.assert_array_equal(cv2.imread(str(sky), cv2.IMREAD_UNCHANGED), original["sky"])

    def test_rejects_non_rgb_misaligned_and_undersized_pairs(self):
        rgb = np.zeros((8, 12, 3), dtype=np.uint8)
        gray = np.zeros((8, 12), dtype=np.uint16)
        rgba = np.zeros((8, 12, 4), dtype=np.uint8)
        for light, truth, patch, message in ((gray, rgb, 8, "light.png.*RGB"),
                                             (rgb, gray, 8, "truth.png.*RGB"),
                                             (rgb, rgba, 8, "truth.png.*RGB"),
                                             (rgb, rgb[:, :-1], 8, "shape"),
                                             (rgb, rgb, 16, "patch")):
            with self.subTest(message=message):
                self.write_pair(light, truth)
                with self.assertRaisesRegex(ValueError, message):
                    PngPair(self.path, patch, True)


if __name__ == "__main__":
    unittest.main()
