import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from sirlimax.data import Patches
from sirlimax.png_data import PngPair, png_field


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
