import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from torch import nn

from astrophotonet.data import prepare_pair
from astrophotonet.images import read_finished, write_finished
from astrophotonet.model import LEGACY_ARCHITECTURE, bounded_residual, predict_tiled
from astrophotonet.postprocess import coverage_feather, protect_compact_sources
from astrophotonet.training import _gradient_error, train


class PipelineTests(unittest.TestCase):
    def test_preparation_preserves_aligned_target_and_rejects_sky_leakage(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            yy, xx = np.indices((24, 32), dtype=np.float32)
            rgb = np.stack(((xx + 1) / 64, (yy + 1) / 35, (xx + yy + 1) / 62), axis=2)
            linear = rgb ** 2
            linear[0, 0] = np.nan
            fits.writeto(root / "source.fits", linear.transpose(2, 0, 1))
            write_finished(root / "target.png", rgb)
            for suffix, field in [("A", " M15 "), ("B", "m15")]:
                prepare_pair(root / "source.fits", root / "target.png", root / suffix, field, False, None)
            np.testing.assert_allclose(read_finished(root / "target.png"), rgb, rtol=0, atol=1 / 65535)
            np.testing.assert_allclose(np.load(root / "A/target.npy"), rgb, rtol=0, atol=1 / 65535)
            self.assertFalse(np.load(root / "A/valid.npy")[0, 0])
            args = Namespace(patch=8, epochs=1, steps=1, batch=1, width=4, val_patches=1, resume=None, train=[root / "A"], val=[root / "B"])
            with self.assertRaisesRegex(ValueError, "sky-field leakage"):
                train(args)

    def test_resume_restores_optimizer_and_epoch_and_accepts_legacy_weights(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            pattern = np.random.default_rng(17).random((24, 24, 3), dtype=np.float32)
            fits.writeto(root / "source.fits", pattern.transpose(2, 0, 1))
            write_finished(root / "target.png", pattern ** 0.8)
            prepare_pair(root / "source.fits", root / "target.png", root / "pair", "M15", False, None)

            def run(name, epochs, resume=None, lr=5e-4, override_lr=False):
                train(Namespace(patch=16, epochs=epochs, steps=1, batch=1, width=None if resume else 4,
                                val_patches=1, resume=resume, train=[root / "pair"], val=None, seed=44,
                                device="cpu", lr=lr, override_lr=override_lr, gradient_weight=0.2,
                                override_gradient_weight=False, run=root / name))
                return torch.load(root / name / "last.pt", weights_only=True)

            first = run("first", 1)
            continuous = run("continuous", 2)
            resumed = run("resumed", 1, root / "first/last.pt", lr=3e-4)
            self.assertEqual((resumed["epoch"], resumed["width"], resumed["metrics"]["lr"]), (2, 4, 5e-4))
            torch.testing.assert_close(resumed["weights"], continuous["weights"], rtol=0, atol=0)
            self.assertTrue(all(state["step"].item() == 2 for state in resumed["optimizer"]["state"].values()))
            override = run("override", 1, root / "first/last.pt", lr=1e-4, override_lr=True)
            self.assertEqual(override["metrics"]["lr"], 1e-4)
            self.assertTrue(all(state["step"].item() == 2 for state in override["optimizer"]["state"].values()))

            del first["optimizer"]
            del first["gradient_weight"]
            first["architecture"] = LEGACY_ARCHITECTURE
            torch.save(first, root / "legacy.pt")
            legacy = run("legacy_resume", 1, root / "legacy.pt", lr=1e-4, override_lr=True)
            self.assertEqual((legacy["epoch"], legacy["metrics"]["lr"]), (2, 1e-4))
            self.assertTrue(all(state["step"].item() == 1 for state in legacy["optimizer"]["state"].values()))
            self.assertEqual(legacy["architecture"], LEGACY_ARCHITECTURE)
            self.assertEqual(legacy["gradient_weight"], 0)
            self.assertFalse(torch.equal(legacy["weights"]["output.weight"], first["weights"]["output.weight"]))

    def test_bounded_residual_preserves_highlight_and_shadow_gradients(self):
        for base, delta in [(torch.linspace(0.87, 0.98, 64), 0.22), (torch.linspace(0.02, 0.13, 64), -0.22)]:
            torch.testing.assert_close(bounded_residual(base, torch.zeros_like(base)), base, rtol=0, atol=0)
            moved = bounded_residual(base, torch.full_like(base, delta))
            self.assertTrue(torch.all((moved > 0) & (moved < 1)))
            self.assertTrue(torch.all(torch.diff(moved) > 0))
        interior = torch.tensor([0.5])
        correction = torch.zeros_like(interior, requires_grad=True)
        bounded_residual(interior, correction).sum().backward()
        self.assertEqual(correction.grad.item(), 1.0)

    def test_gradient_loss_detects_flattened_tone_and_ignores_invalid_neighbors(self):
        ramp = torch.linspace(0.75, 0.97, 16)[None, None, None].expand(1, 3, 16, 16)
        valid = torch.ones((1, 1, 16, 16), dtype=torch.bool)
        flat = (ramp + 0.3).clamp(0, 1) - ramp
        flat_error, _ = _gradient_error(flat, valid)
        self.assertGreater(flat_error.item(), 0)
        offset_error, _ = _gradient_error(torch.full_like(ramp, 0.03), valid)
        self.assertEqual(offset_error.item(), 0)
        valid[..., 8:] = False
        discontinuity = torch.zeros_like(ramp).clone()
        discontinuity[..., 8:] = 0.7
        masked, _ = _gradient_error(discontinuity, valid)
        self.assertEqual(masked.item(), 0)

    def test_tiled_inference_matches_context_at_internal_and_image_edges(self):
        class Blur(nn.Module):
            def forward(self, x):
                return nn.functional.avg_pool2d(x[:, 3:6], 3, stride=1, padding=1)

        image = np.random.default_rng(44).random((37, 51, 6), dtype=np.float32)
        tile, halo = 32, 8
        padded = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
        tensor = torch.from_numpy(padded.transpose(2, 0, 1)[None])
        want = Blur()(tensor)[0, :, 1:-1, 1:-1].permute(1, 2, 0).numpy()
        got = predict_tiled(Blur(), image, torch.device("cpu"), tile, halo)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)

    def test_compact_source_protection_keeps_a_star_without_discarding_background_correction(self):
        y, x = np.indices((64, 64), dtype=np.float32)
        star = 0.55 * np.exp(-((x - 32) ** 2 + (y - 32) ** 2) / (2 * 1.5 ** 2))
        baseline = np.repeat((0.20 + star)[..., None], 3, axis=2)
        prediction = np.full_like(baseline, 0.10)
        protect_compact_sources(prediction, baseline, np.ones(star.shape, dtype=bool))
        # Restore most of the star's contrast without also raising its local background.
        self.assertTrue(np.all(prediction[32, 32] > 0.60))
        self.assertTrue(np.all(prediction[32, 32] < baseline[32, 32] - 0.05))
        np.testing.assert_allclose(prediction[8, 8], 0.10, atol=1e-6)

    def test_missing_edges_fade_inward_without_spreading_an_isolated_bad_pixel(self):
        valid = np.ones((40, 64), dtype=bool)
        valid[:3, :16] = False
        valid[20, 30] = False
        fade = coverage_feather(valid)
        self.assertEqual(float(fade[2, 8]), 0)
        self.assertEqual(float(fade[3, 8]), 0)
        self.assertTrue(0 < fade[5, 8] < 1)
        self.assertEqual(float(fade[7, 8]), 1)
        self.assertEqual(float(fade[0, 40]), 1)
        self.assertEqual(float(fade[20, 30]), 0)
        self.assertEqual(float(fade[20, 31]), 1)


if __name__ == "__main__":
    unittest.main()
