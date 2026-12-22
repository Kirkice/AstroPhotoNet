import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from astrophotonet.denoise import load_denoiser
from astrophotonet.v6.controls import Strengths
from astrophotonet.v7 import SceneISP, prepare, render


class WarmISPTests(unittest.TestCase):
    def field(self, color):
        y, x = np.mgrid[-50:51, -63:64]
        signal = np.exp(-(x*x + y*y) / 650)
        return ((18 + signal[..., None]*np.array(color)) / 255).astype(np.float32)

    def test_no_warm_cast_on_blue_or_neutral_fields(self):
        for color in ((0, 10, 50), (30, 30, 30)):
            rgb = self.field(color)
            maps, scene = prepare(rgb)
            out = render(maps, SceneISP()(scene)).detach().numpy()
            np.testing.assert_allclose(out[..., 0]-out[..., 2], rgb[..., 0]-rgb[..., 2], atol=1e-5)

    def test_emission_lift_and_sampled_optimization(self):
        rgb = self.field((55, 19, 17))
        maps, scene = prepare(rgb)
        isp = SceneISP()
        gains = isp(scene)
        out = render(maps, gains)
        self.assertGreater(out[50, 63, 0].item(), rgb[50, 63, 0] + .1)
        plain = render(maps, gains, Strengths(color=0))
        self.assertLess(plain[50, 63, 0].item(), out[50, 63, 0].item())
        sample = maps[::7, ::5].reshape(-1, maps.size(-1))
        pred = render(sample, gains)
        torch.testing.assert_close(pred, out[::7, ::5].reshape(-1, 3))
        target = torch.from_numpy(rgb[::7, ::5]).reshape(-1, 3)
        loss = (pred-target).abs().mean()
        loss.backward()
        torch.optim.SGD(isp.parameters(), lr=.1).step()
        self.assertLess((render(sample, isp(scene))-target).abs().mean().item(), loss.item())

    def adaptive(self, rgb, knobs=Strengths()):
        features, scene = prepare(rgb, adaptive=True)
        return render(features, SceneISP()(scene), knobs).detach().numpy()

    def test_mixed_emission_and_reflection_keep_distinct_colours(self):
        left = self.field((55, 19, 17))
        right = self.field((4, 10, 45))
        result = self.adaptive(np.hstack((left, right)))
        self.assertGreater(result[50, 63, 0], left[50, 63, 0] + .05)
        self.assertGreater(result[50, 190, 2], right[50, 63, 2])
        self.assertLess(result[50, 190, 0], result[50, 190, 2])

    def test_bright_nebula_and_warm_disk_do_not_blow_out(self):
        field = self.field((155, 79, 58))
        output = self.adaptive(field)
        self.assertLess(output.max(), .98)
        y, x = np.mgrid[-80:81, -120:121]
        disk = ((16 + np.exp(-(x*x/2400 + y*y/165))[..., None]*[110, 80, 60])/255).astype('f')
        result = self.adaptive(disk)
        self.assertLess(np.abs(result-disk).max(), .07)
        self.assertGreater(result[80, 120, 1], disk[80, 120, 1])

    def test_star_field_preserves_faint_peaks_and_star_colours(self):
        field = np.full((153, 193, 3), .07, np.float32)
        field[6::12, 6::12] += [.11, .16, .19]
        result = self.adaptive(field)
        np.testing.assert_allclose(result[6::12, 6::12], field[6::12, 6::12], atol=.01)

    def test_missing_head_cannot_silently_reset_to_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'partial.pt'
            torch.save(dict(task='v7', weights={}), path)
            with self.assertRaisesRegex(ValueError, 'ISP'):
                load_denoiser(path, 'cpu', 'v7')
