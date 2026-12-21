import unittest

import torch

from astrophotonet.v6.color import GRADE_SIZE, grade_rgb, rgb_to_oklab
from astrophotonet.v6.scene import SceneEncoder, SpatialFiLM


class SceneTests(unittest.TestCase):
    def test_fresh_scene_preserves_pixels_and_all_heads_can_learn(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(9)
            scene = SceneEncoder(4)
            spatial = SpatialFiLM(4)
            film, routing, grade, pyramid = scene(torch.rand(2, 3, 256, 256))
            fields = spatial(*pyramid)
            rgb = torch.rand(2, 3, 16, 24)
        self.assertEqual(film.shape, (2, 80, 1, 1))
        self.assertEqual(routing.shape, (2, 3, 1, 1))
        self.assertEqual(grade.shape, (2, GRADE_SIZE))
        self.assertEqual(pyramid[0].shape, (2, 128, 8, 8))
        self.assertEqual(fields[0].shape, (2, 48, 16, 16))
        self.assertEqual(fields[1].shape, (2, 32, 8, 8))
        for delta in (film, routing, grade, *fields):
            self.assertEqual(delta.count_nonzero().item(), 0)
        rgb[..., 0] = 0
        rgb[..., 1] = 1
        rgb.requires_grad_()
        result = grade_rgb(rgb, grade)
        torch.testing.assert_close(result, rgb, rtol=0, atol=0)
        local = spatial.sample(fields, None, 16, 24, film=film.split((24, 32, 24), 1))
        (result.sum() + routing.sum() + sum(t.sum() for t in local)).backward()
        self.assertTrue(torch.isfinite(rgb.grad).all())
        for head in (scene.film, scene.routing, scene.grade, spatial.quarter, spatial.eighth):
            grad = head.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue((grad.abs().flatten(1).sum(1) > 0).all())

    def test_batched_film_uses_each_box_and_each_feature_stride(self):
        def ramp(size):
            axis = (torch.arange(size) + 0.5) / size
            y, x = torch.meshgrid(axis, axis, indexing='ij')
            return torch.stack((x, y)).expand(2, -1, -1, -1)

        boxes = torch.tensor([[.125, .125, .625, .875], [.375, .25, .875, .75]])
        fields = torch.cat((ramp(16), -ramp(16)), 1), ramp(8)
        enc, mid, dec = SpatialFiLM.sample(fields, boxes, 32, 48)
        torch.testing.assert_close(dec, -enc)
        for stride, features in ((4, enc), (8, mid)):
            h, w = 32 // stride, 48 // stride
            x0, y0, x1, y1 = boxes[:, :, None, None].unbind(1)
            x = x0 + (x1 - x0) * (torch.arange(w) + .5) / w
            y = y0 + (y1 - y0) * (torch.arange(h)[:, None] + .5) / h
            torch.testing.assert_close(features[:, 0], x.expand(-1, h, w))
            torch.testing.assert_close(features[:, 1], y.expand(-1, h, w))

    def test_oklab_primaries_and_black_gradients(self):
        pixels = torch.cat((torch.eye(3), torch.zeros(3, 1)), dim=1)
        rgb = pixels[None, :, None].requires_grad_()
        lab = rgb_to_oklab(rgb)
        expected = torch.tensor([[0.627955, 0.866440, 0.452014, 0.],
                                 [0.224863, -0.233888, -0.032457, 0.],
                                 [0.125846, 0.179498, -0.311528, 0.]])
        torch.testing.assert_close(lab[0, :, 0], expected, atol=2e-6, rtol=0)
        lab.sum().backward()
        self.assertTrue(torch.isfinite(rgb.grad).all())

    def test_extreme_knot_spacings_are_monotone_and_preserve_neutrals(self):
        ramp = torch.linspace(0, 1, 4097).expand(3, 3, 1, -1)
        grade = torch.full((3, GRADE_SIZE), 20.)
        grade[0, :7] = -20
        grade[1, 7:15] = -20
        grade[2, :15:2] = -20
        result = grade_rgb(ramp, grade)
        self.assertTrue((result.diff(dim=-1) > 0).all())
        self.assertTrue(torch.equal(result[..., (0, -1)], ramp[..., (0, -1)]))
        self.assertTrue(torch.equal(result, result[:, :1].expand_as(result)))
        self.assertLess(result[0, 0, 0, 2048], 0.4)
        self.assertGreater(result[1, 0, 0, 2048], 0.6)

    def test_red_sector_rotates_and_saturates_without_changing_blue_or_lightness(self):
        rgb = torch.tensor([[0.65, 0.32], [0.35, 0.48], [0.32, 0.65]])[None, :, None]
        grade = torch.zeros(1, GRADE_SIZE)
        grade[0, 15] = 0.5
        grade[0, 21] = 0.6
        result = grade_rgb(rgb, grade)
        self.assertTrue(torch.equal(result[..., 1], rgb[..., 1]))
        light, a, b = rgb_to_oklab(rgb)[0, :, 0, 0]
        new_light, u, v = rgb_to_oklab(result)[0, :, 0, 0]
        torch.testing.assert_close(new_light, light, atol=2e-6, rtol=0)
        self.assertGreater(torch.atan2(v, u) - torch.atan2(b, a), 0.09)
        self.assertGreater(torch.hypot(u, v), 1.12 * torch.hypot(a, b))

    def test_saturated_stripes_stay_in_gamut_with_finite_gradients(self):
        rgb = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                            [1., 1., 1.], [0., 0., 0.]]).T[None, :, :, None].requires_grad_()
        grade = torch.zeros(1, GRADE_SIZE)
        grade[:, 15:] = 3
        grade.requires_grad_()
        result = grade_rgb(rgb, grade)
        self.assertTrue(((result >= 0) & (result <= 1)).all())
        self.assertTrue(torch.equal(result[:, :, -2:], rgb[:, :, -2:]))
        stripes = [grade_rgb(stripe, grade) for stripe in rgb.split(2, dim=2)]
        torch.testing.assert_close(torch.cat(stripes, 2), result)
        result.sum().backward()
        self.assertTrue(torch.isfinite(rgb.grad).all() and torch.isfinite(grade.grad).all())
