import unittest

import torch

from sirlimax.v6.color import GRADE_SIZE, grade_rgb, rgb_to_oklab
from sirlimax.v6.scene import SceneEncoder


class SceneTests(unittest.TestCase):
    def test_fresh_scene_preserves_pixels_and_all_heads_can_learn(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(9)
            scene = SceneEncoder(4)
            film, routing, grade = scene(torch.rand(2, 3, 256, 256))
            rgb = torch.rand(2, 3, 16, 24)
        self.assertEqual(film.shape, (2, 80, 1, 1))
        self.assertEqual(routing.shape, (2, 3, 1, 1))
        self.assertEqual(grade.shape, (2, GRADE_SIZE))
        for delta in (film, routing, grade):
            self.assertEqual(delta.count_nonzero().item(), 0)
        rgb[..., 0] = 0
        rgb[..., 1] = 1
        rgb.requires_grad_()
        result = grade_rgb(rgb, grade)
        torch.testing.assert_close(result, rgb, rtol=0, atol=0)
        (result.sum() + film.sum() + routing.sum()).backward()
        self.assertTrue(torch.isfinite(rgb.grad).all())
        for head in (scene.film, scene.routing, scene.grade):
            grad = head.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertTrue((grad.abs().sum(1) > 0).all())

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
