import io
import unittest
from argparse import SUPPRESS, ArgumentParser
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from astrophotonet.denoise import train_png
from astrophotonet.images import write_finished
from astrophotonet.png_data import png_field
from astrophotonet.train_config import add_training_arguments, resolve_training_args
from astrophotonet.web import Dashboard


CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


def resolve(*flags):
    parser = ArgumentParser(argument_default=SUPPRESS)
    add_training_arguments(parser, png=True)
    return resolve_training_args(parser.parse_args(list(map(str, flags))))


class V5ConfigTests(unittest.TestCase):
    def test_presets_keep_validation_and_test_fields_unseen_across_stages(self):
        restore, style, joint = [resolve('--config', CONFIGS / f'v5_{stage}.toml')
                                 for stage in ('restore', 'style', 'joint')]
        self.assertIsNone(restore.init_from)
        self.assertEqual(style.init_from, restore.run / 'best.pt')
        self.assertEqual(joint.init_from, style.run / 'best.pt')
        self.assertEqual(len(restore.train), 7)
        self.assertEqual(list(map(png_field, restore.val)), ['m78'])
        self.assertEqual(len(style.train) + len(style.val), 24)
        self.assertEqual(set(joint.train), set(restore.train + style.train))
        self.assertEqual(set(joint.val), set(restore.val + style.val))
        self.assertEqual(set(joint.style_pairs), set(style.train + style.val))
        self.assertEqual(set(style.style_pairs), set(joint.style_pairs))
        self.assertFalse(restore.style_pairs)
        train = set(map(png_field, joint.train))
        val = set(map(png_field, joint.val))
        self.assertEqual(len(val), 2)
        self.assertFalse(train & val)
        self.assertFalse((train | val) & {'m45', 'lbn777'})

    def test_resume_supersedes_initialization_and_cli_paths_are_not_rebased(self):
        cfg = CONFIGS / 'v5_style.toml'
        args = resolve('--config', cfg, '--resume', 'another/last.pt', '--accumulate', '2')
        self.assertIsNone(args.init_from)
        self.assertEqual(args.resume, Path('another/last.pt'))
        self.assertEqual(args.accumulate, 2)
        args = resolve('--config', cfg, '--init-from', 'previous.pt', '--style-pairs')
        self.assertEqual(args.init_from, Path('previous.pt'))
        self.assertEqual(args.style_pairs, [])

    def test_joint_requires_explicit_labels_and_rejects_out_of_split_paths(self):
        flags = ('--task', 'v5', '--stage', 'joint', '--train', 'A', '--val', 'B', '--run', 'out')
        with self.assertRaisesRegex(ValueError, 'style_pairs'):
            resolve(*flags)
        with self.assertRaisesRegex(ValueError, 'style_pairs'):
            resolve(*flags, '--style-pairs', 'C')
        self.assertEqual(resolve(*flags, '--style-pairs').style_pairs, [])
        val = Path('B').resolve()
        self.assertEqual(resolve(*flags, '--style-pairs', val).style_pairs, [val])

    def test_invalid_v5_settings_do_not_silently_change_supervision(self):
        with TemporaryDirectory() as tmp:
            cfg = Path(tmp) / 'params.toml'
            for extra, message in [('stage="unknown"', 'stage'), ('accumulate=true', 'accumulate'),
                                   ('accumulate=0', 'accumulate'), ('style_pairs="A"', 'style_pairs'),
                                   ('init_from=""', 'init_from'), ('patch=24', 'patch')]:
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                    cfg.write_text('task="v5"\ntrain=["A"]\nval=["B"]\nrun="out"\n' + extra)
                    resolve('--config', cfg)
        with self.assertRaisesRegex(ValueError, 'RGB'):
            resolve('--task', 'v5', '--train', 'A/SHO', '--val', 'B/SHO', '--run', 'out')
        with self.assertRaisesRegex(ValueError, 'v5'):
            resolve('--task', 'joint', '--stage', 'style', '--train', 'A', '--val', 'B', '--run', 'out')

    def test_dashboard_resume_preserves_supervision_without_reloading_initializer(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        data = root / 'data'
        for key in ('A', 'B', 'C'):
            image = np.full((32, 32, 3), 0.25, dtype=np.float32)
            write_finished(data / key / 'light.png', image)
            write_finished(data / key / 'truth.png', image * 0.8)
        cfg = root / 'params.toml'
        settings = ('task="v5"\ntrain=["data/C", "data/A"]\nval=["data/B"]\ndevice="cpu"\n'
                    'width=4\npatch=32\nbatch=1\nsteps=1\nepochs=1\nval_patches=1\n')
        cfg.write_text(settings + 'stage="restore"\nrun="runs/restore"\n')
        with redirect_stdout(io.StringIO()):
            train_png(resolve('--config', cfg))
        cfg.write_text(settings + 'stage="joint"\nrun="runs/mixed"\ninit_from="runs/restore/best.pt"\n'
                       'style_pairs=["data/C","data/B"]\naccumulate=2\n')
        app = Dashboard(cfg, data, root / 'runs')
        self.addCleanup(app.shutdown)
        for resume in (False, True):
            if resume:
                (root / 'runs/restore/best.pt').unlink()
            app.start(dict(name='mixed', resume=resume, roles=app.roles, options=app.options))
            if process := app.process:
                process.wait(timeout=30)
            state = app.state('mixed')
            self.assertEqual(state['job']['status'], 'done', state['logs'])
        saved = torch.load(root / 'runs/mixed/last.pt', map_location='cpu', weights_only=True)
        self.assertEqual(saved['epoch'], 2)
        config = saved['settings']
        self.assertEqual(config['train'], [str(data / 'C'), str(data / 'A')])
        self.assertEqual(set(config['style_pairs']), {str(data / 'B'), str(data / 'C')})
        self.assertEqual((config['stage'], config['accumulate']), ('joint', 2))
        self.assertEqual(set(config['ancestor_train']), set(config['train']))

    def test_dashboard_preserves_validation_labels_and_limits_initializers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            image = np.full((32, 32, 3), 0.25, dtype=np.float32)
            for key in ('A', 'B 星云', 'C'):
                for kind in ('light', 'truth'):
                    write_finished(root / 'data' / key / f'{kind}.png', image)
            cfg = root / 'params.toml'
            cfg.write_text('task="v5"\nstage="joint"\ntrain=["data/A"]\nval=["data/B 星云"]\n'
                           'style_pairs=["data/B 星云"]\nrun="runs/v5-joint"\ninit_from="runs/previous/best.pt"\n'
                           'patch=32\naccumulate=3\n', encoding='utf-8')
            app = Dashboard(cfg, root / 'data', root / 'runs')
            self.addCleanup(app.shutdown)
            catalog = app.catalog()
            options = catalog['options']
            self.assertEqual(options['style_pairs'], ['B 星云'])
            self.assertEqual((options['stage'], options['accumulate']), ('joint', 3))
            self.assertEqual(options['init_from'], str(root / 'runs/previous/best.pt'))
            for invalid, message in [({'style_pairs': ['C']}, '伪标签'), ({'style_pairs': ['../A']}, '伪标签'),
                                     ({'init_from': str(cfg)}, '初始化'), ({'accumulate': False}, 'accumulate')]:
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, message):
                    app.start(dict(name='invalid', roles=catalog['roles'], options=options | invalid))
