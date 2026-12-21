import unittest
from argparse import SUPPRESS, ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from astrophotonet.train_config import add_training_arguments, resolve_training_args


class TrainingConfigTests(unittest.TestCase):
    def _resolve(self, text: str, *flags: str):
        with TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "train.toml"
            path.write_text(text, encoding="utf-8")
            parser = ArgumentParser(argument_default=SUPPRESS)
            add_training_arguments(parser)
            return resolve_training_args(parser.parse_args(["--config", str(path), *flags])), path.parent

    def test_cli_overrides_config_without_rebasing_cli_paths(self):
        args, base = self._resolve('train = ["pairs/A"]\nrun = "runs/A"\ntrain_only = true\nepochs = 12\nsteps = 7\n',
                                   "--epochs", "3", "--run", "cli/run")
        self.assertEqual(args.train, [base / "pairs/A"])
        self.assertEqual(args.run, Path("cli/run"))
        self.assertEqual((args.epochs, args.steps), (3, 7))

    def test_resume_file_is_relative_to_toml_and_lr_can_be_overridden(self):
        args, base = self._resolve('train = ["pairs/A"]\nrun = "out"\ntrain_only = true\nresume = "old/last.pt"\n',
                                   "--lr", "0.0001")
        self.assertEqual(args.resume, base / "old/last.pt")
        self.assertIsNone(args.width)
        self.assertTrue(args.override_lr)
        self.assertEqual(args.lr, 1e-4)

    def test_explicit_validation_mode_replaces_the_config_mode(self):
        required = 'train = ["pairs/A"]\nrun = "out"\n'
        args, _ = self._resolve(required + 'train_only = true\n', "--val", "pairs/B")
        self.assertFalse(args.train_only)
        self.assertEqual(args.val, [Path("pairs/B")])
        args, _ = self._resolve(required + 'val = ["pairs/B"]\n', "--train-only")
        self.assertTrue(args.train_only)
        self.assertIsNone(args.val)

    def test_mistyped_keys_values_and_conflicting_modes_are_rejected(self):
        required = 'train = ["pairs/A"]\nrun = "out"\ntrain_only = true\n'
        for extra, message in [('epohs = 3', "unknown training config key.*epohs"),
                               ('epochs = true', "epochs must be int"),
                               ('val = ["pairs/B"]', "choose exactly one validation mode"),
                               ('lr = nan', "learning rate must be finite")]:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                self._resolve(required + extra + '\n')
