"""Optimizer factory and legacy configuration smoke tests."""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class OptimizerTest(unittest.TestCase):
    def test_all_methods_update_parameters_and_restore_state(self):
        import torch
        from optimizers import create_optimizer, OPTIMIZER_NAMES
        for name in OPTIMIZER_NAMES:
            with self.subTest(optimizer=name):
                weight = torch.nn.Parameter(torch.tensor([2.0]))
                opt = create_optimizer(name, [weight], lr=.01, weight_decay=.0001)
                before = weight.detach().clone()
                opt.zero_grad()
                weight.square().sum().backward()
                opt.step()
                self.assertTrue(torch.isfinite(weight).all())
                self.assertFalse(torch.equal(before, weight.detach()))
                replacement = create_optimizer(name, [weight], lr=.01, weight_decay=.0001)
                replacement.load_state_dict(opt.state_dict())
                self.assertEqual(replacement.param_groups[0]["lr"], .01)
                if name == "amsgrad":
                    self.assertTrue(opt.param_groups[0]["amsgrad"])

class LegacyConfigTest(unittest.TestCase):
    def test_legacy_config(self):
        from optimizers import normalize_legacy_config
        old = {"lr": .001, "seed": 42}
        self.assertEqual(normalize_legacy_config(old),
                         {"lr": .001, "seed": 42, "optimizer": "adam", "weight_decay": 0.0})
        self.assertNotIn("optimizer", old)


if __name__ == "__main__":
    unittest.main()
