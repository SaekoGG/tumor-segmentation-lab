"""Loss value/gradient checks and backwards compatibility tests."""

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from losses import LOSS_DEFAULTS, LOSS_NAMES, normalize_loss_config, validate_loss_settings


class ConfigTest(unittest.TestCase):
    def test_legacy_defaults_and_validation(self):
        old = {"optimizer": "adamax"}
        cfg = normalize_loss_config(old)
        self.assertEqual(cfg, {**old, **LOSS_DEFAULTS})
        self.assertNotIn("loss", old)
        validate_loss_settings(cfg)
        for key, value in (("loss", "invalid"), ("tversky_alpha", .8),
                           ("focal_alpha", 0), ("focal_gamma", -1),
                           ("focal_tversky_exponent", float("nan"))):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    validate_loss_settings({**LOSS_DEFAULTS, key: value})


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class LossTest(unittest.TestCase):
    def test_all_losses_finite_and_differentiable(self):
        import torch
        from losses import create_loss
        for name in LOSS_NAMES:
            for target in (
                torch.tensor([[[[0., 1.], [1., 0.]]]]),
                torch.zeros(1, 1, 2, 2),
                torch.ones(1, 1, 2, 2),
            ):
                with self.subTest(loss=name, positives=target.sum().item()):
                    for magnitude in (1., 100.):
                        logits = torch.tensor([[[[magnitude, -magnitude],
                                                [magnitude, -magnitude]]]],
                                              requires_grad=True)
                        result = create_loss(loss=name)(logits, target)
                        self.assertEqual(result.ndim, 0)
                        self.assertTrue(torch.isfinite(result))
                        self.assertGreaterEqual(result.item(), 0)
                        result.backward()
                        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_correct_masks_have_lower_loss(self):
        import torch
        from losses import create_loss
        target = torch.tensor([[[[0., 1.], [1., 0.]]]])
        good, bad = (target*2-1)*12, -(target*2-1)*12
        for name in LOSS_NAMES:
            loss = create_loss(loss=name)
            self.assertLess(loss(good, target).item(), loss(bad, target).item(), name)

    def test_bce_dice_matches_original(self):
        import torch
        import torch.nn.functional as F
        from losses import create_loss
        torch.manual_seed(42)
        logits = torch.randn(2, 1, 5, 5)
        masks = (torch.rand_like(logits) > .5).float()
        probs = logits.float().sigmoid()
        inter = (probs*masks).sum((1,2,3))
        total = (probs+masks).sum((1,2,3))
        expected = F.binary_cross_entropy_with_logits(logits.float(), masks) + (
            1 - ((2*inter+1e-6)/(total+1e-6)).mean()
        )
        self.assertTrue(torch.equal(create_loss()(logits, masks), expected))

    def test_tversky_penalizes_fn_more_than_fp(self):
        import torch
        from losses import create_loss
        target = torch.tensor([[[[1., 1., 0., 0.]]]])
        false_negative = torch.tensor([[[[10., -10., -10., -10.]]]])
        false_positive = torch.tensor([[[[10., 10., 10., -10.]]]])
        tversky = create_loss(loss="tversky")
        self.assertGreater(tversky(false_negative, target).item(),
                           tversky(false_positive, target).item())

    def test_gamma_zero_is_alpha_weighted_bce(self):
        import torch
        import torch.nn.functional as F
        from losses import create_loss
        logits = torch.tensor([[[[1., -2.]]]])
        target = torch.tensor([[[[1., 0.]]]])
        expected = (F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                    * (.75*target + .25*(1-target))).mean()
        actual = create_loss(loss="focal", focal_gamma=0)(logits, target)
        self.assertTrue(torch.allclose(actual, expected))


if __name__ == "__main__":
    unittest.main()
