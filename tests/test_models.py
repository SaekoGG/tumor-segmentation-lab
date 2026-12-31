"""CPU shape, gradient, and checkpoint restoration smoke tests."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class ModelTest(unittest.TestCase):
    def test_native_architectures_forward_backward(self):
        import torch
        from model import create_model, MODEL_NAMES
        torch.set_num_threads(1)
        torch.manual_seed(42)
        for name in MODEL_NAMES:
            if name == "unet-resnet18":
                continue
            with self.subTest(model=name):
                model = create_model(name, dropout=.15)
                image = torch.randn(2, 1, 64, 64)
                logits = model(image)
                self.assertEqual(tuple(logits.shape), tuple(image.shape))
                self.assertTrue(torch.isfinite(logits).all())
                torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, torch.zeros_like(logits)
                ).backward()
                self.assertTrue(any(p.grad is not None for p in model.parameters()))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                model.eval()
                with torch.no_grad():
                    first = model(image)
                    second = model(image)
                    self.assertTrue(torch.allclose(first, second))
                    # Check another valid spatial size (including positional interpolation).
                    self.assertEqual(model(torch.randn(1, 1, 96, 96)).shape, (1, 1, 96, 96))

    def test_checkpoint_roundtrip(self):
        import torch
        from model import create_model
        from checkpoint import load_checkpoint, restore_model, atomic_save
        torch.set_num_threads(1)
        device = torch.device("cpu")
        image = torch.randn(1, 1, 64, 64)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"checkpoint.pt"
            for name in ("unet-lite", "unet-wide", "unet-plusplus", "attention-unet", "transunet"):
                with self.subTest(model=name):
                    original = create_model(name, dropout=.15).eval()
                    atomic_save({"model_name": name, "model_state_dict": original.state_dict(),
                                 "dropout": .15, "image_size": 64, "epoch": 1}, file)
                    restored = restore_model(load_checkpoint(file, device), device)
                    with torch.no_grad():
                        self.assertTrue(torch.allclose(original(image), restored(image)))
            # The original V1 schema omitted model_name and normalization.
            original = create_model("unet-lite").eval()
            atomic_save({"model_state_dict": original.state_dict(),
                         "base_channels": 16, "image_size": 64, "epoch": 1}, file)
            legacy = load_checkpoint(file, device)
            self.assertEqual(legacy["model_name"], "unet-lite")
            self.assertEqual(legacy["normalization"]["mode"], "unit")
            self.assertEqual(restore_model(legacy, device)(image).shape, image.shape)

    @unittest.skipUnless(importlib.util.find_spec("segmentation_models_pytorch"), "SMP is not installed")
    def test_resnet18_offline(self):
        import torch
        from model import create_model
        net = create_model("unet-resnet18", dropout=.15, pretrained=False).eval()
        with torch.no_grad():
            self.assertEqual(net(torch.randn(1, 1, 64, 64)).shape, (1,1,64,64))


if __name__ == "__main__":
    unittest.main()
