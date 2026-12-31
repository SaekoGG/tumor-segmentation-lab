import importlib.util
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch absent")
class TorchTest(unittest.TestCase):
    def test_shapes_and_legacy_weights(self):
        import torch
        from model import create_model
        x=torch.randn(1,1,64,64)
        for name in ("unet-lite","unet-wide"):
            model=create_model(name,dropout=.15).eval()
            with torch.no_grad():
                self.assertEqual(model(x).shape,x.shape)
        original=create_model("unet-lite",dropout=0.)
        updated=create_model("unet-lite",dropout=.15)
        updated.load_state_dict(original.state_dict())
if __name__=="__main__":
    unittest.main()
