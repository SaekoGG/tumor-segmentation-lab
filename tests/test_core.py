"""Tests for metrics, mask evaluation, and annotation audit."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import scores
from evaluate import evaluate
from audit_dataset import rectangular


class MetricsTest(unittest.TestCase):
    def test_metrics_and_empty_conventions(self):
        a = np.array([[1, 0], [1, 0]], dtype=bool)
        b = np.array([[1, 1], [0, 0]], dtype=bool)
        self.assertAlmostEqual(scores(a, b)["dice"], 0.5)
        self.assertAlmostEqual(scores(a, b)["iou"], 1/3)
        self.assertEqual(scores(a, a)["dice"], 1.0)
        self.assertEqual(scores(a, ~a)["dice"], 0.0)
        self.assertEqual(scores(a*0, a*0)["dice"], 1.0)
        self.assertIsNone(scores(a*0, a*0)["recall"])

    def test_rectangularity(self):
        self.assertTrue(rectangular([[0, 0, 4, 0, 4, 3, 0, 3]], [0, 0, 4, 3]))
        self.assertFalse(rectangular([[0, 0, 4, 0, 0, 3]], [0, 0, 4, 3]))

    def test_strict_evaluation_and_size_bands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g, p = root/"gt", root/"pred"
            g.mkdir()
            p.mkdir()
            gt = np.zeros((20, 20), np.uint8)
            gt[3, 5] = 255
            Image.fromarray(gt).save(g/"a.png")
            with self.assertRaises(ValueError):
                evaluate(p, g, "test-model")
            Image.fromarray(np.zeros_like(gt)).save(p/"a.png")
            result, _ = evaluate(p, g, "test-model", csv_path=root/"scores.csv", split="valid")
            self.assertEqual(result["dice_mean"], 0.0)
            self.assertEqual(result["missed_positive_images"], 1)
            self.assertEqual(result["empty_predictions_on_positive"], 1)
            self.assertEqual(result["annotation_area_bands"]["up_to_1_percent"]["images"], 1)
            self.assertTrue((root/"scores.json").exists())
            Image.fromarray(gt).save(p/"extra.png")
            with self.assertRaises(ValueError):
                evaluate(p, g, "test-model")


if __name__ == "__main__":
    unittest.main()
