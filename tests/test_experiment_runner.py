"""Synthetic tests for run safeguards and multi-seed aggregation."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment_runner import history_state, same_validation, valid_name
from robustness_benchmark import summarize


class RunnerTest(unittest.TestCase):
    def test_history_completion_earliest_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/"best_model.pt").touch()
            history = run/"history.csv"
            history.write_text("epoch,val_dice\n1,0.5\n2,0.6\n3,0.6\n4,0.5\n")
            self.assertEqual(history_state(run, {"epochs_requested": 50, "patience": 2}), (True, 2))
            self.assertEqual(history_state(run, {"epochs_requested": 50, "patience": 3}), (False, 2))
            self.assertEqual(history_state(run, {"epochs_requested": 4, "patience": 0}), (True, 2))

    def test_split_fingerprint_and_run_names(self):
        data = {"split": "valid", "images": 429, "gt_fingerprint": "abc"}
        same_validation([data, data])
        with self.assertRaises(ValueError):
            same_validation([data, {**data, "gt_fingerprint": "xyz"}])
        with self.assertRaises(ValueError):
            same_validation([{**data, "split": "test"}])
        with self.assertRaises(ValueError):
            valid_name("../wrong")

    def test_robustness_summary(self):
        rows = [
            {"candidate": name, "seed": seed, "dice_mean": dice}
            for name, vals in (("a", [.8, .82, .81]), ("b", [.77, .79, .78]))
            for seed, dice in zip([42, 123, 2027], vals)
        ]
        rows_out = summarize(rows, [42, 123, 2027])
        self.assertEqual(rows_out[0]["candidate"], "a")
        self.assertAlmostEqual(rows_out[0]["dice_mean_mean"], .81)
        self.assertAlmostEqual(rows_out[0]["dice_mean_std"], .01)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], [42, 123, 2027])


if __name__ == "__main__":
    unittest.main()
