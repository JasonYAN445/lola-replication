"""Small, offline regression tests for the screening rule and simulation."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import conformal_gate as gate


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        self.val, self.test = gate.prepare(gate.demo_inputs())
        self.q = gate.threshold(gate.scores(self.val), 0.1)

    def test_finite_sample_rank(self):
        self.assertAlmostEqual(self.q, math.log(1.5))
        self.assertEqual(gate.threshold([0.01, 0.02], 0.1), math.inf)
        for a in (0, 1, -0.1):
            with self.assertRaises(ValueError):
                gate.threshold([0.01], a)

    def test_forecasts_determine_membership(self):
        keep, stats = gate.screen(self.test, self.q)
        self.assertEqual(keep.groupby(self.test.test_id).sum().tolist(), [3, 2, 1, 1])
        self.assertEqual(stats["coverage_test"], 0.75)
        self.assertEqual(stats["error_rate_among_skipped"], 0.5)
        d = gate.demo_inputs()
        d.loc[d.split == "test", "ctr"] = 0.02
        val, changed = gate.prepare(d)
        q = gate.threshold(gate.scores(val), 0.1)
        keep_after, new_stats = gate.screen(changed, q)
        self.assertEqual(q, self.q)
        self.assertTrue(keep.equals(keep_after))
        self.assertEqual(new_stats["coverage_test"], 1.0)

    def test_boundary_is_inclusive(self):
        keep, stats = gate.screen(self.test, self.test.gap.max())
        self.assertTrue(keep.all())
        self.assertIsNone(stats["error_rate_among_skipped"])

    def test_pruning_preserves_the_original_budget(self):
        d = self.test.copy()
        d["keep"] = d.idx == 0
        d["ctr"] = (d.idx == 0).astype(float)
        for mode in ("ucb", "lola"):
            clicks, off = gate.simulate(d, 10, mode, "keep", reps=2)
            self.assertEqual((clicks, off), (3.0, 0.0))
        with self.assertRaises(ValueError):
            gate.simulate(d.assign(keep=False), 10, "ucb", "keep")

    def test_all_arms_reproduce_ungated_policy(self):
        d = self.test.assign(keep=True)
        for mode in ("ucb", "lola"):
            reference = gate.simulate(d, 10, mode, seed=23)
            self.assertEqual(gate.simulate(d, 10, mode, "keep", seed=23), reference)

    def test_reject_mixed_split(self):
        d = gate.demo_inputs()
        d.loc[0, "split"] = "test"
        with self.assertRaises(ValueError):
            gate.prepare(d)


if __name__ == "__main__":
    unittest.main()
