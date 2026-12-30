"""Synthetic fixtures only. Run: python -m unittest -v"""
import unittest
import numpy as np
from octa_metrics import compare, three_readers, per_eye_summary


class AgreementTests(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((15, 15), dtype=np.uint8)
        self.a[7, 2:13] = 1

    def test_identity(self):
        result = compare(self.a, 255 * self.a)
        self.assertEqual(result["Dice"], 100)
        self.assertEqual(result["clDice"], 100)

    def test_disjoint(self):
        result = compare(self.a, np.roll(self.a, 4, axis=0))
        self.assertEqual(result["Dice"], 0)
        self.assertEqual(result["clDice"], 0)

    def test_asymmetry(self):
        b = self.a.copy()
        b[7, 2] = 0
        self.assertAlmostEqual(compare(self.a, b)["Area_diff_pp"], 100/225)
        self.assertEqual(compare(b, self.a)["Second_only_px"], 1)

    def test_vote(self):
        b = np.roll(self.a, 3, axis=0)
        results = three_readers(self.a, self.a, b, self.a)
        self.assertEqual(results["model_vs_vote"]["Dice"], 100)
        self.assertEqual(len(results["reader_pairs"]), 3)
        self.assertIsNone(three_readers(self.a, self.a, b, np.roll(b, 3, axis=0))["model_vs_vote"])

    def test_reject(self):
        for bad in (self.a.T[:9], 0*self.a, self.a*0.5, self.a*2):
            with self.assertRaises(ValueError):
                compare(self.a, bad)

    def test_one_eye(self):
        other = np.roll(self.a, 4, axis=0)
        s = per_eye_summary(self.a, self.a, self.a, other)
        self.assertAlmostEqual(s["model_vs_readers"]["Dice"], 200/3)
        self.assertAlmostEqual(s["reader_pairs"]["clDice"], 100/3)
        self.assertAlmostEqual(s["model_minus_reader_mean_pp"], 0)

    def test_width(self):
        wide = self.a | np.roll(self.a, 1, axis=0) | np.roll(self.a, -1, axis=0)
        s = compare(wide, self.a)
        self.assertAlmostEqual(s["Dice"], 50)
        self.assertGreater(s["clDice"], s["Dice"])
        self.assertAlmostEqual(s["Area_diff_pp"], 100*22/225)

    def test_reader_order(self):
        b = self.a.copy()
        b[7, 2:5] = 0
        c = self.a.copy()
        c[7, 2:7] = 0
        x = per_eye_summary(self.a, self.a, b, c)
        y = per_eye_summary(self.a, b, c, self.a)
        for group in ("model_vs_readers", "reader_pairs"):
            for score in ("Dice", "clDice"):
                self.assertAlmostEqual(x[group][score], y[group][score])
        self.assertAlmostEqual(x["model_minus_reader_mean_pp"], 100*8/(3*225))


if __name__ == "__main__":
    unittest.main()
