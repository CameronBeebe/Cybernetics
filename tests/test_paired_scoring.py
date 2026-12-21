from fractions import Fraction as F
import unittest

from experiments.paired_scoring import Result, compare, evaluate, fixture


class PairedScoringTests(unittest.TestCase):
    def test_exact_improvement_can_tie_or_lose_on_partial_credit(self):
        gold, (left, tie, reversal) = fixture()
        tied = compare(gold, left, tie)
        self.assertEqual(tied["left"]["graded"], F(3, 4))
        self.assertEqual(tied["delta_graded"], 0)
        self.assertEqual(tied["delta_exact"], F(3, 7))
        self.assertEqual(tied["right_only_exact"], 3)
        self.assertEqual(tied["left_only_exact"], 0)
        flipped = compare(gold, left, reversal)
        self.assertEqual(flipped["right"]["graded"], F(75, 112))
        self.assertLess(flipped["delta_graded"], 0)
        self.assertEqual(flipped["delta_exact"], F(3, 7))
        self.assertEqual(flipped["left"]["resources"], flipped["right"]["resources"])

    def test_missing_results_must_be_accounted_for(self):
        gold = {"good": 7, "failed": 9}
        left = {"good": Result(7)}
        with self.assertRaises(ValueError):
            evaluate(gold, left)
        left["failed"] = Result(None, "timeout", calls=3, input_tokens=100)
        r = evaluate(gold, left)
        self.assertEqual(r["graded"], F(1, 2))
        self.assertEqual(r["exact"], F(1, 2))
        self.assertEqual(r["mean_abs_error_answered"], 0)
        self.assertEqual(r["outcomes"]["timeout"], 1)
        self.assertEqual(r["resources"]["calls"], 3)
        with self.assertRaises(ValueError):
            Result(9, "budget")

    def test_rounded_numeric_mean_does_not_identify_exact_count(self):
        histograms = [
            {1: 54, 5: 1, 11: 4},
            {0: 40, 8: 1, 9: 1, 10: 1, 11: 16},
        ]
        for histogram, n_exact in zip(histograms, (0, 40)):
            distances = [d for d, n in histogram.items() for _ in range(n)]
            gold = dict.fromkeys(range(len(distances)), 50)
            r = evaluate(gold, {i: Result(50 + d) for i, d in enumerate(distances)})
            self.assertEqual(r["n"], 59)
            self.assertEqual(r["exact"], F(n_exact, 59))
            self.assertLessEqual(F("0.69325"), r["graded"])
            self.assertLess(r["graded"], F("0.69335"))
            self.assertEqual(f"{float((121 + 59*r['graded']) / 199):.2%}", "81.36%")
        self.assertGreater(F(41, 59), F("0.69335"))
