from fractions import Fraction as F
import unittest

from experiments.lookahead_reads import experiment


class LookaheadTests(unittest.TestCase):
    def test_equal_budget_reversal_is_exact(self):
        ans = experiment()
        self.assertEqual(ans["greedy"], F(3, 5))
        self.assertEqual(ans["optimal"], F(41, 50))
        self.assertEqual(ans["greedy_first_read"], "weak")
        self.assertIn(ans["optimal_first_read"], {"left", "right"})

    def test_exact_value_across_noise_grid(self):
        for i in range(10, 21):
            for j in range(10, 21):
                r, w = F(i, 20), F(j, 20)
                out = experiment(r, w)
                self.assertEqual(out["optimal"], max(w, r**2 + (1-r)**2))
                self.assertEqual(out["greedy"], w)
        self.assertEqual(experiment(reads=0)["optimal"], F(1, 2))
        self.assertEqual(experiment(reads=1)["optimal"], F(3, 5))
