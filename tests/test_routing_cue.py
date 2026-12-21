from fractions import Fraction as F
import unittest

from experiments.routing_cue import formula, solve


class RoutingCueTests(unittest.TestCase):
    def test_one_cue_matches_the_complete_integer_percent_grid(self):
        for q in range(50, 101):
            result = solve((q,))
            self.assertEqual(result["fixed"], F(33, 50))
            self.assertEqual(result["source_first"], F(33, 50))
            self.assertEqual(result["adaptive"], F(1, 2) + F(8, 25) * F(q, 100))
        self.assertEqual(solve((80,))["adaptive"], F(189, 250))
        self.assertEqual(solve((100,))["adaptive"], F(41, 50))

    def test_independent_route_noise_compounds_with_depth(self):
        for cues in [(80, 80), (80, 80, 80), (50, 90, 100), (95, 70), (100, 100, 100, 100)]:
            result = solve(cues)
            self.assertEqual(result["reads"], len(cues) + 1)
            self.assertEqual(result["adaptive"], formula(cues))
            self.assertEqual(result["fixed"], F(33, 50))
            self.assertEqual(result["source_first"], F(33, 50))
        self.assertEqual(solve((80, 80))["adaptive"], F(897, 1250))
        self.assertEqual(solve((80, 80, 80))["adaptive"], F(4341, 6250))

    def test_differing_source_strength_preserves_the_structure(self):
        for strength in (50, 67, 100):
            result = solve((80, 90), strength)
            self.assertEqual(result["adaptive"], formula((80, 90), strength))
            self.assertEqual(result["fixed"], (F(1, 2) + F(strength, 100)) / 2)
