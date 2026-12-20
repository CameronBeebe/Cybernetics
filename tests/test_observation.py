from fractions import Fraction as F
from itertools import product
import random
import unittest

from cybernetics.observation import garble, regulation
from experiments.task_relevant_sensor import NUISANCE_SENSOR, PRIOR, TASK_SENSOR, replay, utility


class ObservationTests(unittest.TestCase):
    def test_exact_value_and_relative_goal_reversal(self):
        for i in range(31):
            w = F(i, 30)
            a = regulation(PRIOR, utility(w), NUISANCE_SENSOR)
            b = regulation(PRIOR, utility(w), TASK_SENSOR)
            self.assertEqual(a["observed"], 1 - w / 2)
            self.assertEqual(b["observed"], F(1, 2) + w / 4)
            self.assertEqual(a["full"], b["full"])
        self.assertEqual(replay()["by_task_weight"]["2/3"]["task_sensor"], "2/3")
        high_mi, low_mi = replay()["mutual_information_bits"]
        self.assertGreater(high_mi, low_mi)
        self.assertEqual(replay()["by_task_weight"]["1"]["task_sensor"], "3/4")
        self.assertEqual(replay()["by_task_weight"]["1"]["nuisance_sensor"], "1/2")

    def test_solver_matches_brute_force_and_garbling_does_not_help(self):
        rng = random.Random(2021)
        for _ in range(120):
            counts = [rng.randint(1, 4) for _ in range(3)]
            p = tuple(F(x, sum(counts)) for x in counts)
            payoff = [[F(rng.randint(-4, 9), 7) for _ in range(3)] for _ in range(3)]
            channel = []
            for _ in range(3):
                counts = [rng.randint(0, 4) for _ in range(2)]
                s = sum(counts)
                channel.append(tuple(F(c, s) for c in counts) if s else (F(1), F(0)))
            result = regulation(p, payoff, channel)
            brute = max(sum(p[d] * channel[d][y] * payoff[d][policy[y]]
                            for d in range(3) for y in range(2)) for policy in product(range(3), repeat=2))
            self.assertEqual(result["observed"], brute)
            self.assertEqual(sum(result["regret_by_signal"]), result["regret"])
            noise = ((F(1, 3), F(2, 3)), (F(3, 4), F(1, 4)))
            coarsened = regulation(p, payoff, garble(channel, noise))["observed"]
            self.assertLessEqual(result["blind"], coarsened)
            self.assertLessEqual(coarsened, result["observed"])
            self.assertLessEqual(result["observed"], result["full"])

    def test_common_optimal_action_and_zero_mass(self):
        result = regulation((F(1, 2), F(1, 2), 0), [[2, 2], [4, 1], [1, 6]], [[1, 0]] * 3)
        self.assertEqual(result["policy"], (0, None))
        self.assertEqual(result["regret"], 0)

    def test_bad_channels_and_priors_fail(self):
        with self.assertRaises(ValueError):
            regulation([.7, .7], [[1], [2]], [[1], [1]])
        with self.assertRaises(ValueError):
            regulation([.5, .5], [[1], [2]], [[.9], [1]])
        with self.assertRaises(ValueError):
            garble([[1]], [[0, 1], [1, 0]])
