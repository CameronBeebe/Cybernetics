from fractions import Fraction as F
import unittest

from experiments.late_question import (
    BALANCED_TWO_BIT, FIELDS, NOMINAL, SHIFTED, STATES, UNIFORM,
    best_codebook, correct_by_field, early_query, late_indexed_query, query_accuracy,
)


class LateQuestionTests(unittest.TestCase):
    def test_exact_codebook_optima_and_baselines(self):
        one, one_book, one_count = best_codebook(UNIFORM, 1)
        two, two_book, two_count = best_codebook(UNIFORM, 2)
        self.assertEqual((one, one_count), (F(11, 16), 31))
        self.assertEqual((two, two_count), (F(31, 40), 4495))
        for accuracy, book in [(one, one_book), (two, two_book)]:
            self.assertEqual(query_accuracy(correct_by_field(book, UNIFORM), UNIFORM), accuracy)
        self.assertEqual(query_accuracy(correct_by_field((0, 1), UNIFORM), UNIFORM), F(3, 5))
        self.assertEqual(query_accuracy(correct_by_field((0, 1, 2, 3), UNIFORM), UNIFORM), F(7, 10))

    def test_nominal_optimum_collapses_on_reweighted_goal(self):
        accuracy, book, _ = best_codebook(NOMINAL, 1)
        frozen = correct_by_field(book, NOMINAL)
        self.assertEqual(accuracy, F(11, 13))
        self.assertEqual(query_accuracy(frozen, NOMINAL), accuracy)
        self.assertEqual(query_accuracy(frozen, SHIFTED), F(1, 2))
        self.assertEqual(correct_by_field((0, 31), UNIFORM), (22,) * FIELDS)

    def test_two_bit_deterministic_minimax_and_randomized_upper_control(self):
        optimal, book, _ = best_codebook(UNIFORM, 2)
        total_correct = optimal * len(STATES) * FIELDS
        # If every field exceeded 24, every integer count would be at least 25.
        self.assertLess(total_correct, 25 * FIELDS)
        self.assertEqual(correct_by_field(BALANCED_TWO_BIT, UNIFORM), (24,) * FIELDS)
        # Uniformly random cyclic coordinate shift equalizes an optimal book.
        counts = correct_by_field(book, UNIFORM)
        for field in range(FIELDS):
            good = sum(counts[(field + shift) % FIELDS] for shift in range(FIELDS))
            self.assertEqual(F(good, FIELDS * len(STATES)), optimal)

    def test_query_timing_and_budgeted_archive_controls(self):
        for state in STATES:
            originals = tuple((state // (1 << i)) % 2 for i in range(FIELDS))
            for field, expected in enumerate(originals):
                reads = []

                def read(index):
                    reads.append(index)
                    return originals[index]

                self.assertEqual(early_query(state, field), expected)
                self.assertEqual(late_indexed_query(read, field), expected)
                self.assertEqual(reads, [field])
