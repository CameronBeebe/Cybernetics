import unittest

from experiments.typed_harness import (
    Add, Choose, PROGRAM, Read, Receipt, SCHEMA, best_fixed_four, outcome, run, world,
)


class TypedHarnessTests(unittest.TestCase):
    def test_exact_paired_receipts_and_read_budget(self):
        for i in range(1024):
            archive = world(i)
            for budget in range(5):
                first = run(PROGRAM, SCHEMA, archive, budget, runtime="nested")
                second = run(PROGRAM, SCHEMA, archive, budget, runtime="flat")
                self.assertEqual(first, second)
                self.assertEqual(len(first.reads), budget)
                if budget == 4:
                    self.assertIs(first.answer, outcome(i))
                    self.assertEqual(first.reads, ("cue-a", "cue-b",
                                                  f"shard-{2*(i & 3)}", f"shard-{2*(i & 3)+1}"))
                else:
                    self.assertIsNone(first.answer)
                    self.assertEqual(first.outcome, "budget")
        self.assertEqual(best_fixed_four(), 832)

    def test_type_check_does_not_ignore_unchosen_branch(self):
        ill_typed = Choose(Read("cue-a"), Add(Read("cue-b"), Read("shard-0")), Read("shard-0"))

        class NoReads(dict):
            def get(self, key):
                self.fail_if_read()
            def fail_if_read(self):
                raise AssertionError("invalid program consumed a read")

        for runtime in ("nested", "flat"):
            with self.assertRaises(TypeError):
                run(ill_typed, SCHEMA, NoReads(), 4, runtime=runtime)

    def test_missing_and_invalid_reads_do_not_turn_into_zero(self):
        archive = world(0)
        del archive["shard-1"]
        for runtime in ("nested", "flat"):
            self.assertEqual(run(PROGRAM, SCHEMA, archive, 4, runtime=runtime),
                             Receipt("missing", None, ("cue-a", "cue-b", "shard-0", "shard-1")))
            self.assertIs(run(PROGRAM, SCHEMA, world(0), 4, runtime=runtime).answer, False)
            self.assertEqual(run(PROGRAM, SCHEMA, dict(archive, **{"shard-1": False}), 4, runtime=runtime),
                             Receipt("invalid", None, ("cue-a", "cue-b", "shard-0", "shard-1")))
