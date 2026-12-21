# What does recursion buy once the controller is typed?

Two cue bits route the reader to one of four shards. Each shard has two
binary evidence counts; the question is whether at least one is positive
in the selected shard. The other shards are distractors. All ten fields
are independent fair bits. Use the same typed recipe, archive, primitive
read, and budget in two runtimes:

- Nested evaluation of typed reads, branches, addition, and a count threshold.
- Flat iteration over the compiled instructions, with jumps, a value stack,
  and access to the same evidence. It is adaptive, not a fixed read list.

Across all 1,024 worlds, both get **1,024/1,024 exact** at four reads, with
identical ordered receipts. The best **nonadaptive** four-read subset
achieves **832/1,024 (81.25%)** using the Bayes-optimal decoder: exhaust
all 210 subsets and choose the more frequent answer for each observation
pattern. One optimum reads both cues and the two counts from one shard.
Sometimes the cues point elsewhere; the decoder cannot read that shard
and must guess. The advantage over a fixed list is not a recursion effect.

## Guarantee and its boundary

For each well-typed expression, the nested interpreter and the lowered
instruction sequence offer the same primitive reads in the same order.
Induct on expressions: Read performs one identical operation, Add
concatenates its children's traces left to right, AtLeast adds no reads,
and Choose evaluates the same test and only the same chosen branch. A
failed read or a cap therefore aborts both at the same prefix; tests
verify all five caps (0–4) on every world. A real zero is a value; a
missing or wrongly typed leaf is not zero. Both runtimes reject a type
error even in an unchosen branch before any reads. This is a guarantee
about this bounded expression language, not equivalence for arbitrary
interactive model-generated programs or costs. The flat runtime's
compiler can itself walk a tree; the experiment removes nested calls
at execution, not hierarchical representation.

The [λ-RLM paper](https://arxiv.org/abs/2603.20105) uses typed functional
combinators and bounded neural leaves. This is not a replication or a
claim that typing improves live model scores. It is a runnable negative
control: once a recipe is fixed, nested execution alone need not add
capability. For the next empirical comparison, vary how the model
*constructs or revises* the recipe, or what evidence is exposed by
local intermediate state. Give the flat arm the same schema, leaf model
and aggregate reads/calls/tokens; freeze task-family splits before tuning.
Use candidate exposure, recognition conditional on exposure, exact
answers and resource receipts. Do not compare typed nested execution
only to an untyped or nonadaptive flat policy and attribute the result
to nesting.

Run `python -m experiments.typed_harness` and
`python -m unittest discover -s tests -v`. No hosted inference.
