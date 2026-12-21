# Did the harness get more answers right, or get closer?

In the [OOLONG numerical scoring rule](https://arxiv.org/abs/2511.02817),
an extracted answer off by integer distance d earns (3/4)^d. Before
looking at the right column, predict which harness wins if exact counts
are the goal.

| Matched seven integer tasks | Exact accuracy | Graded score |
|---|---:|---:|
| All seven off by one | 0/7 | 75% |
| Three exact; four off by two | 3/7 | 75% |
| Three exact; four off by three | 3/7 | 66.9643% |

The tie follows from 3 + 4(3/4)^2 = 7(3/4); the reversal follows by
increasing those four errors by one. Neither metric is intrinsically
better: choose based on whether small errors are usable downstream.
This fixture evaluates already-extracted integers, not free-text
extraction or the full benchmark. Missing answers count as zero on both
primary metrics with explicit outcome reasons; the mean absolute error
among answered tasks is separate and may reflect different selection.

## What the published comparison identifies

[Recursive Agent Harnesses, Tables 1–3 and §§4–5](https://arxiv.org/html/2606.13643v1#S4)
reports 81.36 graded points on 199 items versus a published Codex
reference of 71.75. That is not +9.61 exact-accuracy points, and the
reference does not offer a paired and budget-matched depth ablation.
In the 4M context bucket, Table 3 gives GPT-5 66.7, below the 71.75
overall reference despite a prose claim to the contrary. There is no
matched 4M reference in the table.

The displayed category counts imply 121 exact non-numeric answers.
From the mean and counts alone, not the uncertainty intervals, the
overall exact count could be 121–161. For the 59 numeric tasks, scores
are positive and cannot average a rounded 69.33% if 41 are exact.
Both endpoints are possible under the rounding: 54 errors of one,
one of five and four of eleven give no numeric exact answers; 40 exact,
one each off by eight, nine and ten, and 16 off by eleven give 40.
Both reproduce the rounded mean and the 81.36 headline. These are
synthetic witnesses, not recovered experimental results.

## What to hold fixed in our comparison

Compare a genuinely adaptive flat worker queue against nested delegation.
Freeze task IDs, the shard corpus, worker model and tools, total token/read/call
budgets, concurrency cap and evaluator before testing. Include budget/timeout
rows rather than dropping failed tasks. Log realized depth, answer, scoring
receipt, answer coverage, aggregate calls/tokens/reads and latency, including
failed work. Report paired exact discordances and graded contrasts by task
family; defer statistical intervals until their independent grouping unit is
specified. As a deterministic negative control, leaf counts must sum to the
same result under either grouping given identical leaf receipts.

Reproduce: `python -m experiments.paired_scoring` and
`python -m unittest discover -s tests -v`. No model runs were made.
