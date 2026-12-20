# Which old decision will matter next?

Five independent fair bits record old decisions. A later question asks for
one of them. **Predict before reading the result:** Can a two-bit handoff
beat saving two exact decisions when you don't know which one will matter?
What changes if the first decision stops being relevant?

| Protocol | Uniform query accuracy | Retained summary | Raw archive | Post-query archive reads |
|---|---:|---:|---:|---:|
| Late query, copy one field | 60% | 1 bit | none | 0 |
| Late query, optimal one-bit encoding | 68.75% | 1 bit | none | 0 |
| Late query, copy two fields | 70% | 2 bits | none | 0 |
| Late query, optimal two-bit encoding | 77.5% | 2 bits | none | 0 |
| Early query, retain its answer | 100% | 1 bit | none | 0 |
| Late query, flat indexed reader | 100% | none | 5 bits | 1 indexed bit |

The archive arm gets extra storage and a read. It does **not** show a win
at matched memory. It shows why raw evidence access must be held fixed
when comparing a flat policy with recursive model calls. All rows are
exact finite oracles with **zero** model calls, not model benchmarks.

## Change the goal without changing the records

Under query weights `(9,1,1,1,1)`, the optimal one-bit policy stores the
first field and scores 11/13 (84.62%). Freeze that policy, then query the
other four fields uniformly: it falls to 50%. Majority gets 68.75%
on every field and therefore on both query mixes. It maximizes worst-field
accuracy at one bit: the worst field cannot exceed the uniform mean,
and majority attains that mean on every field. The new query mix must
be independent of the recorded values.

With two bits, **77.5% is the best uniform mean, but 75% is the best
deterministic worst-field accuracy**. An optimal mean has at most 124
correct input–field pairs out of 160. To exceed 75% on all five fields,
a deterministic policy needs at least 25 correct out of 32 on each,
or 125 total. The codebook `(0,3,12,31)` gets exactly 24 on each
field with first-nearest tie breaking. If both sides have a free shared
random seed, a uniformly random cyclic shift of any mean-optimal policy
balances the five fields *in expectation* and raises the minimax value
to 77.5%. That is a different resource assumption and presumes the query
does not adapt to the seed.

## Why these are exact

Each possible handoff message has one decoder answer per query, so it
defines a full five-bit guess vector. For an input the encoder should
choose the vector of minimum query-weighted Hamming loss. Under uniform
input, XOR-translating all vectors doesn't change expected loss, so
one vector can be fixed to zero. The solver tries all 31 remaining pairs
and all 4,495 four-vector books containing zero. An optimal two-bit
witness is `(0,7,25,30)` (field 1 is the least significant bit).

For two possible messages, coordinates on which the guesses agree have
constant expected loss equal to half their query weight. In the varying
coordinates the gain over chance is half the expected magnitude of a sum
of independently signed weights. Adding another independent signed weight
cannot reduce that magnitude in expectation, by convexity. Thus antipodal
guesses are optimal, with weighted majority deciding between them. Under
equal weights a field changes the prediction only when the other four tie,
probability 6/16; this gives `1/2 + (6/16)/2 = 11/16` correctness.
Under the nominal weights 9 exceeds the remaining total 4, so weighted
majority copies field 1.

Reproduce: `python -m experiments.late_question` and
`python -m unittest discover -s tests -v`.

## What to compare in a real harness

Include a genuine flat policy with the same archive, tool access, model
and aggregate call/token limits as the recursive policy. Track archive
bytes, bytes exposed after the query, reads, calls, and tokens separately.
The oracle is already perfect on deterministic keys, so a recursion test
needs semantic selection or compositional work, not a crippled index.
Test previously unseen tasks, reset state at handoff, and measure leakage
through the harness's retained transcript separately. The [RLM paper's
no-subcall ablation](https://arxiv.org/html/2512.24601v2#S3.SS2) is the
relevant distinction; this fixture does not replicate those model results.
The mathematical analogue is one-way [INDEX](https://timroughgarden.org/w15/l/l2.pdf).
