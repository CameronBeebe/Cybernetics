# When the next best read is the wrong first read

A harness can spend exactly two reads. There is a weak summary predicting
the required binary action correctly 60% of the time, or two individual
snippets whose latent bits determine the action by parity. Each snippet
is 90% reliable about its own bit. Which should it read first?

The nuisance-free single-read comparison is unambiguous: the summary has
value .60; either snippet alone has value .50. Whichever snippet comes after
the summary also contributes nothing, because either individual bit is
independent of the pair (parity, noisy summary). Thus even dynamically
replanning the best *next* read stays at .60. Reading both snippets instead
reaches .9² + .1² = .82. The budget, evidence options, decision rule and task
prior are identical. This is an exact toy counterexample to **myopic** value
of information, not a result about an actual RLM.

With independent per-snippet errors and reliability r∈[.5,1], the two
snippets are preferable to a summary of reliability w≥.5 iff
r²+(1−r)²>w. For w=.60 the crossover is r=(1+√.20)/2, about .724. The exact
enumerator allows the second read to depend on the first observation. For
these symmetric fixtures it agrees with the analytic result across 121 (r,w)
pairs. It assumes calibrated observation channels and no retries or learning.

Reproduce with `python -m experiments.lookahead_reads` and
`python -m unittest discover -s tests -v`. Next falsifier on RLM-style tasks:
hold the leaf model and read budget fixed, then check whether a compositional
planner actually identifies complementary evidence on held-out traces where
a high-scoring summary otherwise wins. Include controls with no complementarity,
and where the summary is genuinely better. Do not equate exact toy values with
achieved model quality.
