# Evidence that tells you where to look, not what to answer

There are two sources, one reliable for this task and one indistinguishable
from a fair guess. A separate cue is useless for predicting the target but
predicts which source deserves the next read. With two reads, compare the
strongest fixed pair with a controller allowed to adapt its second read.
Both can use the best prediction rule after their reads.

At source accuracy 82%, the best fixed pair and best source-first policy
are both exactly **66%**. A perfect cue gets **82%**, an 80%-reliable cue
gets **75.6%**, and a random cue ties the fixed policy. This is separate
from the [complementary-fragments fixture](lookahead_reads.md), where the
best fixed pair already achieves the optimum.

## Independent cue depth

Draw a uniform binary target Y and h independent uniform route bits. The
parity R of the route bits determines whether source 0 or 1 has accuracy s.
The other source is a fair bit independent of the target. Each cue reports
one route bit with independent probability q_i of accuracy. All cue and
source noise is independent conditional on the target and route bits.
Budget is h+1 distinct reads, out of h+2 available.

- If any cue is unread, the posterior over R based on the observed cues is
  fair. The two source bits are also independent fair bits when marginalized
  over Y (one noisy copy of the balanced Y and one independent bit), and by
  themselves supply no route evidence. Reading both sources then achieves
  1/2+(s−1/2)/2: if they agree choose the agreed bit, if not they tie.
- Reading every cue determines a best guess of R by parity. Its reliability
  is a = [1+∏(2q_i−1)]/2 for q_i≥1/2, by the parity of independent errors.
  Follow it to the most likely source and achieve 1/2+(s−1/2)a.
- No policy can read every cue and both sources. Until the last missing cue
  is read, the route is uninformative. If a source has already been read,
  later reading the final cue cannot change that source choice, and knowing
  that the source may be uninformative can never make it negatively reliable.
  Under adaptive order, branching on any incomplete cue set or source bits
  supplies no information about R; choosing which feasible read pattern to
  complete cannot improve its corresponding bound. This proves the
  cue-first optimum, not just its achievability.

With q_i=.80 the adaptive advantage over the fixed bound decays as
0.16 × .60^h: 9.6, 5.76, and 3.456 percentage points for one, two, and
three cues. Any completely uninformative cue removes the advantage.
That is an exact property of this parity fixture and its independent noise,
not a performance law for deeper language-model recursion.

Reproduce: `python -m experiments.routing_cue 80 80 80` and
`python -m unittest discover -s tests -v`. The finite oracle enumerates
worlds with integer weights and optimizes all adaptive branches; the
fixed control tries all subsets of the same size. The test grid checks all
51 one-cue integer percentages, selected deeper depths, and alternative
source accuracies.

## What this benchmark can identify

A flat typed adaptive router can obtain the same optimum as a recursive
implementation. If it does, the gain over the best fixed plan is a gain
from **adaptivity**, not recursion. Keep the recursive policy and a nonrecursive
policy that can store full read history under identical read, model-call and
token limits. Test recursion on reuse across tree shapes or deeper hierarchies,
and report measured control-flow costs separately. Do not weaken the flat
control to get a positive result.
