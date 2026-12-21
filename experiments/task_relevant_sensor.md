# Which bit lets the regulator act?

Two sensors emit one bit each. The first knows a nuisance bit perfectly.
The second guesses the bit that matters and gets it wrong one quarter of
the time. **Which would you give the regulator? Does the answer change
when the nuisance bit becomes part of the goal?**

This is a finite decision benchmark inspired by [Ashby's regulation game,
chapter 11](https://ashby.info/Ashby-Introduction-to-Cybernetics.pdf#page=108)
and [Blackwell's comparison of experiments](https://www.degruyterbrill.com/document/doi/10.1525/9780520411586-009/html).
The experiment does not estimate learning speed, feedback stability, or
an actual agent's performance.

## The exact result

There are four equally likely disturbances, pairs of independent fair bits
(task, nuisance). Choose binary action a. Reward is w if a matches the task
bit plus 1−w if it matches the nuisance bit; w is in [0,1].

| Task weight w | Blind regulator | Exact nuisance signal | Noisy task signal | Full observation |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1/2 | 1 | 1/2 | 1 |
| 1/2 | 1/2 | 3/4 | 5/8 | 3/4 |
| 2/3 | 1/2 | 2/3 | 2/3 | 5/6 |
| 1 | 1/2 | 1/2 | 3/4 | 1 |

The nuisance sensor carries 1 bit about the disturbance and yields
1−w/2 expected reward. The noisy task sensor carries 1−h₂(1/4) ≈ 0.1887
bits and yields 1/2+w/4. Both have the same two-output alphabet. The
ranking flips exactly at w=2/3. Neither sensor is a garbling of the other:
each is better for at least one goal. The result is not that noise helps,
but that information about the wrong variable cannot replace relevant evidence.

## What is proved

Let p(d) be the disturbance distribution, Q(y|d) the observation channel
and U(d,a) the payoff. A deterministic best response to each signal suffices:
randomization over actions is a convex combination and cannot exceed its
best term. The exact achievable value is

    V(Q) = sum_y max_a sum_d p(d) Q(y|d) U(d,a).

Ignoring the signal attains the best blind value; knowing d permits the
full-observation value. A garbled signal y' generated from y alone cannot
improve this optimum: with y available, the regulator can simulate the
garbling and reproduce the weaker policy. The calculation itself does
not assume a particular learner.

The gap from full observation decomposes into nonnegative terms:

    V(full) − V(Q)
      = sum_y min_a sum_d p(d) Q(y|d) [max_b U(d,b) − U(d,a)].

Thus the gap is zero exactly when, for every positive-mass signal, **some
action is optimal in all disturbances compatible with that signal**.
Ties are allowed and zero-mass signals impose no conditions. This gives
a testable criterion for an action-sufficient representation, not a
claim that the regulator must reconstruct the whole disturbance.

## Reproduce

From repository root, no dependencies or API keys:

    python -m experiments.task_relevant_sensor
    python -m unittest discover -s tests -v

The tests use rational arithmetic, an independent exhaustive policy
search on 120 seeded games, garbling tests, and a 31-point exact goal
sweep. Only the displayed mutual-information values use floating point.

For an agent-harness follow-up, hold the model, task trace and verification
budget fixed. Compare two equal-size context summaries: one selected for
general trace fidelity, one for whether the available actions differ under
the remaining plausible states. Test on unseen task templates and a
held-out shift in objectives, and count verified outcomes rather than
token overlap. The present benchmark proves an existence result; it does
not predict the size or direction of the effect in live agents.
