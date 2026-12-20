"""Exact two-read planning benchmark with complementary evidence."""
from fractions import Fraction as F
from functools import lru_cache
import json

STATES = ((0, 0), (0, 1), (1, 0), (1, 1))


def experiment(bit_accuracy=F(9, 10), weak_accuracy=F(3, 5), reads=2):
    if not F(1, 2) <= bit_accuracy <= 1 or not F(1, 2) <= weak_accuracy <= 1:
        raise ValueError("accuracies must lie in [1/2,1]")
    if not 0 <= reads <= 3:
        raise ValueError("allow zero to three distinct reads")
    # Each query is binary and conditionally independent given (left, right).
    sensors = {
        "weak": (weak_accuracy, tuple(a ^ b for a, b in STATES)),
        "left": (bit_accuracy, tuple(a for a, _ in STATES)),
        "right": (bit_accuracy, tuple(b for _, b in STATES)),
    }

    def branches(mass, sensor):
        q, truth = sensors[sensor]
        return tuple(tuple(m * (q if a == y else 1 - q) for m, a in zip(mass, truth)) for y in (0, 1))

    def stop(mass):
        return max(sum(m for m, (a, b) in zip(mass, STATES) if a ^ b == y) for y in (0, 1))

    @lru_cache(None)
    def solve(mass, remaining, depth, greedy=False):
        if not depth or not remaining or not any(mass):
            return stop(mass), None

        def value(name, steps):
            rest = tuple(q for q in remaining if q != name)
            return sum(solve(child, rest, steps, greedy)[0] for child in branches(mass, name))

        # Myopic mode re-plans after every read but only ranks by one-step value.
        best = max(remaining, key=lambda q: value(q, 0 if greedy else depth - 1))
        return value(best, depth - 1), best

    prior = (F(1, 4),) * len(STATES)
    menu = tuple(sensors)
    best, action = solve(prior, menu, reads)
    greedy, greedy_action = solve(prior, menu, reads, True)
    return {"optimal": best, "optimal_first_read": action,
            "greedy": greedy, "greedy_first_read": greedy_action}


if __name__ == "__main__":
    print(json.dumps({key: str(value) for key, value in experiment().items()}, indent=2))
