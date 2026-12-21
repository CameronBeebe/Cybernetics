"""Finite equal-read-budget control separating adaptation from good fixed plans."""
from fractions import Fraction
from functools import lru_cache, reduce
from itertools import combinations, product
from math import prod
from operator import xor
import argparse
import json


def parity(bits):
    return reduce(xor, bits, 0)


def solve(cue_accuracies=(80,), source_accuracy=82):
    """Values for fixed, source-first and adaptive reading, exact rational.

    Each integer accuracy is a percentage. Draw target Y independently of
    h fair hidden route bits R. The parity of R selects the reliable source.
    Observing each cue gives one noisy route bit. Read h+1 of h+2 entries.
    The finite oracle is small by design; the proof covers all depths.
    """
    cue_accuracies = tuple(cue_accuracies)
    h = len(cue_accuracies)
    if not 1 <= h <= 4 or any(type(q) is not int or not 50 <= q <= 100
                               for q in (*cue_accuracies, source_accuracy)):
        raise ValueError("use one to four cues and integer percent accuracies in [50,100]")
    names = tuple(f"cue{i}" for i in range(h)) + ("source0", "source1")
    worlds = []
    for y, *r in product((0, 1), repeat=h + 1):
        route = parity(r)
        for bits in product((0, 1), repeat=h + 2):
            weight = prod(q if b == v else 100 - q for q, b, v in zip(cue_accuracies, bits[:h], r))
            weight *= 50 * (source_accuracy if bits[h + route] == y else 100 - source_accuracy)
            if weight:
                worlds.append((y, bits, weight))
    denominator = sum(w for _, _, w in worlds)

    @lru_cache(None)
    def mass_by_target(support):
        values = [0, 0]
        for j in support:
            y, _, w = worlds[j]
            values[y] += w
        return max(values)

    def partition(support, read):
        sides = ([], [])
        for j in support:
            sides[worlds[j][1][read]].append(j)
        return tuple(tuple(side) for side in sides)

    @lru_cache(None)
    def adaptive(support, remaining, budget):
        if not budget or not support:
            return mass_by_target(support)
        return max(take(support, remaining, budget, read) for read in remaining)

    def take(support, remaining, budget, read):
        after = tuple(i for i in remaining if i != read)
        return sum(adaptive(side, after, budget - 1) for side in partition(support, read))

    def fixed(support, order):
        if not order:
            return mass_by_target(support)
        return sum(fixed(side, order[1:]) for side in partition(support, order[0]))

    support = tuple(range(len(worlds)))
    allowed = tuple(range(len(names)))
    budget = h + 1
    best, choice = max((take(support, allowed, budget, i), -i) for i in allowed)
    return {
        "reads": budget,
        "fixed": Fraction(max(fixed(support, order) for order in combinations(allowed, budget)), denominator),
        "source_first": Fraction(max(take(support, allowed, budget, i) for i in (h, h + 1)), denominator),
        "adaptive": Fraction(best, denominator),
        "adaptive_first": names[-choice],
    }


def formula(cue_accuracies, source_accuracy=82):
    """Closed-form value with any number of independent route cues."""
    gain = Fraction(source_accuracy, 100) - Fraction(1, 2)
    route_accuracy = (1 + prod(2 * Fraction(q, 100) - 1 for q in cue_accuracies)) / 2
    return Fraction(1, 2) + gain * route_accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accuracy", type=int, nargs="*", default=[80])
    q = parser.parse_args().accuracy
    print(json.dumps({key: str(value) for key, value in solve(q).items()}, indent=2))
