"""Exact late-question controls: compaction, query timing, and archive access."""
from fractions import Fraction
from itertools import combinations


FIELDS = 5
STATES = range(1 << FIELDS)
UNIFORM = (1, 1, 1, 1, 1)
NOMINAL = (9, 1, 1, 1, 1)
SHIFTED = (0, 1, 1, 1, 1)
BALANCED_TWO_BIT = (0, 3, 12, 31)


def distance_table(weights):
    """Distances indexed by the XOR of source and decoded record."""
    return tuple(sum(w for i, w in enumerate(weights) if delta & (1 << i))
                 for delta in STATES)


def closest(source, codebook, distances):
    """First nearest decoder vector; the codebook order fixes tie behavior."""
    return min(codebook, key=lambda answer: distances[source ^ answer])


def best_codebook(weights, bits):
    """Enumerate decoder codebooks modulo joint XOR translation."""
    if bits not in (1, 2):
        raise ValueError("the exhaustive fixture supports one or two retained bits")
    distances = distance_table(weights)
    best = None
    tested = 0
    for rest in combinations(range(1, len(STATES)), (1 << bits) - 1):
        book = (0,) + rest
        loss = sum(min(distances[source ^ answer] for answer in book) for source in STATES)
        if best is None or loss < best[0]:
            best = (loss, book)
        tested += 1
    loss, book = best
    return Fraction(1) - Fraction(loss, len(STATES) * sum(weights)), book, tested


def correct_by_field(codebook, encoder_weights):
    """Correct counts under a frozen encoder, one per potential late query."""
    distances = distance_table(encoder_weights)
    errors = [source ^ closest(source, codebook, distances) for source in STATES]
    return tuple(sum(not (error & (1 << i)) for error in errors) for i in range(FIELDS))


def query_accuracy(counts, query_weights):
    return Fraction(sum(c * w for c, w in zip(counts, query_weights)),
                    len(STATES) * sum(query_weights))


def early_query(source, field):
    # The query is known when encoding: retain just the answer.
    return (source >> field) & 1


def late_indexed_query(read, field):
    # The flat controller only receives the one explicitly budgeted read.
    return read(field)


def main():
    for bits in (1, 2):
        accuracy, book, tested = best_codebook(UNIFORM, bits)
        print(f"{bits} bit(s), best uniform accuracy={accuracy} ({float(accuracy):.2%}), "
              f"codebook={book}, books={tested}")
    _, nominal_book, _ = best_codebook(NOMINAL, 1)
    nominal = correct_by_field(nominal_book, NOMINAL)
    majority = correct_by_field((0, 31), UNIFORM)
    print("Frozen policy                    Nominal     Shifted")
    for label, counts in [("optimized for nominal", nominal), ("majority", majority)]:
        print(f"{label:30} {float(query_accuracy(counts, NOMINAL)):9.2%}"
              f" {float(query_accuracy(counts, SHIFTED)):9.2%}")
    counts = correct_by_field(BALANCED_TWO_BIT, UNIFORM)
    print(f"Deterministic two-bit balanced correct counts: {counts} out of 32 each")


if __name__ == "__main__":
    main()
