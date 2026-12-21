"""Exact scoring on matched integer-answer tasks, without hosted inference."""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Result:
    answer: int | None
    outcome: str = "answered"
    reads: int = 0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self):
        if self.outcome not in {"answered", "timeout", "budget", "unparseable", "abstained"}:
            raise ValueError("unrecognized outcome")
        if self.outcome == "answered":
            if type(self.answer) is not int:
                raise ValueError("answered rows need an integer answer")
        elif self.answer is not None:
            raise ValueError("unanswered rows cannot claim an answer")
        counts = (self.reads, self.calls, self.input_tokens, self.output_tokens)
        if any(type(x) is not int or x < 0 for x in counts):
            raise ValueError("resource counts must be nonnegative integers")


def numeric_score(gold, answer):
    """Published distance rule for already extracted integer answers."""
    return Fraction() if answer is None else Fraction(3, 4) ** abs(gold - answer)


def evaluate(gold, results):
    """Score each enrolled task, including failures; do not silently intersect IDs."""
    if not gold or set(gold) != set(results):
        raise ValueError("require the same nonempty task IDs, including explicit failures")
    if any(type(x) is not int for x in gold.values()):
        raise ValueError("gold answers must be integers")
    n = len(gold)
    errors = [abs(result.answer - gold[key]) for key, result in results.items()
              if result.answer is not None]
    outcomes = {status: sum(x.outcome == status for x in results.values())
                for status in ("answered", "timeout", "budget", "unparseable", "abstained")}
    return {
        "n": n,
        "exact": Fraction(errors.count(0), n),
        "graded": sum((numeric_score(gold[k], result.answer) for k, result in results.items()),
                      Fraction()) / n,
        "mean_abs_error_answered": Fraction(sum(errors), len(errors)) if errors else None,
        "outcomes": outcomes,
        "resources": {name: sum(getattr(x, name) for x in results.values())
                      for name in ("reads", "calls", "input_tokens", "output_tokens")},
    }


def compare(gold, left, right):
    a, b = evaluate(gold, left), evaluate(gold, right)
    return {
        "left": a, "right": b,
        "delta_exact": b["exact"] - a["exact"],
        "delta_graded": b["graded"] - a["graded"],
        "right_only_exact": sum(right[k].answer == v and left[k].answer != v for k, v in gold.items()),
        "left_only_exact": sum(left[k].answer == v and right[k].answer != v for k, v in gold.items()),
    }


def fixture():
    gold = {i: 20 + i for i in range(7)}
    arms = [{i: Result(g + d, reads=2) for (i, g), d in zip(gold.items(), deltas)}
            for deltas in ((1,) * 7, (0,) * 3 + (2,) * 4, (0,) * 3 + (3,) * 4)]
    return gold, arms


def main():
    gold, arms = fixture()
    for name, result in zip(("all miss by one", "four miss by two", "four miss by three"), arms):
        r = evaluate(gold, result)
        print(f"{name:20} exact={float(r['exact']):.4%} graded={float(r['graded']):.4%}")


if __name__ == "__main__":
    main()
