"""Matched execution of a tiny typed evidence language: nested vs flat."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Literal

Kind = Literal["count", "decision"]


@dataclass(frozen=True)
class Read:
    key: str


@dataclass(frozen=True)
class Add:
    left: Expr
    right: Expr


@dataclass(frozen=True)
class AtLeast:
    count: Expr
    minimum: int


@dataclass(frozen=True)
class Choose:
    test: Expr
    if_true: Expr
    if_false: Expr


Expr = Read | Add | AtLeast | Choose


def check(expr: Expr, schema: dict[str, Kind]) -> Kind:
    if isinstance(expr, Read):
        try:
            kind = schema[expr.key]
        except KeyError:
            raise TypeError("unknown evidence key") from None
        if kind in ("count", "decision"):
            return kind
    elif isinstance(expr, Add):
        if check(expr.left, schema) == check(expr.right, schema) == "count":
            return "count"
    elif isinstance(expr, AtLeast):
        if type(expr.minimum) is int and expr.minimum >= 0 and check(expr.count, schema) == "count":
            return "decision"
    elif isinstance(expr, Choose):
        if check(expr.test, schema) == "decision":
            yes, no = check(expr.if_true, schema), check(expr.if_false, schema)
            if yes == no:
                return yes
    raise TypeError("invalid typed expression")


def nested(expr: Expr, read: Callable[[str], int | bool]):
    if isinstance(expr, Read):
        return read(expr.key)
    if isinstance(expr, Add):
        return nested(expr.left, read) + nested(expr.right, read)
    if isinstance(expr, AtLeast):
        return nested(expr.count, read) >= expr.minimum
    return nested(expr.if_true if nested(expr.test, read) else expr.if_false, read)


def lower(expr: Expr):
    """Compile the checked expression to straight instructions with jumps."""
    code = []

    def emit(node):
        if isinstance(node, Read):
            code.append(("read", node.key))
        elif isinstance(node, Add):
            emit(node.left)
            emit(node.right)
            code.append(("add", None))
        elif isinstance(node, AtLeast):
            emit(node.count)
            code.append(("minimum", node.minimum))
        else:
            emit(node.test)
            branch = len(code)
            code.append(None)
            emit(node.if_true)
            jump = len(code)
            code.append(None)
            code[branch] = ("unless", len(code))
            emit(node.if_false)
            code[jump] = ("jump", len(code))

    emit(expr)
    return code


def flat(code, read):
    """Iterative runtime. It can branch and store intermediate evidence."""
    values, pc = [], 0
    while pc < len(code):
        op, arg = code[pc]
        pc += 1
        if op == "read":
            values.append(read(arg))
        elif op == "add":
            right = values.pop()
            values.append(values.pop() + right)
        elif op == "minimum":
            values.append(values.pop() >= arg)
        elif op == "unless":
            if not values.pop():
                pc = arg
        elif op == "jump":
            pc = arg
        else:
            raise AssertionError(op)
    (answer,) = values
    return answer


@dataclass(frozen=True)
class Receipt:
    outcome: str
    answer: bool | int | None
    reads: tuple[str, ...]


class Unavailable(Exception):
    pass


def run(expr, schema, archive, budget, *, runtime):
    """Reject ill-typed programs before spending; never coerce missing evidence."""
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if runtime not in ("nested", "flat"):
        raise ValueError("unknown runtime")
    check(expr, schema)
    reads = []

    def read(key):
        if len(reads) == budget:
            raise Unavailable("budget")
        reads.append(key)
        value = archive.get(key)
        if value is None:
            raise Unavailable("missing")
        if schema[key] == "decision":
            valid = type(value) is bool
        else:
            valid = type(value) is int and value >= 0
        if not valid:
            raise Unavailable("invalid")
        return value

    try:
        answer = nested(expr, read) if runtime == "nested" else flat(lower(expr), read)
    except Unavailable as exc:
        return Receipt(str(exc), None, tuple(reads))
    return Receipt("answered", answer, tuple(reads))


KEYS = ("cue-a", "cue-b") + tuple(f"shard-{i}" for i in range(8))
SCHEMA = {k: "decision" if i < 2 else "count" for i, k in enumerate(KEYS)}


def shard(j):
    return AtLeast(Add(Read(KEYS[2 + 2*j]), Read(KEYS[3 + 2*j])), 1)


PROGRAM = Choose(Read("cue-a"),
                 Choose(Read("cue-b"), shard(3), shard(1)),
                 Choose(Read("cue-b"), shard(2), shard(0)))


def world(i):
    return {k: bool(i & (1 << j)) if j < 2 else int(bool(i & (1 << j)))
            for j, k in enumerate(KEYS)}


def outcome(i):
    route = i & 3
    return bool(i & (12 << (2*route)))


def best_fixed_four():
    """Oracle over every nonadaptive four-read subset and all 1,024 worlds."""
    best = 0
    for keys in combinations(range(len(KEYS)), 4):
        counts = [[0, 0] for _ in range(16)]
        for i in range(1024):
            observed = sum(((i >> key) & 1) << j for j, key in enumerate(keys))
            counts[observed][outcome(i)] += 1
        best = max(best, sum(max(pair) for pair in counts))
    return best


def main():
    for runtime in ("nested", "flat"):
        results = [run(PROGRAM, SCHEMA, world(i), 4, runtime=runtime) for i in range(1024)]
        print(f"{runtime}: {sum(r.answer is outcome(i) for i, r in enumerate(results))}/1024 exact, "
              f"{sum(len(r.reads) for r in results)} evidence reads")
    print(f"best fixed four: {best_fixed_four()}/1024 exact")


if __name__ == "__main__":
    main()
