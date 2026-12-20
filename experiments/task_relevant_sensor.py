"""Exact two-sensor benchmark; run python -m experiments.task_relevant_sensor."""
from fractions import Fraction as F
import json
from math import log2

from cybernetics.observation import regulation

# (task bit, nuisance bit); one binary action and two binary-output sensors.
STATES = ((0, 0), (0, 1), (1, 0), (1, 1))
PRIOR = (F(1, 4),) * len(STATES)
NUISANCE_SENSOR = tuple(tuple(F(s == nuisance) for s in (0, 1)) for _, nuisance in STATES)
TASK_SENSOR = tuple(tuple(F(3, 4) if s == task else F(1, 4) for s in (0, 1)) for task, _ in STATES)


def utility(task_weight):
    return tuple(tuple(task_weight * (a == task) + (1 - task_weight) * (a == nuisance)
                       for a in (0, 1)) for task, nuisance in STATES)


def mutual_information(prior, sensor):
    marginal = tuple(sum(p * row[y] for p, row in zip(prior, sensor))
                     for y in range(len(sensor[0])))
    return sum(float(p * likelihood) * log2(likelihood / marginal[y])
               for p, row in zip(prior, sensor) if p
               for y, likelihood in enumerate(row) if likelihood)


def replay():
    out = {}
    for w in (F(0), F(1, 2), F(2, 3), F(1)):
        a = regulation(PRIOR, utility(w), NUISANCE_SENSOR)
        b = regulation(PRIOR, utility(w), TASK_SENSOR)
        out[str(w)] = {"blind": str(a["blind"]), "nuisance_sensor": str(a["observed"]),
                       "task_sensor": str(b["observed"]), "full": str(a["full"])}
    return {"mutual_information_bits": [mutual_information(PRIOR, s)
                                        for s in (NUISANCE_SENSOR, TASK_SENSOR)],
            "by_task_weight": out}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
