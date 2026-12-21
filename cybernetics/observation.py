"""One-step finite regulation with an imperfect sensor and exact rational scores."""
from fractions import Fraction


def _fraction(value):
    # Decimal inputs use their displayed value, not their binary approximation.
    return Fraction(str(value))


def _matrix(rows, width=None):
    rows = tuple(tuple(_fraction(item) for item in row) for row in rows)
    columns = len(rows[0]) if rows else 0
    if not columns or (width is not None and columns != width) or any(len(row) != columns for row in rows):
        raise ValueError("expected a nonempty rectangular matrix")
    return rows


def _distribution(values):
    if any(v < 0 for v in values) or sum(values) != 1:
        raise ValueError("probabilities must be nonnegative and sum to one")
    return values


def regulation(prior, utility, sensor):
    """Return blind, observed, full and regret values plus a best action per signal.

    prior[d] is P(disturbance=d); sensor[d][y] is P(signal=y | d);
    utility[d][a] is reward for action a (higher is better). The signal and
    disturbance indices are positional. Zero-mass signals receive action None.
    """
    prior = _distribution(tuple(map(_fraction, prior)))
    payoff = _matrix(utility)
    channel = tuple(_distribution(row) for row in _matrix(sensor))
    if len(payoff) != len(prior) or len(channel) != len(prior):
        raise ValueError("prior, payoff, and sensor must describe the same disturbances")
    actions = range(len(payoff[0]))
    best_in_state = tuple(map(max, payoff))
    blind_values = [sum(prior[d] * payoff[d][a] for d in range(len(prior))) for a in actions]
    full = sum(p * reward for p, reward in zip(prior, best_in_state))
    blind = max(blind_values)
    observed = Fraction(0)
    policy = []
    regret_by_signal = []
    for y in range(len(channel[0])):
        mass = [prior[d] * row[y] for d, row in enumerate(channel)]
        if not any(mass):
            policy.append(None)
            regret_by_signal.append(Fraction(0))
            continue
        scores = [sum(m * row[a] for m, row in zip(mass, payoff)) for a in actions]
        action = max(actions, key=scores.__getitem__)
        observed += scores[action]
        policy.append(action)
        regret_by_signal.append(sum(m * (v - row[action]) for m, v, row in zip(mass, best_in_state, payoff)))
    return {"blind": blind, "observed": observed, "full": full, "regret": full - observed,
            "policy": tuple(policy), "regret_by_signal": tuple(regret_by_signal)}


def garble(sensor, extra_noise):
    """Compose the disturbance-to-signal channel with a signal-to-new-signal channel."""
    channel = tuple(_distribution(row) for row in _matrix(sensor))
    noise = tuple(_distribution(row) for row in _matrix(extra_noise))
    if len(channel[0]) != len(noise):
        raise ValueError("garbling must have one row for each input signal")
    return tuple(tuple(sum(w * row[j] for w, row in zip(before, noise))
                       for j in range(len(noise[0]))) for before in channel)
