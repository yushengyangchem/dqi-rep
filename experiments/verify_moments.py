"""Exhaustive estimator identities and bitset decoder regression checks."""

from collections import defaultdict
from math import comb, isclose, sqrt
from random import Random

from dqi import bp1, errors, joint_probabilities, scores, syndrome, transform
from moments import BP1Decoder, amplitudes_for, shifted_term


def shift_distribution(m, power):
    distribution = {0: 1.0}
    for _ in range(power):
        next_distribution = defaultdict(float)
        for shift, probability in distribution.items():
            next_distribution[shift] += probability / 2
            for j in range(m):
                next_distribution[shift ^ (1 << j)] += probability / (2 * m)
        distribution = next_distribution
    return distribution


def verify_identity(columns, n, rounds, ell, target, amplitudes=None):
    m = len(columns)
    decode = BP1Decoder(columns, n, rounds)
    for z in range(1 << n):
        assert decode(z) == bp1(columns, z, rounds)
    if amplitudes is None:
        amplitudes = amplitudes_for(m, ell)
    good = {y for y in errors(m, ell) if decode(syndrome(columns, y)) == y}
    probabilities = joint_probabilities(columns, n, target, good, amplitudes)
    acceptance = sum(probabilities)
    sampled_good = [y for y in good if amplitudes[y.bit_count()] != 0]
    objective = [s / m for s in scores(columns, n, target)]
    for power in (0, 1, 2, 4, 8):
        shifts = shift_distribution(m, power)
        first = second = 0.0
        for y in sampled_good:
            mass = amplitudes[y.bit_count()] ** 2
            z = syndrome(columns, y)
            for shift, probability in shifts.items():
                value, _ = shifted_term(
                    columns, decode, target, y, z, shift, amplitudes
                )
                first += mass * probability * value
                second += mass * probability * value * value
        exact = sum(p * q**power for p, q in zip(probabilities, objective))
        assert isclose(first, exact, abs_tol=1e-11), (first, exact)
        assert second <= acceptance + 1e-11, (second, acceptance)
    # The centered first-moment estimator draws a single nonzero unit shift.
    j = second = 0.0
    for y in sampled_good:
        z = syndrome(columns, y)
        mass = amplitudes[y.bit_count()] ** 2
        for i in range(m):
            value, _ = shifted_term(columns, decode, target, y, z, 1 << i, amplitudes)
            j += mass * value / (2 * m)
            second += mass * value * value / (4 * m)
    assert isclose(
        j, sum(p * (q - 0.5) for p, q in zip(probabilities, objective)), abs_tol=1e-11
    )
    assert second <= acceptance / 4 + 1e-11, (second, acceptance)


if __name__ == "__main__":
    rng = Random(723411)
    for a in [
        (3, 5, 1, 6, 2, 4),
        (3, 3, 0, 0, 2, 1),
        (3, 6, 5, 3, 6, 5),
        (7, 3, 5, 6, 1, 2),
    ]:
        for h in [a, transform(a, (0, 1)), transform(transform(a, (0, 1)), (1, 2))]:
            for target in [0, 63, rng.randrange(64)]:
                verify_identity(h, 3, 3, 2, target)
    # One shell has zero sampling probability and another has a negative amplitude.
    columns = (3, 5, 1, 6, 2, 4)
    signed_amplitudes = (1 / sqrt(2), 0, -1 / sqrt(2 * comb(len(columns), 2)))
    verify_identity(columns, 3, 3, 2, 37, signed_amplitudes)
    for n in (9, 32, 64, 128):
        columns = tuple(rng.randrange(1 << n) for _ in range(2 * n))
        decode = BP1Decoder(columns, n, 3)
        for _ in range(100):
            z = rng.randrange(1 << n)
            assert decode(z) == bp1(columns, z, 3)
    print("All exact moment, second-moment bound, coordinate and bitset checks passed.")
