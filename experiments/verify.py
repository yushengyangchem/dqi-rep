"""Check the mathematical transform and clean reversible network exhaustively."""

from math import comb, isclose, sqrt
from random import Random

from dqi import (
    bp1,
    errors,
    joint_probabilities,
    map_output,
    mean_excess,
    row_add,
    scores,
    shell_weights,
    syndrome,
    transform,
)
from reversible import apply_network, bp1_network, network_resources


def close(a, b):
    assert isclose(a, b, abs_tol=1e-11), (a, b)


def check_coordinates(columns, n, move_sequence, weights):
    m = len(columns)
    original = errors(m, len(weights) - 1)
    amplitudes = [w / sqrt(comb(m, k)) for k, w in enumerate(weights)]
    # A fixed tie rule works also when multiple low-weight errors collide.
    lookup = {}
    for y in original:
        lookup.setdefault(syndrome(columns, y), y)
    good = set(lookup.values())
    changed = columns
    for move in move_sequence:
        changed = transform(changed, move)
    for y in original:
        z = syndrome(columns, y)
        for move in move_sequence:
            z = row_add(z, *move)
        assert z == syndrome(changed, y)
    for v in range(1 << m):
        pa = joint_probabilities(columns, n, v, good, amplitudes)
        ph = joint_probabilities(changed, n, v, good, amplitudes)
        close(sum(pa), sum(amplitudes[y.bit_count()] ** 2 for y in good))
        sa, sh = scores(columns, n, v), scores(changed, n, v)
        for xp, prob in enumerate(ph):
            x = xp
            for move in reversed(move_sequence):
                x = map_output(x, *move)
            close(prob, pa[x])
            assert sa[x] == sh[xp]


def check_reversible(columns, n, rounds):
    m = len(columns)
    gates, qubits = bp1_network(columns, n, rounds)
    for y in range(1 << m):
        z = syndrome(columns, y)
        final = apply_network(gates, y)
        assert final == (y ^ bp1(columns, z, rounds)) | (z << m)
        assert final >> (m + n) == 0
        assert apply_network(reversed(gates), final) == y
    # Validate the closed gate count against the emitted gate list.
    degrees = [col.bit_count() for col in columns]
    e = sum(degrees)
    active = sum(d > 0 for d in degrees)
    cnot = (
        e + 2 * (rounds - 1) * (n + e) + 2 * rounds * degrees.count(1) + rounds * active
    )
    toffoli = 2 * rounds * sum(2 * d - 3 for d in degrees if d >= 2)
    assert network_resources(columns, n, rounds)[:3] == (cnot, toffoli, qubits)


def check_k4():
    columns = (3, 5, 1, 6, 2, 4)
    weights = shell_weights(6, 1)
    amplitudes = [w / sqrt(comb(6, k)) for k, w in enumerate(weights)]
    v = 63
    score = scores(columns, 3, v)
    distributions = []
    for move in [None, (0, 1)]:
        h = transform(columns, move)
        circuit, _ = bp1_network(h, 3, 1)
        good = {y for y in errors(6, 1) if apply_network(circuit, y) & 63 == 0}
        probs = joint_probabilities(columns, 3, v, good, amplitudes)
        # Apply gates independently, form the postselected physical register
        # and do the actual Hadamards before mapping output coordinates.
        from dqi import normalized_walsh

        state = [0.0] * 8
        for y in errors(6, 1):
            out = apply_network(circuit, y)
            if out & 63 == 0:
                state[out >> 6] += (-1) ** y.bit_count() * amplitudes[y.bit_count()]
        physical = [a * a for a in normalized_walsh(state)]
        for xp, p in enumerate(physical):
            close(p, probs[xp if move is None else map_output(xp, *move)])
        hit = sum(p for p, s in zip(probs, score) if s == max(score))
        # Check the target-averaged first moment by summing all target strings.
        average = 0
        for target in range(64):
            p = joint_probabilities(columns, 3, target, good, amplitudes)
            average += (
                sum(
                    p_i * (s / 6 - 0.5) for p_i, s in zip(p, scores(columns, 3, target))
                )
                / 64
            )
        close(average, mean_excess(good, amplitudes, 6, 1))
        close(sum(probs), 0.75)
        distributions.append((probs, hit))
    close(distributions[0][1], 0.3718431089239484)
    close(distributions[1][1], 0.4551764422572817)
    tv = sum(abs(a - b) for a, b in zip(distributions[0][0], distributions[1][0])) / 1.5
    close(tv, 0.3832766380870197)


if __name__ == "__main__":
    check_k4()
    rng = Random(20261208)
    for columns in [
        (3, 5, 1, 6, 2, 4),
        (3, 3, 0, 0, 2, 1),
        (3, 6, 5, 3, 6, 5),
        (7, 3, 5, 6, 1, 2),
    ]:
        check_coordinates(columns, 3, [(0, 1), (1, 2)], shell_weights(6, 2))
        for rounds in (1, 3):
            check_reversible(columns, 3, rounds)
            check_reversible(transform(columns, (0, 1)), 3, rounds)
    for _ in range(12):
        columns = tuple(rng.randrange(16) for _ in range(7))
        check_reversible(columns, 4, 3)
    print(
        "Passed K4 interference, target-average identity, non-involutory coordinate changes, "
        "rank-deficient and collision cases, and exhaustive clean-ancilla gate checks."
    )
