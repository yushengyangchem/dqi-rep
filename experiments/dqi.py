"""Small exact binary DQI experiments with explicit syndrome coordinates.

Column masks store check indices, error masks store clause indices.
Bit 0 corresponds to the first coordinate in each space.
"""

from functools import cache
from itertools import combinations
from math import comb, sqrt


def syndrome(columns, error):
    value = 0
    while error:
        bit = error & -error
        value ^= columns[bit.bit_length() - 1]
        error ^= bit
    return value


def row_add(value, target, source):
    """Apply U = I + e_target e_source^T to a syndrome."""
    return value ^ (((value >> source) & 1) << target)


def map_output(value, target, source):
    """Apply U^T to an output coordinate."""
    return row_add(value, source, target)


def transform(columns, move):
    if move is None:
        return columns
    return tuple(row_add(col, *move) for col in columns)


def rank(columns):
    pivots = {}
    for col in columns:
        while col:
            pivot = col.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = col
                break
            col ^= pivots[pivot]
    return len(pivots)


def errors(m, ell):
    return [
        sum(1 << i for i in positions)
        for k in range(ell + 1)
        for positions in combinations(range(m), k)
    ]


@cache
def shell_weights(m, ell):
    """Perron vector of the binary DQI tridiagonal matrix."""
    if not 0 <= ell <= m:
        raise ValueError("ell must be between zero and m")
    if ell == 0:
        return (1.0,)
    if ell == 1:
        return (1 / sqrt(2), 1 / sqrt(2))
    if ell == 2:
        eigenvalue = sqrt(3 * m - 2)
        return (sqrt(m / 2) / eigenvalue, 1 / sqrt(2), sqrt(m - 1) / eigenvalue)
    coupling = [sqrt((k + 1) * (m - k)) for k in range(ell)]
    shift = 2 * max(coupling)
    weights = [1 / sqrt(ell + 1)] * (ell + 1)
    # A positive diagonal shift removes the sign oscillation of power iteration.
    for _ in range(20000):
        updated = [shift * w for w in weights]
        for k, value in enumerate(coupling):
            updated[k] += value * weights[k + 1]
            updated[k + 1] += value * weights[k]
        norm = sqrt(sum(w * w for w in updated))
        updated = [w / norm for w in updated]
        if max(abs(a - b) for a, b in zip(weights, updated)) < 1e-13:
            return tuple(updated)
        weights = updated
    raise RuntimeError("Shell-weight power iteration did not converge")


def bp1(columns, z, rounds):
    """Syndrome-only simultaneous bit flipping with an all-neighbors rule."""
    estimate = 0
    residual = z
    for _ in range(rounds):
        flip = sum(
            1 << j for j, col in enumerate(columns) if col and residual & col == col
        )
        estimate ^= flip
        residual ^= syndrome(columns, flip)
    return estimate


def min_sum(columns, n, z, rounds, prior=4, clip=32):
    """Integer, saturated flooding min-sum with a fixed positive prior."""
    neighbors = [
        [j for j, col in enumerate(columns) if col & (1 << i)] for i in range(n)
    ]
    checks = [[i for i in range(n) if col & (1 << i)] for col in columns]
    vm = {(i, j): prior for i, js in enumerate(neighbors) for j in js}
    cm = {}
    for _ in range(rounds):
        for i, js in enumerate(neighbors):
            for j in js:
                rest = [vm[i, k] for k in js if k != j]
                negative = ((z >> i) & 1) ^ (sum(t < 0 for t in rest) % 2)
                magnitude = min((abs(t) for t in rest), default=clip)
                cm[i, j] = -magnitude if negative else magnitude
        for j, ids in enumerate(checks):
            total = prior + sum(cm[i, j] for i in ids)
            for i in ids:
                vm[i, j] = max(-clip, min(clip, total - cm[i, j]))
    return sum(
        1 << j for j, ids in enumerate(checks) if prior + sum(cm[i, j] for i in ids) < 0
    )


def success_set(columns, error_list, decode):
    by_syndrome = {}
    good = set()
    for error in error_list:
        z = syndrome(columns, error)
        if z not in by_syndrome:
            by_syndrome[z] = decode(z)
        if by_syndrome[z] == error:
            good.add(error)
    return good


def normalized_walsh(values):
    values = list(values)
    step = 1
    while step < len(values):
        for start in range(0, len(values), 2 * step):
            for i in range(start, start + step):
                a, b = values[i], values[i + step]
                values[i], values[i + step] = a + b, a - b
        step *= 2
    scale = sqrt(len(values))
    return [value / scale for value in values]


def joint_probabilities(columns, n, target, good, amplitudes):
    """Unconditional masses for accepted measurement outcomes."""
    state = [0.0] * (1 << n)
    for error in good:
        z = syndrome(columns, error)
        phase = -1 if (target & error).bit_count() % 2 else 1
        state[z] += phase * amplitudes[error.bit_count()]
    return [a * a for a in normalized_walsh(state)]


def scores(columns, n, target):
    return [
        sum(
            (col & x).bit_count() % 2 == ((target >> j) & 1)
            for j, col in enumerate(columns)
        )
        for x in range(1 << n)
    ]


def layer_success(good, m, ell):
    counts = [0] * (ell + 1)
    for error in good:
        counts[error.bit_count()] += 1
    return [count / comb(m, k) for k, count in enumerate(counts)]


def mean_excess(good, amplitudes, m, ell):
    """Uniform-target, acceptance-weighted excess satisfaction above 1/2."""
    edge_weight = 0.0
    for error in good:
        k = error.bit_count()
        if k == ell:
            continue
        for j in range(m):
            bit = 1 << j
            if not error & bit and error | bit in good:
                edge_weight += amplitudes[k] * amplitudes[k + 1]
    return edge_weight / m


def target_excess(columns, target, good, amplitudes):
    """Exact unconditioned excess reward from sparse syndrome autocorrelation."""
    state = {}
    for y in good:
        z = syndrome(columns, y)
        phase = -1 if (target & y).bit_count() % 2 else 1
        state[z] = phase * amplitudes[y.bit_count()]
    moment = 0.0
    for j, col in enumerate(columns):
        phase = -1 if target & (1 << j) else 1
        moment += phase * sum(a * state.get(z ^ col, 0.0) for z, a in state.items())
    return moment / (2 * len(columns))


def graph_metrics(columns, n):
    rows = [
        sum(1 << j for j, col in enumerate(columns) if col & (1 << i)) for i in range(n)
    ]
    four_cycles = sum(comb((a & b).bit_count(), 2) for a, b in combinations(rows, 2))
    return sum(col.bit_count() for col in columns), four_cycles
