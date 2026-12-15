"""Explicit clean-ancilla CNOT/Toffoli network for the syndrome-only BP1.

Gates are tuples (control, ..., target), with either one or two controls.
The phase and final Hadamards are accounted for separately.
"""

from collections import Counter


def set_bits(mask):
    return [i for i in range(mask.bit_length()) if mask & (1 << i)]


def append_and(gates, controls, target, work):
    if len(controls) <= 2:
        gates.append((*controls, target))
        return
    chain = [(controls[0], controls[1], work[0])]
    for k in range(2, len(controls) - 1):
        chain.append((work[k - 2], controls[k], work[k - 1]))
    gates.extend(chain)
    gates.append((work[len(controls) - 3], controls[-1], target))
    gates.extend(reversed(chain))


def bp1_network(columns, n, rounds):
    if rounds < 1:
        raise ValueError("At least one round is required")
    m = len(columns)
    checks = [set_bits(col) for col in columns]
    gates = [(j, m + i) for j, ids in enumerate(checks) for i in ids]
    # Layout: errors, input syndrome, flip history, residual history, AND work.
    flip_start = m + n
    residual_start = flip_start + rounds * m
    work_start = residual_start + (rounds - 1) * n
    scratch = max(0, max(map(len, checks)) - 2)
    work = list(range(work_start, work_start + scratch))
    forward = []
    residual = m
    for t in range(rounds):
        flip = flip_start + t * m
        for j, ids in enumerate(checks):
            if ids:
                append_and(forward, [residual + i for i in ids], flip + j, work)
        if t < rounds - 1:
            next_residual = residual_start + t * n
            forward.extend((residual + i, next_residual + i) for i in range(n))
            forward.extend(
                (flip + j, next_residual + i)
                for j, ids in enumerate(checks)
                for i in ids
            )
            residual = next_residual
    gates.extend(forward)
    for t in range(rounds):
        gates.extend((flip_start + t * m + j, j) for j, ids in enumerate(checks) if ids)
    gates.extend(reversed(forward))
    return gates, work_start + scratch


def apply_network(gates, state):
    for *controls, target in gates:
        if all(state & (1 << c) for c in controls):
            state ^= 1 << target
    return state


def network_resources(columns, n, rounds):
    gates, qubits = bp1_network(columns, n, rounds)
    counts = Counter(len(gate) - 1 for gate in gates)
    # Schedule respecting gate order on each wire, all-to-all connectivity.
    time = [0] * qubits
    for gate in gates:
        layer = 1 + max(time[q] for q in gate)
        for q in gate:
            time[q] = layer
    return counts[1], counts[2], qubits, max(time)


def core_counts(columns, n, rounds):
    """Closed counts for the network above, without constructing its gates."""
    degrees = [col.bit_count() for col in columns]
    m = len(degrees)
    edges = sum(degrees)
    active = sum(d > 0 for d in degrees)
    cnot = (
        edges
        + 2 * (rounds - 1) * (n + edges)
        + 2 * rounds * degrees.count(1)
        + rounds * active
    )
    toffoli = 2 * rounds * sum(2 * d - 3 for d in degrees if d >= 2)
    qubits = m + n + rounds * m + (rounds - 1) * n + max(0, max(degrees, default=0) - 2)
    return cnot, toffoli, qubits
