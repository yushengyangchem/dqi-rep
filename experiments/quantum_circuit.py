"""Gate-level ideal DQI simulation with explicit weighted-Dicke preparation.

The state is sparse during the reversible portion. Measuring the error
register before the final syndrome Hadamards is equivalent to measuring
both afterward because the two operations act on disjoint registers.
All reported shot probabilities include failed postselection.
"""

from collections import Counter, defaultdict
from math import asin, comb, cos, sin, sqrt
from pathlib import Path

from dqi import map_output, shell_weights
from reversible import bp1_network, set_bits


def weighted_preparation(m, ell, weights):
    """Sequential conditional RY rotations with a clean binary weight counter.

    Count qubits start at m; DQI reuses them as its syndrome register.
    For this experiment ell=2, hence the counter uses two bits.
    """
    if ell != 2:
        raise ValueError("The explicit gate preparation currently supports ell=2")
    if len(weights) != ell + 1 or any(w < 0 for w in weights):
        raise ValueError("Expected nonnegative shell weights")
    probabilities = [w * w / comb(m, k) for k, w in enumerate(weights)]
    gray = (0, 1, 3, 2)
    gates = []
    increments = []
    for j in range(m):
        remaining = m - j - 1
        angles = []
        for k in range(4):
            mass0 = sum(
                comb(remaining, h - k) * probabilities[h]
                for h in range(k, ell + 1)
                if 0 <= h - k <= remaining
            )
            mass1 = sum(
                comb(remaining, h - k - 1) * probabilities[h]
                for h in range(k + 1, ell + 1)
                if 0 <= h - k - 1 <= remaining
            )
            p = mass1 / (mass0 + mass1) if mass0 + mass1 else 0.0
            angles.append(2 * asin(sqrt(p)))
        # Uniformly controlled RY via a cyclic Gray-code decomposition.
        for i, current in enumerate(gray):
            angle = (
                sum((-1) ** ((current & k).bit_count()) * angles[k] for k in range(4))
                / 4
            )
            if abs(angle) > 1e-15:
                gates.append(("ry", j, angle))
            changed_bit = (current ^ gray[(i + 1) % 4]).bit_length() - 1
            gates.append(("cx", m + changed_bit, j))
        increment = [("ccx", j, m, m + 1), ("cx", j, m)]
        increments.extend(increment)
        gates.extend(increment)
    # The count is a deterministic function of the prepared error string.
    gates.extend(reversed(increments))
    return gates


def circuit(columns, n, ell, target, rounds):
    m = len(columns)
    prep = weighted_preparation(m, ell, shell_weights(m, ell))
    network, qubits = bp1_network(columns, n, rounds)
    gates = list(prep)
    gates.extend(("z", j) for j in set_bits(target))
    gates.extend(("cx" if len(g) == 2 else "ccx", *g) for g in network)
    prefix_count = len(gates)
    gates.extend(("h", m + i) for i in range(n))
    return gates, qubits, len(prep), prefix_count


def apply_gate(state, gate):
    name, *args = gate
    if name in ("cx", "ccx"):
        controls, target = args[:-1], args[-1]
        mask = sum(1 << j for j in controls)
        bit = 1 << target
        return {
            basis ^ bit if basis & mask == mask else basis: amp
            for basis, amp in state.items()
        }
    if name == "z":
        bit = 1 << args[0]
        return {basis: -amp if basis & bit else amp for basis, amp in state.items()}
    bit = 1 << args[0]
    out = defaultdict(float)
    if name == "ry":
        c, s = cos(args[1] / 2), sin(args[1] / 2)
        for basis, amp in state.items():
            out[basis] += c * amp
            out[basis ^ bit] += (-s if basis & bit else s) * amp
    elif name == "h":
        scale = sqrt(0.5)
        for basis, amp in state.items():
            out[basis & ~bit] += scale * amp
            out[basis | bit] += (-scale if basis & bit else scale) * amp
    else:
        raise ValueError(f"Unknown gate {name}")
    # Exact cancellations can leave roundoff residuals on unused basis states.
    return {basis: amp for basis, amp in out.items() if abs(amp) > 1e-14}


def simulate(columns, n, ell, target, rounds):
    m = len(columns)
    gates, qubits, nprep, prefix_count = circuit(columns, n, ell, target, rounds)
    weights = shell_weights(m, ell)
    state = {0: 1.0}
    for gate in gates[:nprep]:
        state = apply_gate(state, gate)
    assert len(state) == sum(comb(m, k) for k in range(ell + 1))
    for basis, amp in state.items():
        assert basis >> m == 0
        k = basis.bit_count()
        assert 0 <= k <= ell
        assert abs(amp - weights[k] / sqrt(comb(m, k))) < 1e-10
    for gate in gates[nprep:prefix_count]:
        state = apply_gate(state, gate)
    assert abs(sum(a * a for a in state.values()) - 1) < 1e-10
    assert all(basis >> (m + n) == 0 for basis in state), "Workspace is not clean"
    error_mask = (1 << m) - 1
    state = {basis: amp for basis, amp in state.items() if basis & error_mask == 0}
    acceptance = sum(a * a for a in state.values())
    for gate in gates[prefix_count:]:
        state = apply_gate(state, gate)
    p = [0.0] * (1 << n)
    for basis, amp in state.items():
        p[basis >> m] += amp * amp
    assert abs(sum(p) - acceptance) < 1e-10
    return p, gates, qubits, nprep


def recover(x_prime, path):
    for move in reversed(path):
        x_prime = map_output(x_prime, *move)
    return x_prime


def write_qasm(path: Path, gates, qubits, n, m):
    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{qubits}];",
        f"creg error[{m}];",
        f"creg syndrome[{n}];",
    ]
    for name, *args in gates:
        if name == "ry":
            lines.append(f"ry({args[1]:.17g}) q[{args[0]}];")
        else:
            lines.append(f"{name} " + ",".join(f"q[{j}]" for j in args) + ";")
    lines.extend(f"measure q[{i}] -> error[{i}];" for i in range(m))
    lines.extend(f"measure q[{m + i}] -> syndrome[{i}];" for i in range(n))
    path.write_text("\n".join(lines) + "\n")


def gate_counts(gates):
    return dict(Counter(g[0] for g in gates))
