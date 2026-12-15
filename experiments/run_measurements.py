"""Independent paired DQI circuit-and-shot experiment, including state preparation."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import comb, sqrt
from multiprocessing import get_context
from pathlib import Path
from random import Random

from dqi import bp1, errors, joint_probabilities, scores, shell_weights, syndrome
from moments import BP1Decoder
from quantum_circuit import (
    gate_counts,
    recover,
    simulate,
    weighted_preparation,
    write_qasm,
)
from reversible import core_counts
from search_representations import candidate_pool, native_columns

ELL = 2
ROUNDS = 3


def evaluate(args):
    family, n, seed, shots = args
    m = 2 * n
    rng = Random(seed)
    original = native_columns(rng, n, m, family=family)
    target = rng.randrange(1 << m)
    pool = candidate_pool(rng, original, n, walks=16, depth=8, guided=True)
    weights = shell_weights(m, ELL)
    amps = [w / sqrt(comb(m, k)) for k, w in enumerate(weights)]
    error_list = errors(m, ELL)
    prep = len(weighted_preparation(m, ELL, weights))
    # Freeze the representation by exact low-weight recovery and total
    # gate cost, before computing any optimum or measurement probabilities.
    best = 0
    best_value = -1.0
    for i, (h, path) in enumerate(pool):
        decoder = BP1Decoder(h, n, ROUNDS)
        acceptance = sum(
            amps[y.bit_count()] ** 2 for y in error_list if decoder(syndrome(h, y)) == y
        )
        cx, ccx, _ = core_counts(h, n, ROUNDS)
        cost = prep + cx + ccx + n + target.bit_count()
        value = acceptance / cost
        if value > best_value + 1e-14:
            best, best_value = i, value
    score = scores(original, n, target)
    optimum = max(score)
    records = []
    for arm, idx in enumerate((0, best)):
        h, path = pool[idx]
        probs, gates, qubits, prep_count = simulate(h, n, ELL, target, ROUNDS)
        # Independently reproduce the success-set calculation in original coordinates.
        good = {y for y in error_list if bp1(h, syndrome(h, y), ROUNDS) == y}
        reference = joint_probabilities(original, n, target, good, amps)
        restored = [recover(xp, path) for xp in range(1 << n)]
        assert max(abs(p - reference[x]) for p, x in zip(probs, restored)) < 1e-10
        acceptance = sum(probs)
        hit = sum(p for p, x in zip(probs, restored) if score[x] == optimum)
        measurement_rng = Random(seed + 90000000 + arm * 1000000)
        # Outcome -1 groups every nonzero error-register measurement.
        draws = Counter(
            measurement_rng.choices(
                range(-1, 1 << n), weights=[max(0.0, 1 - acceptance)] + probs, k=shots
            )
        )
        accepted = Counter(
            {restored[xp]: count for xp, count in draws.items() if xp >= 0}
        )
        assert sum(draws.values()) == shots
        best_measured = max(accepted, key=lambda x: score[x], default=None)
        count_hit = sum(cnt for x, cnt in accepted.items() if score[x] == optimum)
        counts = gate_counts(gates)
        records.append(
            {
                "path": path,
                "columns": [hex(c) for c in h],
                "gates": counts,
                "qubits": qubits,
                "prep_gates": prep_count,
                "total_gates": len(gates),
                "exact_acceptance": acceptance,
                "exact_hit": hit,
                "accepted": shots - draws[-1],
                "hits": count_hit,
                "measured": dict(sorted(accepted.items())),
                "raw_syndrome_counts": dict(
                    sorted((xp, cnt) for xp, cnt in draws.items() if xp >= 0)
                ),
                "failed": draws[-1],
                "best_assignment": None
                if best_measured is None
                else format(best_measured, f"0{n}b"),
                "best_score": None if best_measured is None else score[best_measured],
            }
        )
    return {
        "family": family,
        "n": n,
        "m": m,
        "ell": ELL,
        "rounds": ROUNDS,
        "seed": seed,
        "shots": shots,
        "columns": [hex(c) for c in original],
        "target": hex(target),
        "optimum": optimum,
        "candidate_count": len(pool),
        "original": records[0],
        "optimized": records[1],
    }


def export_example(record):
    path = Path("results/circuit_example")
    path.mkdir(parents=True, exist_ok=True)
    n, m, ell, rounds = (record[k] for k in ("n", "m", "ell", "rounds"))
    v = int(record["target"], 16)
    (path / "instance.json").write_text(json.dumps(record, indent=2) + "\n")
    for arm in ("original", "optimized"):
        columns = tuple(int(z, 16) for z in record[arm]["columns"])
        _, gates, qubits, _ = simulate(columns, n, ell, v, rounds)
        # Both circuits have the same padded qubit budget.
        padded = max(record[z]["qubits"] for z in ("original", "optimized"))
        assert qubits <= padded
        write_qasm(path / (arm + ".qasm"), gates, padded, n, m)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instances", type=int, default=20)
    p.add_argument("--shots", type=int, default=20000)
    p.add_argument("--seed", type=int, default=20281208)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    jobs = [
        (family, n, args.seed + family_idx * 1000000 + n * 10000 + i, args.shots)
        for family_idx, family in enumerate(("uniform", "paired"))
        for n in (8, 10, 12)
        for i in range(args.instances)
    ]
    path = Path("results/circuit_measurements.jsonl")
    temporary = path.with_suffix(".tmp")
    with (
        temporary.open("w") as out,
        ProcessPoolExecutor(
            max_workers=args.workers, mp_context=get_context("fork")
        ) as executor,
    ):
        for record in executor.map(evaluate, jobs):
            out.write(json.dumps(record, separators=(",", ":")) + "\n")
            out.flush()
            if (
                record["family"] == "paired"
                and record["n"] == 8
                and record["seed"] == args.seed + 1080000
            ):
                export_example(record)
            print(
                record["family"],
                record["n"],
                record["seed"],
                record["original"]["hits"],
                record["optimized"]["hits"],
                flush=True,
            )
    temporary.replace(path)
