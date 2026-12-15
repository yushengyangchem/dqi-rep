"""Compare exact and sampled DQI moment selectors over a common multistep pool."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from multiprocessing import get_context
from pathlib import Path
from random import Random
from time import perf_counter

from dqi import errors, joint_probabilities, scores, shell_weights, syndrome
from moments import (
    BP1Decoder,
    amplitudes_for,
    estimate_moments,
    random_error,
    sample_bank,
)
from reversible import core_counts, network_resources
from search_representations import candidate_pool, native_columns

ROUNDS = 3
POWER = 4


def resources(h, n, v):
    cnot, toffoli, qubits = core_counts(h, n, ROUNDS)
    return {
        "cnot": cnot,
        "toffoli": toffoli,
        "qubits": qubits,
        "nnz": sum(c.bit_count() for c in h),
        "core": cnot + toffoli + n + v.bit_count(),
    }


def exact_moments(original, h, n, target, amplitudes, error_list, score):
    decode = BP1Decoder(h, n, ROUNDS)
    good = {y for y in error_list if decode(syndrome(h, y)) == y}
    p = joint_probabilities(original, n, target, good, amplitudes)
    m = len(h)
    acceptance = sum(p)
    j = sum(prob * (s / m - 0.5) for prob, s in zip(p, score))
    power = sum(prob * (s / m) ** POWER for prob, s in zip(p, score))
    best = max(score)
    hit = sum(prob for prob, s in zip(p, score) if s == best)
    return {
        "acceptance": acceptance,
        "j": j,
        "power": power,
        "hit": hit,
        "conditional_score": 0.5 + j / acceptance,
    }


def selection_scores(metrics, resource):
    return {
        "sparse": -resource["nnz"],
        "acceptance_cost": metrics["acceptance"] / resource["core"],
        "j_cost": metrics["j"] / resource["core"],
        "power_cost": metrics["power"] / resource["core"],
        **(
            {"avg_j_cost": metrics["j_avg"] / resource["core"]}
            if "j_avg" in metrics
            else {}
        ),
        **(
            {"oracle_cost": metrics["hit"] / resource["core"]}
            if "hit" in metrics
            else {}
        ),
    }


def choose(choices, values):
    # Use the first candidate for numerical ties, with identity first.
    return max(choices, key=lambda i: (round(values[i], 14), -i))


def exact_instance(n, seed, walks, training, family, guided):
    rng = Random(seed)
    m = 2 * n
    ell = 2
    original = native_columns(rng, n, m, family=family)
    target = rng.randrange(1 << m)
    start = perf_counter()
    pool = candidate_pool(rng, original, n, walks, depth=8, guided=guided)
    amplitudes = amplitudes_for(m, ell)
    er = errors(m, ell)
    score = scores(original, n, target)
    bank = sample_bank(
        Random(seed + 10_000_000), m, shell_weights(m, ell), training, POWER
    )
    all_results = []
    for h, path in pool:
        resource = resources(h, n, target)
        exact = exact_moments(original, h, n, target, amplitudes, er, score)
        estimates = estimate_moments(h, n, ROUNDS, target, amplitudes, bank)
        all_results.append(
            {"path": path, "resources": resource, "exact": exact, "training": estimates}
        )
    choices = list(range(len(pool)))
    selected = {"original": 0}
    for field in ("exact", "training"):
        by_candidate = [
            selection_scores(result[field], result["resources"])
            for result in all_results
        ]
        for name in by_candidate[0]:
            selected[field + "_" + name] = choose(
                choices, [r[name] for r in by_candidate]
            )
    one_move = [i for i, result in enumerate(all_results) if len(result["path"]) <= 1]
    for name in ("acceptance_cost", "power_cost", "oracle_cost"):
        values = [
            selection_scores(r["exact"], r["resources"])[name] for r in all_results
        ]
        selected["one_" + name] = choose(one_move, values)
    return {
        "kind": "exact",
        "family": family,
        "guided": guided,
        "n": n,
        "m": m,
        "ell": ell,
        "seed": seed,
        "columns": [hex(c) for c in original],
        "target": hex(target),
        "training_count": training,
        "candidate_count": len(pool),
        "selected": selected,
        "candidates": all_results,
        "seconds": perf_counter() - start,
    }


def sampled_instance(n, seed, walks, training, refine, validation, family, guided):
    rng = Random(seed)
    m = 2 * n
    # Fixed using independent preliminary trials, around the BP1 transition.
    ell = round(sqrt(m) / 2)
    original = native_columns(rng, n, m, family=family)
    target = rng.randrange(1 << m)
    start = perf_counter()
    pool = candidate_pool(rng, original, n, walks, depth=min(32, n // 4), guided=guided)
    w = shell_weights(m, ell)
    amplitudes = amplitudes_for(m, ell)
    bank = sample_bank(Random(seed + 10_000_000), m, w, training, POWER)
    all_results = []
    for h, path in pool:
        resource = resources(h, n, target)
        metrics = estimate_moments(h, n, ROUNDS, target, amplitudes, bank)
        all_results.append({"path": path, "resources": resource, "training": metrics})
    score = [selection_scores(r["training"], r["resources"]) for r in all_results]
    method_names = ["acceptance_cost", "j_cost", "avg_j_cost", "power_cost"]
    shortlist = {
        method: sorted(range(len(pool)), key=lambda i: (-score[i][method], i))[:8]
        for method in method_names
    }
    # Keep the original representation among each shortlist.
    for indices in shortlist.values():
        if 0 not in indices:
            indices[-1] = 0
    bank2 = sample_bank(Random(seed + 20_000_000), m, w, refine, POWER)
    for i in sorted({idx for indices in shortlist.values() for idx in indices}):
        all_results[i]["refine"] = estimate_moments(
            pool[i][0], n, ROUNDS, target, amplitudes, bank2
        )
    selected = {
        "original": 0,
        "sparse": choose(range(len(pool)), [r["sparse"] for r in score]),
    }
    for method, indices in shortlist.items():
        selected[method] = max(
            indices,
            key=lambda i: (
                round(
                    selection_scores(
                        all_results[i]["refine"], all_results[i]["resources"]
                    )[method],
                    14,
                ),
                -i,
            ),
        )
    search_seconds = perf_counter() - start
    bank3 = sample_bank(Random(seed + 30_000_000), m, w, validation, POWER)
    # Independent, paired validation; last shell has a separate error sample.
    last_rng = Random(seed + 40_000_000)
    last_errors = [random_error(last_rng, m, ell) for _ in range(2000)]
    for i in sorted(set(selected.values())):
        h = pool[i][0]
        result = all_results[i]
        result["validation"] = estimate_moments(h, n, ROUNDS, target, amplitudes, bank3)
        decode = BP1Decoder(h, n, ROUNDS)
        result["validation"]["q_ell"] = sum(
            decode(syndrome(h, y)) == y for y in last_errors
        ) / len(last_errors)
        cx, ccx, q, depth = network_resources(h, n, ROUNDS)
        assert (cx, ccx, q) == tuple(
            result["resources"][k] for k in ("cnot", "toffoli", "qubits")
        )
        result["resources"]["depth"] = depth
    return {
        "kind": "sampled",
        "family": family,
        "guided": guided,
        "n": n,
        "m": m,
        "ell": ell,
        "seed": seed,
        "columns": [hex(c) for c in original],
        "target": hex(target),
        "training_count": training,
        "refinement_count": refine,
        "validation_count": validation,
        "candidate_count": len(pool),
        "shortlist": shortlist,
        "selected": selected,
        "candidates": all_results,
        "search_seconds": search_seconds,
        "seconds": perf_counter() - start,
    }


def task(args):
    kind, n, seed, walks, training, refine, validation, family, guided = args
    if kind == "exact":
        return exact_instance(n, seed, walks, training, family, guided)
    return sampled_instance(
        n, seed, walks, training, refine, validation, family, guided
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["exact", "sampled"], required=True)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--instances", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20612008)
    parser.add_argument("--walks", type=int, default=16)
    parser.add_argument("--training", type=int, default=512)
    parser.add_argument("--refine", type=int, default=2048)
    parser.add_argument("--validation", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--family", choices=["uniform", "paired"], default="uniform")
    parser.add_argument("--guided", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = [
        (
            args.kind,
            n,
            args.seed + n * 10000 + i,
            args.walks,
            args.training,
            args.refine,
            args.validation,
            args.family,
            args.guided,
        )
        for n in args.sizes
        for i in range(args.instances)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with (
        temporary.open("w") as output,
        ProcessPoolExecutor(
            max_workers=args.workers, mp_context=get_context("fork")
        ) as executor,
    ):
        for result in executor.map(task, tasks):
            output.write(
                json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
            )
            output.flush()
            print(
                f"{result['kind']} n={result['n']} seed={result['seed']} "
                f"candidates={result['candidate_count']} seconds={result['seconds']:.1f}",
                flush=True,
            )
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
