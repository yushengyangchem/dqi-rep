"""Gadget-encoded automotive ILP: paired evaluation of syndrome representations."""

import json
from pathlib import Path
from random import Random
from time import perf_counter

from dqi import shell_weights, syndrome
from moments import amplitudes_for, estimate_moments, sample_bank
from reversible import network_resources
from run_multistep import choose, resources, selection_scores
from search_representations import candidate_pool
from soft_decoder import MinSumDecoder


def evaluate(instance):
    n, m, threshold = (instance[k] for k in ("n", "m", "threshold"))
    columns = tuple(int(c, 16) for c in instance["columns"])
    target = int(instance["target"], 16)
    ell = 4
    seed = 20261208 + threshold
    start = perf_counter()
    pool = candidate_pool(
        Random(seed), columns, n, walks=4, depth=16, cap=5, guided=True
    )
    print(f"threshold={threshold}: {len(pool)} candidate representations", flush=True)
    w, a = shell_weights(m, ell), amplitudes_for(m, ell)
    bank1 = sample_bank(Random(seed + 100000), m, w, 512)
    bank2 = sample_bank(Random(seed + 200000), m, w, 2048)
    bank3 = sample_bank(Random(seed + 300000), m, w, 10000)
    candidates = []
    for h, path in pool:
        candidates.append(
            {
                "path": path,
                "resources": resources(h, n, target),
                "training": estimate_moments(h, n, 3, target, a, bank1),
            }
        )
    scores = [selection_scores(c["training"], c["resources"]) for c in candidates]
    selected = {
        "original": 0,
        "sparse": choose(range(len(pool)), [s["sparse"] for s in scores]),
    }
    shortlist = {
        method: sorted(range(len(pool)), key=lambda i: (-scores[i][method], i))[:8]
        for method in ["acceptance_cost", "j_cost", "power_cost"]
    }
    for indices in shortlist.values():
        if 0 not in indices:
            indices[-1] = 0
    for i in sorted({i for ids in shortlist.values() for i in ids}):
        candidates[i]["refine"] = estimate_moments(pool[i][0], n, 3, target, a, bank2)
    for method, ids in shortlist.items():
        selected[method] = max(
            ids,
            key=lambda i: (
                round(
                    selection_scores(
                        candidates[i]["refine"], candidates[i]["resources"]
                    )[method],
                    14,
                ),
                -i,
            ),
        )
    print(
        f"threshold={threshold}: validating {len(set(selected.values()))} representations",
        flush=True,
    )
    # For the transfer test, tune the soft decoder separately on every
    # selected representation with the same calibration bank and grid.
    params = [(prior, scale) for prior in (4, 8, 12) for scale in ((1, 1), (3, 4))]
    tuning_bank = sample_bank(Random(seed + 400000), m, w, 1024)
    tuning_errors = [s.error for s in tuning_bank]
    for i in sorted(set(selected.values())):
        h, _ = pool[i]
        c = candidates[i]
        c["validation"] = estimate_moments(h, n, 3, target, a, bank3)
        c["resources"]["depth"] = network_resources(h, n, 3)[3]
        tuning = []
        for prior, scale in params:
            dec = MinSumDecoder(h, n, rounds=8, prior=prior, scale=scale)
            p = sum(dec(syndrome(h, y)) == y for y in tuning_errors) / len(
                tuning_errors
            )
            tuning.append({"prior": prior, "scale": scale, "acceptance": p})
        best = max(tuning, key=lambda t: t["acceptance"])
        dec = MinSumDecoder(h, n, rounds=8, prior=best["prior"], scale=best["scale"])
        c["soft"] = {
            "parameters": best,
            "tuning": tuning,
            "validation": estimate_moments(h, n, 8, target, a, bank3, decode=dec),
        }
    print(
        f"threshold={threshold} candidates={len(pool)} seconds={perf_counter() - start:.1f}",
        flush=True,
    )
    return {
        "threshold": threshold,
        "n": n,
        "m": m,
        "ell": ell,
        "seed": seed,
        "training_count": len(bank1),
        "refinement_count": len(bank2),
        "validation_count": len(bank3),
        "candidate_count": len(pool),
        "selected": selected,
        "candidates": candidates,
    }


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    instances = json.loads(Path("results/industrial_instances.json").read_text())[
        "instances"
    ]
    output = Path("results/industrial_results.jsonl")
    tmp = output.with_suffix(".tmp")
    with (
        tmp.open("w") as f,
        ProcessPoolExecutor(max_workers=3, mp_context=get_context("fork")) as ex,
    ):
        for result in ex.map(evaluate, instances):
            f.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
            f.flush()
    tmp.replace(output)
