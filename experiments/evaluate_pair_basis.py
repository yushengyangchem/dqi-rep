"""Evaluate the direct known-pair change on paired pilot and validation inputs."""

import json
from pathlib import Path
from random import Random

from dqi import errors, scores, shell_weights, syndrome
from moments import (
    BP1Decoder,
    amplitudes_for,
    estimate_moments,
    random_error,
    sample_bank,
)
from reversible import network_resources
from run_multistep import POWER, ROUNDS, exact_moments, resources
from search_representations import paired_basis


def evaluate(record):
    n, m, ell, seed = (record[k] for k in ("n", "m", "ell", "seed"))
    original = tuple(int(c, 16) for c in record["columns"])
    v = int(record["target"], 16)
    h, path = paired_basis(original, n)
    result = {"path": path, "resources": resources(h, n, v)}
    amplitudes = amplitudes_for(m, ell)
    if record["kind"] == "exact":
        result["exact"] = exact_moments(
            original, h, n, v, amplitudes, errors(m, ell), scores(original, n, v)
        )
    else:
        bank = sample_bank(
            Random(seed + 30_000_000),
            m,
            shell_weights(m, ell),
            record["validation_count"],
            POWER,
        )
        result["validation"] = estimate_moments(h, n, ROUNDS, v, amplitudes, bank)
        rng = Random(seed + 40_000_000)
        decode = BP1Decoder(h, n, ROUNDS)
        y_list = [random_error(rng, m, ell) for _ in range(2000)]
        result["validation"]["q_ell"] = (
            sum(decode(syndrome(h, y)) == y for y in y_list) / 2000
        )
        result["resources"]["depth"] = network_resources(h, n, ROUNDS)[3]
    return {"n": n, "m": m, "ell": ell, "seed": seed, "kind": record["kind"], **result}


if __name__ == "__main__":
    path = Path("results/paired_direct.jsonl")
    with path.open("w") as out:
        for name in ("exact_paired", "guided_paired"):
            for line in (Path("results") / (name + ".jsonl")).open():
                out.write(
                    json.dumps(evaluate(json.loads(line)), allow_nan=False) + "\n"
                )
    print("Completed direct-pair baseline on all paired instances.")
