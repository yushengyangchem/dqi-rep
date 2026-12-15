"""Reproduce the manuscript's ranking, sparsity and decoder diagnostics (Python 3.12+)."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from math import sqrt
from pathlib import Path
from random import Random
from statistics import correlation, mean

from dqi import shell_weights, syndrome, transform
from moments import BP1Decoder, random_error, sample_bank
from reversible import set_bits
from run_multistep import ROUNDS
from search_representations import reducing_pairs

RESULTS = Path(__file__).resolve().parent.parent / "results"


def records(dataset):
    with (RESULTS / f"{dataset}.jsonl").open() as source:
        yield from map(json.loads, source)


def first_step_savings(columns, n):
    best_gain = {}
    for gain, (target, _) in reducing_pairs(columns, n, cap=5):
        best_gain.setdefault(target, gain)  # Gains are ordered decreasingly.
    return sum(best_gain.values()) / sum(column.bit_count() for column in columns)


def four_cycles(columns):
    overlaps = Counter(
        pair for column in columns for pair in combinations(set_bits(column), 2)
    )
    return sum(count * (count - 1) // 2 for count in overlaps.values())


def first_round_statistics(columns, n, errors, error_weight):
    checks = [set_bits(column) for column in columns]
    degrees = Counter(check for neighbors in checks for check in neighbors)
    overlap = mean(
        sum(degrees[check] - 1 for check in neighbors) for neighbors in checks
    )

    decode = BP1Decoder(columns, n, rounds=1)
    correct = incorrect = 0
    for error in errors:
        flips = decode(syndrome(columns, error))
        correct += (flips & error).bit_count()
        incorrect += (flips & ~error).bit_count()
    return (
        mean(map(len, checks)),
        overlap,
        correct / (len(errors) * error_weight),
        incorrect / len(errors),
    )


def ranking_diagnostics(dataset):
    groups = defaultdict(list)
    for record in records(dataset):
        for suffix in ("", "/G_1"):
            scores = defaultdict(list)
            for candidate in record["candidates"]:
                divisor = candidate["resources"]["core"] if suffix else 1
                for metric in ("acceptance", "j", "hit"):
                    scores[metric].append(
                        round(candidate["exact"][metric] / divisor, 14)
                    )
            for metric, label in (("j", "J"), ("acceptance", "P_acc")):
                pair = scores[metric], scores["hit"]
                if all(len(set(values)) > 1 for values in pair):
                    rho = correlation(*pair, method="ranked")
                    groups[record["n"], suffix, label].append(rho)
    for (n, suffix, label), values in sorted(groups.items()):
        print(
            f"{dataset}, n={n}, {label}{suffix} vs hit{suffix}: "
            f"mean Spearman rho {mean(values):.3f} ({len(values)} matrices)"
        )


def sampled_diagnostics(dataset):
    groups = defaultdict(list)
    weighted_efficiencies = defaultdict(list)
    first_round = defaultdict(list)
    for record in records(dataset):
        n, m = record["n"], record["m"]
        original = tuple(int(column, 16) for column in record["columns"])
        first_step = first_step_savings(original, n)

        native = record["candidates"][record["selected"]["original"]]
        selected = record["candidates"][record["selected"]["acceptance_cost"]]
        efficiencies = []
        for candidate in (native, selected):
            resource = candidate["resources"]
            weighted_gates = resource["core"] + 4 * resource["toffoli"]
            efficiencies.append(candidate["validation"]["j"] / weighted_gates)
        weighted_efficiencies[m].append(efficiencies)

        changed = original
        for move in selected["path"]:
            changed = transform(changed, move)

        bank = sample_bank(
            Random(record["seed"] + 30_000_000),
            m,
            shell_weights(m, record["ell"]),
            record["validation_count"],
        )
        decoders = [BP1Decoder(columns, n, ROUNDS) for columns in (original, changed)]
        accepted = [0, 0]
        disagreements = 0
        for sample in bank:
            for error in (sample.error, sample.other):
                a = decoders[0](syndrome(original, error)) == error
                h = decoders[1](syndrome(changed, error)) == error
                accepted[0] += a
                accepted[1] += h
                disagreements += a != h
        draws = 2 * len(bank)
        for count, candidate in zip(accepted, (native, selected)):
            assert count / draws == candidate["validation"]["acceptance"]
        groups[m].append(
            (
                first_step,
                disagreements / draws,
                four_cycles(original),
                four_cycles(changed),
            )
        )

        if dataset == "guided_paired" and m == 512:
            ell = record["ell"]
            rng = Random(record["seed"] + 40_000_000)
            errors = [random_error(rng, m, ell) for _ in range(2000)]
            for label, columns in (("native", original), ("selected", changed)):
                first_round[label].append(
                    first_round_statistics(columns, n, errors, ell)
                )

    for m, group in sorted(groups.items()):
        savings, disagreements, native_cycles, changed_cycles = zip(*group)
        native_eff, selected_eff = map(mean, zip(*weighted_efficiencies[m]))
        print(
            f"{dataset}, m={m}: first-step savings {mean(savings):.2%}, "
            f"BP1 acceptance disagreement {mean(disagreements):.2%}, "
            f"four-cycles {mean(native_cycles):.2f} -> {mean(changed_cycles):.2f}, "
            f"J/G_5 ratio {selected_eff / native_eff:.4f}"
        )

    for label, group in first_round.items():
        degree, overlap, correct, incorrect = map(mean, zip(*group))
        print(
            f"{dataset}, m=512, {label}: column degree {degree:.2f}, "
            f"other columns per column's checks {overlap:.2f}, "
            f"first-round error bits flipped {correct:.1%}, false flips per error {incorrect:.2f}"
        )


def industrial_diagnostics():
    instances = json.loads((RESULTS / "industrial_instances.json").read_text())[
        "instances"
    ]
    graph_pairs = set()
    for instance, record in zip(instances, records("industrial_results"), strict=True):
        assert instance["threshold"] == record["threshold"]
        native = tuple(int(column, 16) for column in instance["columns"])
        changed = native
        for move in record["candidates"][record["selected"]["sparse"]]["path"]:
            changed = transform(changed, move)
        graph_pairs.add(tuple(sorted(zip(native, changed))))
        low_degree = sum(column.bit_count() <= 2 for column in native)
        print(
            f"industrial {record['threshold']}: {low_degree} native columns of weight <= 2, "
            f"four-cycles {four_cycles(native)} -> {four_cycles(changed)}"
        )
        native_metrics = record["candidates"][record["selected"]["original"]][
            "validation"
        ]
        j = native_metrics["j"]
        standard_error = sqrt(
            (native_metrics["j_second"] - j**2) / (record["validation_count"] - 1)
        )
        print(
            f"industrial {record['threshold']}: native BP1 J={j:.6f}, "
            f"single-arm standard error {standard_error:.6f}"
        )
    print(
        f"Industrial thresholds have {len(graph_pairs)} distinct native/selected "
        "matrix pairs up to a common clause permutation."
    )


if __name__ == "__main__":
    for dataset in ("multistep_exact", "exact_paired"):
        ranking_diagnostics(dataset)
    for dataset in ("guided_uniform", "guided_paired"):
        sampled_diagnostics(dataset)
    industrial_diagnostics()
