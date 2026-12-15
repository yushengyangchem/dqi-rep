"""Aggregate the multistep experiments and generate reproducible LaTeX tables."""

import csv
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean

FILES = (
    "multistep_exact",
    "exact_paired",
    "multistep_sampled",
    "guided_uniform",
    "guided_paired",
)
LABELS = {
    "original": "Original",
    "one_acceptance_cost": r"One move: $P_{\rm acc}/G_1$",
    "exact_sparse": "Min. nonzeros",
    "exact_acceptance_cost": r"$P_{\rm acc}/G_1$",
    "exact_j_cost": r"$J/G_1$",
    "exact_power_cost": r"$M_4/G_1$",
    "training_acceptance_cost": r"Sampled $P_{\rm acc}/G_1$",
    "training_j_cost": r"Sampled $J/G_1$",
    "training_power_cost": r"Sampled $M_4/G_1$",
    "exact_oracle_cost": r"Oracle $p_{\rm opt}/G_1$",
}


def ratio_interval(a, b, trials=4000):
    rng = Random(20261208)
    pairs = list(zip(a, b))
    ratios = []
    for _ in range(trials):
        sample = rng.choices(pairs, k=len(pairs))
        numerator, denominator = map(sum, zip(*sample))
        if denominator > 0:
            ratios.append(numerator / denominator)
    ratios.sort()
    return (
        mean(a) / mean(b),
        ratios[int(0.025 * len(ratios))],
        ratios[int(0.975 * len(ratios))],
    )


def summarize(name):
    path = Path("results") / (name + ".jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    groups = defaultdict(list)
    calibration = defaultdict(list)
    matrix_seeds = set()
    direct = {}
    if name in ("exact_paired", "guided_paired"):
        direct = {
            (r["kind"], r["n"], r["seed"]): r
            for r in map(
                json.loads, Path("results/paired_direct.jsonl").read_text().splitlines()
            )
        }
    for record in records:
        n, seed = record["n"], record["seed"]
        assert (n, seed) not in matrix_seeds
        matrix_seeds.add((n, seed))
        candidates = record["candidates"]
        assert len(candidates) == record["candidate_count"]
        original = [int(s, 16) for s in record["columns"]]
        for c in candidates:
            assert (
                c["resources"]["qubits"]
                <= record["m"] + n + 3 * record["m"] + 2 * n + 3
            )
            h = original
            for i, j in c["path"]:
                assert i != j
                h = [col ^ (((col >> j) & 1) << i) for col in h]
            assert sum(col.bit_count() for col in h) == c["resources"]["nnz"]
        field = "exact" if record["kind"] == "exact" else "validation"
        selections = dict(record["selected"])
        if direct:
            selections["known_pairs"] = len(candidates)
            candidates.append(direct[record["kind"], n, seed])
        for method, index in selections.items():
            result = candidates[index]
            values = result[field]
            cost = result["resources"]["core"]
            row = {
                "acceptance": values["acceptance"],
                "j": values["j"],
                "power": values["power"],
                "conditional_score": 0.5 + values["j"] / values["acceptance"],
                "j_eff": 1000 * values["j"] / cost,
                "power_eff": 1000 * values["power"] / cost,
                "core": cost,
                "nnz": result["resources"]["nnz"],
                "moves": len(result["path"]),
                "candidates": record["candidate_count"],
                "seconds": record["seconds"],
            }
            if "hit" in values:
                row.update(hit=values["hit"], hit_eff=1000 * values["hit"] / cost)
            if "q_ell" in values:
                row.update(
                    q_ell=values["q_ell"],
                    search_seconds=record["search_seconds"],
                    power_second=values["power_second"],
                    j_second=values["j_second"],
                )
            groups[n, method].append(row)
        if field == "exact":
            for metric in ("acceptance", "j", "power"):
                errors = [
                    c["training"][metric] - c["exact"][metric]
                    for c in candidates
                    if "training" in c
                ]
                calibration[n, metric].append(
                    (mean(errors), mean(e * e for e in errors))
                )
    rows = []
    for (n, method), group in groups.items():
        row = {"dataset": name, "n": n, "method": method, "instances": len(group)}
        row.update({key: mean(x[key] for x in group) for key in group[0]})
        for baseline in (
            "original",
            "exact_acceptance_cost" if "hit" in row else "acceptance_cost",
        ):
            for metric in ("j_eff", "power_eff", "hit_eff"):
                if metric not in row:
                    continue
                a = [x[metric] for x in group]
                b = [x[metric] for x in groups[n, baseline]]
                ratio, lo, hi = ratio_interval(a, b)
                for suffix, value in (("ratio", ratio), ("lo", lo), ("hi", hi)):
                    row[f"{metric}_vs_{baseline}_{suffix}"] = value
        rows.append(row)
    return rows, [
        {
            "dataset": name,
            "n": n,
            "metric": metric,
            "bias": mean(x[0] for x in errors),
            "rmse": sqrt(mean(x[1] for x in errors)),
        }
        for (n, metric), errors in calibration.items()
    ]


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def latex_line(items):
    return " & ".join(items) + r" \\" + "\n"


def write_tables(data):
    exact_methods = (
        "original",
        "one_acceptance_cost",
        "exact_sparse",
        "exact_acceptance_cost",
        "exact_j_cost",
        "exact_power_cost",
        "training_acceptance_cost",
        "training_j_cost",
        "training_power_cost",
        "exact_oracle_cost",
    )
    text = ""
    for method in exact_methods:
        values = [
            f"{data[dataset, n, method]['hit_eff']:.4f}"
            for dataset in ("multistep_exact", "exact_paired")
            for n in (8, 10, 12)
        ]
        text += latex_line([LABELS[method], *values])
    Path("sections/table_multistep_exact.tex").write_text(text + "\\bottomrule\n")

    text = ""
    for dataset, label in [("guided_uniform", "Uniform"), ("guided_paired", "Paired")]:
        for n in (64, 128, 256):
            original = data[dataset, n, "original"]
            selected = data[dataset, n, "acceptance_cost"]
            ratio = selected["j_eff_vs_original_ratio"]
            lo, hi = selected["j_eff_vs_original_lo"], selected["j_eff_vs_original_hi"]
            text += latex_line(
                [
                    label,
                    str(2 * n),
                    f"{original['acceptance']:.3f}",
                    f"{selected['acceptance']:.3f}",
                    f"{original['core']:.0f}",
                    f"{selected['core']:.0f}",
                    f"{ratio:.2f} [{lo:.2f}, {hi:.2f}]",
                ]
            )
    Path("sections/table_multistep_sampled.tex").write_text(text + "\\bottomrule\n")

    text = ""
    for dataset, label in [("guided_uniform", "Uniform"), ("guided_paired", "Paired")]:
        for n in (64, 128, 256):
            row = [label, str(2 * n)]
            for method in ("sparse", "j_cost", "power_cost"):
                a = data[dataset, n, method]
                row += [
                    f"{a['j_eff_vs_acceptance_cost_ratio']:.3f}",
                    f"{a['power_eff_vs_acceptance_cost_ratio']:.3f}",
                ]
            text += latex_line(row)
    Path("sections/table_multistep_comparison.tex").write_text(text + "\\bottomrule\n")


if __name__ == "__main__":
    rows, calibration = [], []
    for name in FILES:
        r, c = summarize(name)
        rows.extend(r)
        calibration.extend(c)
    write_csv("results/multistep_summary.csv", rows)
    write_csv("results/moment_calibration.csv", calibration)
    data = {(r["dataset"], r["n"], r["method"]): r for r in rows}
    write_tables(data)
    for dataset in ("guided_uniform", "guided_paired"):
        for n in (64, 128, 256):
            orig = data[dataset, n, "original"]
            result = data[dataset, n, "acceptance_cost"]
            print(
                dataset,
                2 * n,
                "acc",
                round(orig["acceptance"], 4),
                "->",
                round(result["acceptance"], 4),
                "gates",
                round(orig["core"]),
                "->",
                round(result["core"]),
                "J/G ratio",
                round(result["j_eff_vs_original_ratio"], 4),
                "CI",
                round(result["j_eff_vs_original_lo"], 4),
                round(result["j_eff_vs_original_hi"], 4),
            )
