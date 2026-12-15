"""Aggregate exact probabilities and gate counts from paired circuit simulations."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from quantum_circuit import recover
from summarize_multistep import ratio_interval


def summarize(records):
    pool = defaultdict(list)
    for record in records:
        pool[record["family"], record["n"]].append(record)
    rows = []
    for (family, n), group in pool.items():

        def metric(arm, fn):
            return [fn(r[arm]) for r in group]

        def hit_efficiency(arm):
            return arm["exact_hit"] / arm["total_gates"]

        def weighted_hit_efficiency(arm):
            weighted_gates = (
                arm["total_gates"]
                + 4 * arm["gates"].get("ccx", 0)
                + 9 * arm["gates"].get("ry", 0)
            )
            return arm["exact_hit"] / weighted_gates

        row = {
            "family": family,
            "n": n,
            "m": 2 * n,
            "instances": len(group),
        }
        for arm in ("original", "optimized"):
            for key, fn in (
                ("acceptance", lambda a: a["exact_acceptance"]),
                ("hit", lambda a: a["exact_hit"]),
                ("gates", lambda a: a["total_gates"]),
                ("hit_eff", hit_efficiency),
            ):
                row[arm + "_" + key] = mean(metric(arm, fn))
        for label, fn in (
            ("hit", lambda a: a["exact_hit"]),
            ("efficiency", hit_efficiency),
            ("weighted_efficiency", weighted_hit_efficiency),
        ):
            ratio, lo, hi = ratio_interval(
                metric("optimized", fn), metric("original", fn)
            )
            row.update({label + "_ratio": ratio, label + "_lo": lo, label + "_hi": hi})
        row["hit_eff_improved"] = sum(
            hit_efficiency(r["optimized"]) > hit_efficiency(r["original"])
            for r in group
        )
        rows.append(row)
    return rows


def main():
    records = [
        json.loads(line) for line in Path("results/circuit_measurements.jsonl").open()
    ]
    rows = summarize(records)
    path = Path("results/circuit_measurement_summary.csv")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    lines = []
    for r in rows:
        lines.append(
            " & ".join(
                [
                    r["family"].capitalize(),
                    str(r["n"]),
                    f"{100 * r['original_hit']:.2f}",
                    f"{100 * r['optimized_hit']:.2f}",
                    f"{r['hit_ratio']:.2f}",
                    f"{r['original_gates']:.0f}",
                    f"{r['optimized_gates']:.0f}",
                    f"{r['efficiency_ratio']:.2f} [{r['efficiency_lo']:.2f}, {r['efficiency_hi']:.2f}]",
                ]
            )
            + " \\\\"
        )
        print(
            r["family"],
            r["n"],
            "hit ratio",
            *(round(r["hit_" + t], 3) for t in ("ratio", "lo", "hi")),
            "efficiency ratio",
            *(round(r["efficiency_" + t], 3) for t in ("ratio", "lo", "hi")),
            "weighted",
            round(r["weighted_efficiency_ratio"], 3),
            "wins",
            r["hit_eff_improved"],
        )
    Path("sections/table_circuit_measurements.tex").write_text(
        "\n".join(lines) + "\n\\bottomrule\n"
    )
    example = json.loads(Path("results/circuit_example/instance.json").read_text())
    for arm in ("original", "optimized"):
        a = example[arm]
        x = int(a["best_assignment"], 2)
        raw = [
            int(xp)
            for xp, cnt in a["raw_syndrome_counts"].items()
            if cnt > 0 and recover(int(xp), a["path"]) == x
        ]
        assert len(raw) == 1
        print(
            arm,
            format(raw[0], f"0{example['n']}b"),
            a["best_assignment"],
            a["measured"][str(x)],
        )
    assert len(records) == sum(r["instances"] for r in rows)


if __name__ == "__main__":
    main()
