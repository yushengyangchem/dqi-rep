"""Pointwise paired uncertainty for the three related industrial instances."""

import csv
import json
from pathlib import Path
from random import Random
from statistics import mean

from dqi import shell_weights, transform
from moments import amplitudes_for, estimate_moments, sample_bank
from soft_decoder import MinSumDecoder
from summarize_multistep import latex_line, ratio_interval


def intervals(differences):
    rng = Random(12937)
    draws = sorted(
        mean(rng.choices(differences, k=len(differences))) for _ in range(4000)
    )
    return mean(differences), draws[100], draws[3900]


def summary(instance, record):
    n, m, ell, seed = (record[k] for k in ("n", "m", "ell", "seed"))
    cols = tuple(int(c, 16) for c in instance["columns"])
    v = int(instance["target"], 16)
    w, amps = shell_weights(m, ell), amplitudes_for(m, ell)
    bank = sample_bank(Random(seed + 300000), m, w, record["validation_count"])
    blocks = [bank[i : i + 500] for i in range(0, len(bank), 500)]
    arms = {}
    for method in ("original", "sparse"):
        c = record["candidates"][record["selected"][method]]
        h = cols
        for move in c["path"]:
            h = transform(h, move)
        assert sum(col.bit_count() for col in h) == c["resources"]["nnz"]
        params = c["soft"]["parameters"]
        soft = MinSumDecoder(
            h, n, rounds=8, prior=params["prior"], scale=params["scale"]
        )
        bp = [estimate_moments(h, n, 3, v, amps, b) for b in blocks]
        ms = [estimate_moments(h, n, 8, v, amps, b, decode=soft) for b in blocks]
        for key in ("acceptance", "j", "power"):
            assert abs(mean(x[key] for x in bp) - c["validation"][key]) < 1e-10
            assert abs(mean(x[key] for x in ms) - c["soft"]["validation"][key]) < 1e-10
        arms[method] = (c, bp, ms)
    a, bp_a, ms_a = arms["original"]
    h, bp_h, ms_h = arms["sparse"]
    ga, gh = a["resources"]["core"], h["resources"]["core"]
    ratio, lo, hi = ratio_interval(
        [b["j"] / gh for b in bp_h], [b["j"] / ga for b in bp_a]
    )
    bp_delta, bp_lo, bp_hi = intervals([y["j"] - x["j"] for x, y in zip(bp_a, bp_h)])
    delta, dlo, dhi = intervals(
        [y["acceptance"] - x["acceptance"] for x, y in zip(ms_a, ms_h)]
    )
    mdelta, mlo, mhi = intervals([y["j"] - x["j"] for x, y in zip(ms_a, ms_h)])
    return {
        "threshold": record["threshold"],
        "nnz_A": a["resources"]["nnz"],
        "nnz_H": h["resources"]["nnz"],
        "G_A": ga,
        "G_H": gh,
        "bp_acc_A": mean(b["acceptance"] for b in bp_a),
        "bp_acc_H": mean(b["acceptance"] for b in bp_h),
        "bp_J_ratio": ratio,
        "bp_J_ratio_lo": lo,
        "bp_J_ratio_hi": hi,
        "bp_J_A": mean(b["j"] for b in bp_a),
        "bp_J_H": mean(b["j"] for b in bp_h),
        "bp_J_delta": bp_delta,
        "bp_J_delta_lo": bp_lo,
        "bp_J_delta_hi": bp_hi,
        "ms_acc_A": mean(b["acceptance"] for b in ms_a),
        "ms_acc_H": mean(b["acceptance"] for b in ms_h),
        "ms_acc_delta": delta,
        "ms_acc_delta_lo": dlo,
        "ms_acc_delta_hi": dhi,
        "ms_J_A": mean(b["j"] for b in ms_a),
        "ms_J_H": mean(b["j"] for b in ms_h),
        "ms_J_delta": mdelta,
        "ms_J_delta_lo": mlo,
        "ms_J_delta_hi": mhi,
    }


def write_table(rows):
    def estimate(row, key, scale=1, *, align_signs=False):
        values = [f"{row[key + suffix] * scale:.2f}" for suffix in ("", "_lo", "_hi")]
        if align_signs:
            values = [
                value if value.startswith("-") else rf"\phantom{{-}}{value}"
                for value in values
            ]
        point, lo, hi = values
        return rf"\({point}\;[{lo},{hi}]\)"

    text = ""
    for row in rows:
        text += latex_line(
            [
                str(row["threshold"]),
                rf"\({row['G_A']}\to {row['G_H']}\)",
                rf"\({row['bp_acc_A']:.3f}\to {row['bp_acc_H']:.3f}\)",
                estimate(row, "bp_J_ratio"),
                estimate(row, "bp_J_delta", 1000, align_signs=True),
            ]
        )
    text += "\\midrule\n"
    text += latex_line([r"\multicolumn{5}{@{}l}{\textbf{Min-sum}}"])
    text += latex_line(
        [
            "Threshold",
            "",
            r"\(P_{\rm acc}(A)\to P_{\rm acc}(H)\)",
            r"\(\Delta P_{\rm acc}\) (pp)",
            r"\(10^3\Delta J\)",
        ]
    )
    text += "\\midrule\n"
    for row in rows:
        text += latex_line(
            [
                str(row["threshold"]),
                "",
                rf"\({row['ms_acc_A']:.3f}\to {row['ms_acc_H']:.3f}\)",
                estimate(row, "ms_acc_delta", 100),
                estimate(row, "ms_J_delta", 1000, align_signs=True),
            ]
        )
    Path("sections/table_industrial.tex").write_text(text + "\\bottomrule\n")


if __name__ == "__main__":
    instances = {
        r["threshold"]: r
        for r in json.loads(Path("results/industrial_instances.json").read_text())[
            "instances"
        ]
    }
    rows = []
    for line in Path("results/industrial_results.jsonl").read_text().splitlines():
        record = json.loads(line)
        row = summary(instances[record["threshold"]], record)
        rows.append(row)
        print(row, flush=True)
    with Path("results/industrial_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_table(rows)
