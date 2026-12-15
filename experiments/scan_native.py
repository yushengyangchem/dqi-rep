"""Exact elementary row-addition statistics for the DQI reference instance.

Pass the published xortools.tar.gz archive from Zenodo 16741169.
The scan keeps the original rows fixed throughout.
"""

import argparse
import json
import tarfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

MEMBER = "xortools/20240812_instance/m50000n31216.tsv"
EXPECTED_SHA256 = "b392a4c9f9c86e926ee8982743c5574a129bd48da66eda4ad1604303864ba70b"


def scan(path):
    with tarfile.open(path, "r:gz") as archive:
        raw = archive.extractfile(MEMBER).read()
    digest = sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Unexpected instance hash: {digest}")
    lines = raw.splitlines()
    n, m = map(int, lines[0].split())
    columns = [tuple(map(int, line.split()[1:])) for line in lines[1:]]
    assert len(columns) == m
    rows = [[] for _ in range(n)]
    for j, col in enumerate(columns):
        assert len(set(col)) == len(col)
        for i in col:
            rows[i].append(j)
    improving = neutral = cycles4 = 0
    best = [0] * n
    for source, support in enumerate(rows):
        overlap = Counter()
        for j in support:
            overlap.update(columns[j])
        if not support:
            neutral += n - 1
        for target, count in overlap.items():
            if target == source:
                continue
            gain = 2 * count - len(support)
            improving += gain > 0
            neutral += gain == 0
            best[target] = max(best[target], gain)
            if target > source:
                cycles4 += count * (count - 1) // 2
    return {
        "archive_member": MEMBER,
        "sha256": digest,
        "n": n,
        "m": m,
        "nnz": sum(map(len, columns)),
        "directed_row_pairs": n * (n - 1),
        "improving": improving,
        "neutral": neutral,
        "max_saving": max(best),
        "sum_independent_savings": sum(best),
        "cycles4": cycles4,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/native_scan.json"))
    args = parser.parse_args()
    result = scan(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
