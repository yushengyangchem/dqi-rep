"""Extract the XOR clauses of the published synthetic automotive ILP.

Upstream: https://github.com/BCG-X-Official/dqi
Revision: 8456eaddb0033fa703c169c19ff264b51ccd0711
Uses the upstream pure-Python gadget encoder; assembles rows with Python
instead of the upstream NumPy/SymPy matrix and distance calculations.
"""

import argparse
import ast
import json
import runpy
from hashlib import sha256
from pathlib import Path

REVISION = "8456eaddb0033fa703c169c19ff264b51ccd0711"


def encode(source):
    encoding = source / "encoding_F2.py"
    generator = source / "generate_B.py"
    formulation = source / "milp_formulation.json"
    namespace = runpy.run_path(str(encoding))
    # Import the encoder function without optional plotting dependencies.
    tree = ast.parse(generator.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "generate_F2_instance"
    )
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(generator), "exec"),
        namespace,
    )
    generate = namespace["generate_F2_instance"]
    data = json.loads(formulation.read_text())
    objective = data["objective"]
    # Upstream uses strict constraints and calls the objective comparator
    # with lower bound beta + 1. Our thresholds store that lower bound itself.
    optimum = max(
        sum(c for i, c in enumerate(objective) if mask & (1 << i))
        for mask in range(1 << len(objective))
        if all(
            sum(c for i, c in enumerate(row) if mask & (1 << i)) < b
            for row, b in zip(data["constraints"], data["constraints_rhs"])
        )
    )
    thresholds = [int(optimum * f / 10) for f in (7, 9, 10)]
    common = [f"x_{i}_({i})" for i in range(len(objective))]
    records = []
    for threshold in thresholds:
        clauses = []
        rhs = []
        all_names = common.copy()
        maximum = 0
        specs = [
            (a, b, "<") for a, b in zip(data["constraints"], data["constraints_rhs"])
        ]
        specs.append((objective, threshold, ">="))
        for k, (a, b, relation) in enumerate(specs):
            rows, signs, manager, bound = generate(a, b, relation)
            maximum += bound
            all_names.extend(
                name + f"_{k}" for name in manager.vars if name not in common
            )
            clauses.extend(
                [name if name in common else name + f"_{k}" for name in row]
                for row in rows
            )
            rhs.extend(signs)
        used = {name for clause in clauses for name in clause}
        names = [name for name in all_names if name in used]
        index = {name: i for i, name in enumerate(names)}
        assert len(index) == len(names) == len(used)
        columns = [sum(1 << index[name] for name in row) for row in clauses]
        v = sum(int(bit) << j for j, bit in enumerate(rhs))
        records.append(
            {
                "threshold": threshold,
                "n": len(names),
                "m": len(columns),
                "columns": [hex(col) for col in columns],
                "target": hex(v),
                "encoder_satisfaction_bound": maximum,
                "variable_names": names,
            }
        )
    return {
        "revision": REVISION,
        "strict_constraint_optimum": optimum,
        "source_sha256": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in (encoding, generator, formulation)
        },
        "instances": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("third-party/industrial-dqi"))
    p.add_argument(
        "--output", type=Path, default=Path("results/industrial_instances.json")
    )
    args = p.parse_args()
    data = encode(args.source)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print("Strict-constraint objective optimum:", data["strict_constraint_optimum"])
    for r in data["instances"]:
        cols = [int(c, 16) for c in r["columns"]]
        print(
            r["threshold"],
            r["n"],
            r["m"],
            max(c.bit_count() for c in cols),
            sum(c.bit_count() for c in cols),
            len(cols) - len(set(cols)),
            sum(c == 0 for c in cols),
        )
