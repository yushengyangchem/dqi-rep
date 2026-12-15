"""Common candidate pools of invertible one- and multi-row transformations."""

from itertools import combinations

from dqi import transform
from reversible import set_bits


def native_columns(rng, n, m, width=3, family="uniform"):
    if family == "paired":
        if width != 3 or n % 2:
            raise ValueError(
                "Paired ensemble requires even n and three variables per clause"
            )
        choices = [
            (3 << i) | (1 << j)
            for i in range(0, n, 2)
            for j in range(n)
            if j not in (i, i + 1)
        ]
        return tuple(rng.sample(choices, m))
    if n <= 16:
        choices = [sum(1 << i for i in c) for c in combinations(range(n), width)]
        return tuple(rng.sample(choices, m))
    # Uniform sampling without replacement over all possible clauses.
    seen = set()
    columns = []
    while len(columns) < m:
        col = sum(1 << i for i in rng.sample(range(n), width))
        if col not in seen:
            seen.add(col)
            columns.append(col)
    return tuple(columns)


def propose(rng, columns, n, cap, prefer_sparse):
    """Sample overlapping row pairs, and include other pairs for exploration."""
    moves = []
    for _ in range(8):
        col = rng.choice(columns)
        if col.bit_count() >= 2 and rng.random() < 0.85:
            i, j = rng.sample(set_bits(col), 2)
        else:
            i, j = rng.sample(range(n), 2)
        changed = transform(columns, (i, j))
        if max(c.bit_count() for c in changed) <= cap and changed != columns:
            moves.append((changed, (i, j)))
    if not moves:
        return columns, None
    if prefer_sparse:
        return min(moves, key=lambda item: sum(c.bit_count() for c in item[0]))
    return rng.choice(moves)


def reducing_pairs(columns, n, cap):
    """Enumerate all strict edge-reducing moves over overlapping rows."""
    rows = [0] * n
    full_columns = 0
    for k, col in enumerate(columns):
        if col.bit_count() == cap:
            full_columns |= 1 << k
        for i in set_bits(col):
            rows[i] |= 1 << k
    pairs = set()
    for col in columns:
        for i, j in combinations(set_bits(col), 2):
            pairs.add((i, j))
            pairs.add((j, i))
    gains = []
    for i, j in sorted(pairs):
        gain = 2 * (rows[i] & rows[j]).bit_count() - rows[j].bit_count()
        if gain <= 0:
            continue
        if not (rows[j] & ~rows[i] & full_columns):
            gains.append((gain, (i, j)))
    return sorted(gains, key=lambda item: (-item[0], item[1]))


def paired_basis(columns, n):
    """Use the known disjoint pairs of the paired-clause ensemble."""
    path = []
    for i in range(0, n, 2):
        shared = sum((c & (3 << i)) == (3 << i) for c in columns)
        singletons = [
            sum((c & (3 << i)) == (1 << j) for c in columns) for j in (i, i + 1)
        ]
        source = i + int(singletons[1] < singletons[0])
        if shared > min(singletons):
            path.append((i + (source == i), source))
    changed = columns
    for move in path:
        changed = transform(changed, move)
    assert sum(c.bit_count() for c in changed) <= 5 * len(columns) / 2
    assert all(2 <= c.bit_count() <= 4 for c in changed)
    return changed, tuple(path)


def candidate_pool(rng, columns, n, walks=24, depth=8, cap=5, guided=False):
    pool = {columns: ()}
    if n <= 16:
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                changed = transform(columns, (i, j))
                if max(c.bit_count() for c in changed) <= cap:
                    pool.setdefault(changed, ((i, j),))
    else:
        for _ in range(48):
            changed, move = propose(rng, columns, n, cap, rng.random() < 0.5)
            if move is not None:
                pool.setdefault(changed, (move,))
    checkpoints = {2, 4, 8, 16, 32, depth}
    for walk in range(walks):
        state = columns
        path = ()
        for step in range(1, depth + 1):
            state, move = propose(rng, state, n, cap, walk % 2 == 0)
            if move is not None:
                path += (move,)
            if step in checkpoints:
                pool.setdefault(state, path)
    if guided:
        # Multiple structural descents, including one deterministic steepest
        # descent. All selectors see the same candidates.
        for walk in range(4):
            state = columns
            path = ()
            for step in range(1, n // 2 + 1):
                improving = reducing_pairs(state, n, cap)
                if not improving:
                    break
                _, move = improving[0] if walk == 0 else rng.choice(improving[:8])
                state = transform(state, move)
                path += (move,)
                if step in (1, 2, 4, 8, 16, 32, 64, 128):
                    pool.setdefault(state, path)
            pool.setdefault(state, path)
    return list(pool.items())
