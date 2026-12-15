"""Syndrome-only estimators for DQI objective moments."""

from dataclasses import dataclass
from math import comb, sqrt

from dqi import shell_weights, syndrome


class BP1Decoder:
    """Same synchronous all-neighbors rule as dqi.bp1, with bitset tables."""

    def __init__(self, columns, n, rounds):
        self.columns = columns
        self.rounds = rounds
        self.active = sum(1 << j for j, col in enumerate(columns) if col)
        rows = [0] * n
        for j, col in enumerate(columns):
            while col:
                bit = col & -col
                rows[bit.bit_length() - 1] |= 1 << j
                col ^= bit
        self.blocks = []
        for offset in range(0, n, 8):
            block = rows[offset : offset + 8]
            full = (1 << len(block)) - 1
            unions = [0] * (full + 1)
            for mask in range(1, full + 1):
                bit = mask & -mask
                unions[mask] = unions[mask ^ bit] | block[bit.bit_length() - 1]
            self.blocks.append(
                (
                    offset,
                    full,
                    [self.active & ~unions[full ^ mask] for mask in range(full + 1)],
                )
            )

    def __call__(self, z):
        estimate = 0
        for _ in range(self.rounds):
            if not z:
                break
            flip = self.active
            for offset, mask, table in self.blocks:
                flip &= table[(z >> offset) & mask]
                if not flip:
                    break
            if not flip:
                break
            estimate ^= flip
            z ^= syndrome(self.columns, flip)
        return estimate


def random_error(rng, m, k):
    return sum(1 << j for j in rng.sample(range(m), k))


def random_shift(rng, m, power):
    """XOR of power independent clause indices, each included with probability 1/2."""
    mask = 0
    for _ in range(power):
        j = rng.randrange(m)
        if rng.getrandbits(1):
            mask ^= 1 << j
    return mask


@dataclass(frozen=True)
class Sample:
    error: int
    other: int
    bit_shift: int
    power_shift: int


def sample_bank(rng, m, weights, count, power=4):
    layers = rng.choices(
        range(len(weights)), weights=[w * w for w in weights], k=2 * count
    )
    return [
        Sample(
            random_error(rng, m, layers[2 * i]),
            random_error(rng, m, layers[2 * i + 1]),
            1 << rng.randrange(m),
            random_shift(rng, m, power),
        )
        for i in range(count)
    ]


def amplitudes_for(m, ell):
    return tuple(w / sqrt(comb(m, k)) for k, w in enumerate(shell_weights(m, ell)))


def shifted_term(columns, decode, target, error, z, shift, amplitudes):
    """Conditional contribution given a successfully recovered starting error."""
    partner_z = z ^ syndrome(columns, shift)
    partner = decode(partner_z)
    k = partner.bit_count()
    if k >= len(amplitudes) or syndrome(columns, partner) != partner_z:
        return 0.0, False
    ratio = amplitudes[k] / amplitudes[error.bit_count()]
    sign = -1 if (target & (error ^ partner ^ shift)).bit_count() % 2 else 1
    return sign * ratio, partner == error ^ shift


def estimate_moments(columns, n, rounds, target, amplitudes, bank, decode=None):
    """Use common random numbers across representations.

    Each moment selector requires at most two decoder calls per sample.
    The acceptance selector uses two independent errors per sample.
    """
    if decode is None:
        decode = BP1Decoder(columns, n, rounds)
    acceptance = acceptance_first = j_sum = avg_j_sum = power_sum = 0.0
    j_square = power_square = 0.0
    layer_total = [0] * len(amplitudes)
    layer_good = [0] * len(amplitudes)
    for sample in bank:
        y = sample.error
        z = syndrome(columns, y)
        success = decode(z) == y
        acceptance_first += success
        other = sample.other
        acceptance += (success + (decode(syndrome(columns, other)) == other)) / 2
        k = y.bit_count()
        layer_total[k] += 1
        layer_good[k] += success
        if not success:
            continue
        value, adjacent = shifted_term(
            columns, decode, target, y, z, sample.bit_shift, amplitudes
        )
        value /= 2
        j_sum += value
        j_square += value * value
        if adjacent:
            avg_j_sum += value  # phase is +1 for a one-bit partner
        if sample.power_shift == 0:
            p_value = 1.0
        else:
            p_value, _ = shifted_term(
                columns, decode, target, y, z, sample.power_shift, amplitudes
            )
        power_sum += p_value
        power_square += p_value * p_value
    count = len(bank)
    p0 = acceptance_first / count
    j = j_sum / count
    power = power_sum / count
    return {
        "acceptance": acceptance / count,
        "acceptance_first": p0,
        "j": j,
        "j_avg": avg_j_sum / count,
        "power": power,
        "j_second": j_square / count,
        "power_second": power_square / count,
        "q": [
            good / total if total else None
            for good, total in zip(layer_good, layer_total)
        ],
        "q_counts": layer_total,
    }
