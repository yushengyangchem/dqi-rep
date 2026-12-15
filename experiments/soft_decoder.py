"""Native fixed-point min-sum and a Python wrapper for syndrome queries."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

from reversible import set_bits


@lru_cache(maxsize=1)
def library():
    path = Path(__file__).resolve().parents[1] / "build" / "minsum.so"
    lib = ct.CDLL(str(path))
    integer_pointer = ct.POINTER(ct.c_int)
    lib.create_decoder.argtypes = (
        [ct.c_int] * 3 + [integer_pointer, integer_pointer] + [ct.c_int] * 5
    )
    lib.create_decoder.restype = ct.c_void_p
    lib.decode_syndrome.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_void_p]
    lib.decode_syndrome.restype = None
    lib.destroy_decoder.argtypes = [ct.c_void_p]
    lib.destroy_decoder.restype = None
    return lib


class MinSumDecoder:
    def __init__(self, columns, n, rounds=8, prior=4, clip=32, scale=(1, 1)):
        if not (rounds > 0 and 0 < prior <= clip and 0 < scale[0] <= scale[1]):
            raise ValueError("Invalid min-sum parameters")
        checks, variables = [], []
        for j, col in enumerate(columns):
            for i in set_bits(col):
                checks.append(i)
                variables.append(j)
        self.lib = library()
        size = len(checks)
        self.handle = self.lib.create_decoder(
            n,
            len(columns),
            size,
            (ct.c_int * size)(*checks),
            (ct.c_int * size)(*variables),
            rounds,
            prior,
            clip,
            *scale,
        )
        self.syndrome_bytes = (n + 7) // 8
        self.error = ct.create_string_buffer((len(columns) + 7) // 8)

    def __call__(self, syndrome):
        self.lib.decode_syndrome(
            self.handle, syndrome.to_bytes(self.syndrome_bytes, "little"), self.error
        )
        return int.from_bytes(self.error.raw, "little")

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.destroy_decoder(self.handle)
            self.handle = None
