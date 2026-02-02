"""
Helpers for packing and unpacking ternary tensors into 2-bit streams.
"""

from __future__ import annotations

import torch


def _pack_ternary_2bit(t: torch.Tensor) -> bytes:
    """
    Pack an int8 tensor containing only values in {-1, 0, +1} into 2 bits/value.
    Encoding: -1 -> 0b00, 0 -> 0b01, +1 -> 0b10 (0b11 unused).
    Packs 4 values per byte (little-endian within each byte: lowest index in lowest bits).
    """
    flat = t.contiguous().view(-1)

    # Map {-1,0,+1} -> {0,1,2}
    v = flat.to(torch.int16)
    codes = torch.empty(v.numel(), dtype=torch.uint8)
    codes[v == -1] = 0
    codes[v == 0] = 1
    codes[v == 1] = 2

    # Convert to python list for simple packing loop (fast enough for now)
    clist = codes.tolist()
    out = bytearray((len(clist) + 3) // 4)
    for i, c in enumerate(clist):
        out[i // 4] |= (c & 0x3) << ((i % 4) * 2)
    return bytes(out)


def _unpack_ternary_2bit(data: bytes, n: int) -> torch.Tensor:
    """
    Unpack 2-bit packed ternary codes into int8 values in {-1, 0, +1}.
    Decoding: 0b00 -> -1, 0b01 -> 0, 0b10 -> +1, 0b11 -> 0 (fallback).
    """
    out = torch.empty(n, dtype=torch.int8)
    for i in range(n):
        b = data[i // 4]
        code = (b >> ((i % 4) * 2)) & 0x3
        if code == 0:
            out[i] = -1
        elif code == 2:
            out[i] = 1
        else:
            out[i] = 0
    return out