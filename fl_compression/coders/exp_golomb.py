"""
Exp-Golomb integer coding utilities.

Provides order-k Exp-Golomb write/read primitives and a small adaptive-k helper.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional
from fl_compression.bitstream import BitWriter, BitReader


def exp_golomb_write(bw: BitWriter, u: int, k: int) -> None:
    """ Write one unsigned integer using Exp-Golomb coding of order k (k >= 0). """
    if u < 0:
        raise ValueError("Exp-Golomb expects u >= 0")
    if k < 0:
        raise ValueError("k must be >= 0")

    code_num = u + (1 << k)
    n = code_num.bit_length() - 1          # floor(log2(code_num))
    m = n - k                               # number of leading zeros

    # m zeros, then (n+1)-bit code_num (which starts with 1)
    if m > 0:
        bw.write_bits(0, m)
    bw.write_bits(code_num, n + 1)


def exp_golomb_read(br: BitReader, k: int) -> Optional[int]:
    """
    Read one Exp-Golomb coded unsigned integer (order k).

    Returns None if the bitstream ends prematurely.
    """
    if k < 0:
        raise ValueError("k must be >= 0")

    zeros = 0
    while True:
        b = br.read_bit()
        if b is None:
            return None
        if b == 0:
            zeros += 1
        else:
            break

    # n = zeros + k, we already consumed the leading '1' bit of code_num
    n = zeros + k
    tail = br.read_bits(n)
    if tail is None:
        return None

    code_num = (1 << n) | tail
    u = code_num - (1 << k)
    if u < 0:
        # Should never happen unless stream corrupted
        return None
    return u


def exp_golomb_codeword_bits(u: int, k: int) -> int:
    """Return exact codeword length (bits) for Exp-Golomb(u, k)."""
    if u < 0:
        raise ValueError("u must be >= 0")
    if k < 0:
        raise ValueError("k must be >= 0")

    code_num = u + (1 << k)
    n = code_num.bit_length() - 1
    m = n - k
    # m zeros + (n+1) bits payload
    return m + (n + 1)


@dataclass
class AdaptiveEGState:
    """State for adaptive Exp-Golomb coding (tracks running avg and chosen k)."""
    k: int
    avg: float
    smoothing: int
    k_min: int
    k_max: int

def aeg_choose_k_from_avg(avg: float, k_min: int, k_max: int) -> int:
    """
    Heuristic selection of k from running avg magnitude of u.
    - avg ~ typical size of u
    - k ~= floor(log2(avg+1))
    """
    if avg < 0:
        avg = 0.0
    k = int(math.floor(math.log2(avg + 1.0)))  # avg=0 => 0
    if k < k_min:
        k = k_min
    if k > k_max:
        k = k_max
    return k

def aeg_update(st: AdaptiveEGState, u: int) -> None:
    """Update adaptive Exp-Golomb state using the next unsigned value."""
    st.avg = ((st.smoothing - 1) * st.avg + float(u)) / float(st.smoothing)
    st.k = aeg_choose_k_from_avg(st.avg, st.k_min, st.k_max)