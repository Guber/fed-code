"""
Golomb-Rice integer coding utilities.

Provides fixed-k and adaptive Golomb-Rice encoders operating on unsigned
integer streams using BitWriter / BitReader.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, List
from fl_compression.bitstream import BitWriter, BitReader


def golomb_rice_write(bw: BitWriter, u: int, k: int) -> None:
    """ Write one unsigned integer using Golomb-Rice coding with parameter k. """
    if u < 0:
        raise ValueError("Golomb-Rice requires non-negative u")
    if k < 0:
        raise ValueError("k must be >= 0")
    q = u >> k
    r = u & ((1 << k) - 1) if k > 0 else 0
    for _ in range(q):
        bw.write_bits(1, 1)
    bw.write_bits(0, 1)
    if k > 0:
        bw.write_bits(r, k)

def golomb_rice_read(br: BitReader, k: int) -> Optional[int]:
    """
    Read one Golomb-Rice coded unsigned integer.

    Returns None if the bitstream ends prematurely.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    q = 0
    while True:
        b = br.read_bit()
        if b is None:
            return None
        if b == 1:
            q += 1
        else:
            break
    r = 0
    if k > 0:
        rb = br.read_bits(k)
        if rb is None:
            return None
        r = rb
    return (q << k) | r


@dataclass
class AdaptiveGRState:
    """
    State for adaptive Golomb-Rice coding.

    Tracks the current k parameter using a smoothed average magnitude.
    """
    k: int
    avg: float
    smoothing: int

def agr_update(st: AdaptiveGRState, value_u: int) -> None:
    """ Update adaptive Golomb-Rice state based on the next unsigned value. """
    st.avg = ((st.smoothing - 1) * st.avg + float(value_u)) / float(st.smoothing)
    st.k = max(0, int(math.floor(math.log2(st.avg + 1e-6))))

def adaptive_golomb_rice_encode(values_u: List[int], init_k: int = 4, smoothing: int = 12) -> bytes:
    """ Encode a stream of unsigned integers using adaptive Golomb-Rice coding. """
    st = AdaptiveGRState(k=init_k, avg=0.0, smoothing=smoothing)
    bw = BitWriter()
    for u in values_u:
        golomb_rice_write(bw, u, st.k)
        agr_update(st, u)
    return bw.finish()

def adaptive_golomb_rice_decode(data: bytes, count: int, init_k: int = 4, smoothing: int = 12) -> List[int]:
    """ Decode a stream of adaptively Golomb-Rice coded unsigned integers. """
    st = AdaptiveGRState(k=init_k, avg=0.0, smoothing=smoothing)
    br = BitReader(data)
    out: List[int] = []
    for _ in range(count):
        u = golomb_rice_read(br, st.k)
        if u is None:
            break
        out.append(u)
        agr_update(st, u)
    return out
