"""
Elias gamma and delta bit-level integer coders.

Provides low-level write/read primitives operating on BitWriter / BitReader.
Values must be positive integers (x >= 1).
"""
from __future__ import annotations
from typing import Optional
from fl_compression.bitstream import BitWriter, BitReader


def elias_gamma_write(bw: BitWriter, x: int) -> None:
    """
    Write a positive integer using Elias-gamma coding.

    Requires x >= 1.
    """
    if x <= 0:
        raise ValueError("Elias gamma requires x >= 1")
    n = x.bit_length() - 1
    bw.write_bits(0, n)      # n zeros
    bw.write_bits(x, n + 1)  # x in (n+1) bits

def elias_gamma_read(br: BitReader) -> Optional[int]:
    """
    Read an Elias-gamma coded integer.

    Returns None if the bitstream ends prematurely.
    """
    zeros = 0
    while True:
        b = br.read_bit()
        if b is None:
            return None
        if b == 0:
            zeros += 1
        else:
            break
    tail = br.read_bits(zeros)
    if tail is None:
        return None
    return (1 << zeros) | tail

def elias_delta_write(bw: BitWriter, x: int) -> None:
    """
    Write a positive integer using Elias-delta coding.

    Requires x >= 1.
    """
    if x <= 0:
        raise ValueError("Elias delta requires x >= 1")
    n = x.bit_length()
    elias_gamma_write(bw, n)
    lower = x ^ (1 << (n - 1))
    bw.write_bits(lower, n - 1)

def elias_delta_read(br: BitReader) -> Optional[int]:
    """
    Read an Elias-delta coded integer.

    Returns None if the bitstream ends prematurely.
    """
    n = elias_gamma_read(br)
    if n is None or n <= 0:
        return None
    lower = br.read_bits(n - 1)
    if lower is None:
        return None
    return (1 << (n - 1)) | lower
