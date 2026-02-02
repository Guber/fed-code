"""
Small, dependency-light integer mappings used by entropy coders.

Currently includes ZigZag encoding for converting fixed-width signed integers
into non-negative integers suitable for entropy coding.

These utilities are intentionally minimal and self-contained to avoid
circular dependencies with compression methods.
"""
from __future__ import annotations


def zigzag_encode(n: int, width_bits: int) -> int:
    """
    ZigZag-encode a fixed-width signed integer.

    Maps signed values to unsigned so small magnitudes stay near zero.
    `width_bits` enforces correct fixed-width signed behavior.
    """
    sign_shift = width_bits - 1
    # Ensure n behaves like a fixed-width signed integer:
    mask = (1 << width_bits) - 1
    n = n & mask
    # Convert to signed range:
    if n & (1 << sign_shift):
        n = n - (1 << width_bits)
    return (n << 1) ^ (n >> sign_shift)


def zigzag_decode(u: int) -> int:
    """
    Decode a ZigZag-encoded unsigned integer back to signed.
    """
    return (u >> 1) ^ -(u & 1)
