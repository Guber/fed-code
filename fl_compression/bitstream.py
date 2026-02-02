"""
Bit-level I/O utilities used by entropy coders (Elias, Rice, Exp-Golomb, etc.).

Provides simple bit-accurate write/read primitives without external dependencies.
Kept intentionally minimal to avoid circular imports and reduce overhead.
"""
from __future__ import annotations
from typing import Optional

# -----------------------------
# Bitstream utilities
# -----------------------------


class BitWriter:
    """
    Bit-level output stream.

    Allows writing arbitrary-length bit fields and produces a byte-aligned
    output buffer. Bits are written MSB-first within each field.
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self._cur = 0
        self._nbits = 0  # number of bits currently in _cur
        self._bits_written = 0  # excludes any padding added by finish()

    def write_bits(self, value: int, nbits: int) -> None:
        """
        Write the lowest `nbits` bits of `value` to the stream (MSB-first).

        Bits are buffered and flushed to the output buffer when a full byte
        is accumulated.
        """
        if nbits < 0:
            raise ValueError("nbits must be >= 0")
        if nbits == 0:
            return

        self._bits_written += nbits
        # write 'nbits' bits from value (most significant first)
        for i in range(nbits - 1, -1, -1):
            bit = (value >> i) & 1
            self._cur = (self._cur << 1) | bit
            self._nbits += 1
            if self._nbits == 8:
                self._buf.append(self._cur & 0xFF)
                self._cur = 0
                self._nbits = 0

    def write_bitstring(self, bits: str) -> None:
        """
        Write a string of '0' and '1' characters as individual bits.
        """
        for ch in bits:
            self.write_bits(1 if ch == "1" else 0, 1)

    def finish(self) -> bytes:
        """
        Finalize the stream and return the written bytes.

        If the current byte is partially filled, it is zero-padded on the
        least-significant side.

        Note: padding bits are NOT counted toward bits_written / tell_bits().
        """
        if self._nbits > 0:
            self._cur <<= (8 - self._nbits)
            self._buf.append(self._cur & 0xFF)
            self._cur = 0
            self._nbits = 0
        return bytes(self._buf)

    def tell_bits(self) -> int:
        """
        Return the number of *non-padding* bits written so far.

        This is useful for measuring exact codeword lengths by taking
        deltas around per-symbol writes:
            b0 = bw.tell_bits()
            write_symbol(...)
            b1 = bw.tell_bits()
            cw_bits = b1 - b0
        """
        return self._bits_written

    @property
    def bits_written(self) -> int:
        """
        Total number of bits written to the stream (excluding padding).
        """
        return self._bits_written


class BitReader:
    """
    Bit-level input stream.

    Reads individual bits or fixed-width bit fields from a byte buffer.
    Bits are read MSB-first within each byte.
    """

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._idx = 0
        self._cur = 0
        self._nbits = 0

    def read_bit(self) -> Optional[int]:
        """
        Read a single bit from the stream.

        Returns:
            0 or 1 if a bit is available, or None if the end of the stream
            has been reached.
        """
        if self._nbits == 0:
            if self._idx >= len(self._data):
                return None
            self._cur = self._data[self._idx]
            self._idx += 1
            self._nbits = 8
        self._nbits -= 1
        return (self._cur >> self._nbits) & 1

    def read_bits(self, nbits: int) -> Optional[int]:
        """
        Read `nbits` bits from the stream and return them as an integer.

        Returns None if insufficient bits remain.
        """
        if nbits < 0:
            raise ValueError("nbits must be >= 0")
        v = 0
        for _ in range(nbits):
            b = self.read_bit()
            if b is None:
                return None
            v = (v << 1) | b
        return v
