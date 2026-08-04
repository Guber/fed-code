"""
Unsigned LEB128 / varint coders.

Supports:
- standard byte-aligned LEB128 (7 payload bits per byte), and
- a bit-packed varint variant with configurable payload_bits in [1..7].
"""
from typing import Tuple
from fl_compression.bitstream import BitReader, BitWriter



def leb128_encode_unsigned(u: int) -> bytes:
    """Encode an unsigned integer using standard (byte-aligned) LEB128."""
    if u < 0:
        raise ValueError("LEB128 unsigned expects u >= 0")
    out = bytearray()
    while True:
        byte = u & 0x7F
        u >>= 7
        if u != 0:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)

def leb128_decode_unsigned(data: bytes, offset: int) -> Tuple[int, int]:
    """Decode one unsigned LEB128 value starting at byte offset; returns (value, next_offset)."""
    shift = 0
    result = 0
    while True:
        if offset >= len(data):
            raise ValueError("Truncated LEB128 data")
        b = data[offset]
        offset += 1
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
        if shift > 63 * 2:
            raise ValueError("LEB128 too long / overflow")
    return result, offset


def varint_codeword_bits(u: int, payload_bits: int, byte_aligned: bool) -> int:
    """
    Return codeword length in bits for one unsigned integer.

    byte_aligned=True  -> standard LEB128 (8 bits per group, 7 payload bits).
    byte_aligned=False -> bit-packed groups of (1 continuation bit + payload_bits).
    """
    if u < 0:
        raise ValueError("varint_codeword_bits expects u >= 0")
    if payload_bits <= 0:
        raise ValueError("payload_bits must be >= 1")
    if byte_aligned and payload_bits != 7:
        raise ValueError("byte_aligned=True requires payload_bits=7")

    # number of payload groups needed
    groups = 1
    x = u >> payload_bits
    while x != 0:
        groups += 1
        x >>= payload_bits

    return groups * (8 if byte_aligned else (payload_bits + 1))


def varint_encode_unsigned_exact(
    u: int,
    payload_bits: int = 7,
    byte_aligned: bool = True,
) -> Tuple[bytes, int]:
    """
    Encode one unsigned integer and return (payload_bytes, valid_bits).

    - byte_aligned=True with payload_bits=7: classic LEB128, valid_bits is multiple of 8.
    - byte_aligned=False: bit-packed, valid_bits is exact codeword length in bits.
    """
    if u < 0:
        raise ValueError("varint unsigned expects u >= 0")
    if payload_bits <= 0 or payload_bits >= 8:
        raise ValueError("payload_bits must be in [1..7]")
    if byte_aligned and payload_bits != 7:
        raise ValueError("byte_aligned=True requires payload_bits=7")

    if byte_aligned:
        out = leb128_encode_unsigned(u)
        return out, len(out) * 8

    bw = BitWriter()
    groups = 0
    mask = (1 << payload_bits) - 1

    while True:
        chunk = u & mask
        u >>= payload_bits
        cont = 1 if u != 0 else 0
        bw.write_bits(cont, 1)
        bw.write_bits(chunk, payload_bits)
        groups += 1
        if cont == 0:
            break

    return bw.finish(), groups * (payload_bits + 1)


def varint_encode_unsigned(u: int, payload_bits: int = 7, byte_aligned: bool = True) -> bytes:
    """
    Encode one unsigned integer using either LEB128 or bit-packed varint.

    If payload_bits==7 and byte_aligned==True, encoding is identical to LEB128.
    Otherwise uses bit-packed groups: [cont:1][chunk:payload_bits] (LSB chunk first).
    """
    if u < 0:
        raise ValueError("varint unsigned expects u >= 0")
    if payload_bits <= 0 or payload_bits >= 8:
        raise ValueError("payload_bits must be in [1..7]")
    if byte_aligned and payload_bits != 7:
        raise ValueError("byte_aligned=True requires payload_bits=7")

    data, _ = varint_encode_unsigned_exact(u, payload_bits, byte_aligned)
    return data


def varint_decode_unsigned(data: bytes, offset: int, payload_bits: int = 7, byte_aligned: bool = True) -> Tuple[int, int]:
    """
    Decode one unsigned varint starting at byte offset; returns (value, next_offset).

    If payload_bits==7 and byte_aligned==True, decoding is standard LEB128.
    In bit-packed mode, the reader consumes bits and next_offset is advanced in bytes.
    """
    if payload_bits <= 0 or payload_bits >= 8:
        raise ValueError("payload_bits must be in [1..7]")
    if byte_aligned and payload_bits != 7:
        raise ValueError("byte_aligned=True requires payload_bits=7")

    if payload_bits == 7 and byte_aligned:
        return leb128_decode_unsigned(data, offset)

    # Bit-packed: create a reader at byte offset and consume bits
    br = BitReader(data[offset:])
    shift = 0
    result = 0
    while True:
        cont = br.read_bits(1)
        if cont is None:
            raise ValueError("Truncated varint data (cont)")
        chunk = br.read_bits(payload_bits)
        if chunk is None:
            raise ValueError("Truncated varint data (chunk)")
        result |= (chunk << shift)
        shift += payload_bits
        if cont == 0:
            break

        # basic safety guard against runaway
        if shift > 4096:
            raise ValueError("Varint too long / overflow")

    # Convert bits consumed into updated byte offset
    bytes_consumed = br._idx  # BitReader advances _idx when it pulls new bytes
    # br._idx counts bytes read from the sliced buffer
    return result, offset + bytes_consumed


def varint_decode_unsigned_exact(
    data: bytes,
    valid_bits: int,
    payload_bits: int = 7,
    byte_aligned: bool = True,
) -> int:
    """
    Decode one unsigned integer from a payload with known valid bit length.

    - byte_aligned=True with payload_bits=7: classic LEB128, data must have valid_bits % 8 == 0.
    - byte_aligned=False: bit-packed, consumes exactly valid_bits bits.
    """
    if payload_bits <= 0 or payload_bits >= 8:
        raise ValueError("payload_bits must be in [1..7]")
    if byte_aligned and payload_bits != 7:
        raise ValueError("byte_aligned=True requires payload_bits=7")

    if byte_aligned:
        if valid_bits % 8 != 0:
            raise ValueError("byte_aligned mode requires valid_bits to be a multiple of 8")
        expected_bytes = valid_bits // 8
        if len(data) < expected_bytes:
            raise ValueError("Truncated varint data")
        value, next_offset = leb128_decode_unsigned(data[:expected_bytes], 0)
        if next_offset * 8 != valid_bits:
            raise ValueError("valid_bits does not match LEB128 payload length")
        return value

    br = BitReader(data)
    shift = 0
    result = 0
    bits_read = 0

    while True:
        if bits_read + 1 > valid_bits:
            raise ValueError("Truncated varint data (continuation bit)")
        cont = br.read_bits(1)
        if cont is None:
            raise ValueError("Truncated varint data (continuation bit)")
        bits_read += 1

        if bits_read + payload_bits > valid_bits:
            raise ValueError("Truncated varint data (payload chunk)")
        chunk = br.read_bits(payload_bits)
        if chunk is None:
            raise ValueError("Truncated varint data (payload chunk)")
        bits_read += payload_bits

        result |= (chunk << shift)
        shift += payload_bits

        if cont == 0:
            break

        if shift > 4096:
            raise ValueError("Varint too long / overflow")

    if bits_read != valid_bits:
        raise ValueError("Extra padding/data present beyond codeword")

    return result


def varint_encode_unsigned_stream(
    values: list[int],
    payload_bits: int,
) -> bytes:
    """
    Encode a stream of unsigned integers in bit-packed varint format.

    Values are concatenated with no byte alignment between integers; only the final
    BitWriter padding applies.
    """
    if payload_bits <= 0 or payload_bits >= 8:
        raise ValueError("payload_bits must be in [1..7] for bit-packed mode")

    bw = BitWriter()
    mask = (1 << payload_bits) - 1

    for u0 in values:
        u = int(u0)
        if u < 0:
            raise ValueError("unsigned varint cannot encode negative values")
        while True:
            chunk = u & mask
            u >>= payload_bits
            cont = 1 if u != 0 else 0
            bw.write_bits(cont, 1)
            bw.write_bits(chunk, payload_bits)
            if cont == 0:
                break

    return bw.finish()

def varint_decode_unsigned_stream(
    data: bytes,
    count: int,
    payload_bits: int = 7,
    byte_aligned: bool = True,
) -> list[int]:
    """
    Decode `count` unsigned integers from a varint stream.

    - byte_aligned=True uses standard LEB128 (payload_bits must be 7).
    - byte_aligned=False decodes the bit-packed variant.
    """

    if byte_aligned:
        # Classic LEB128 (payload_bits must be 7)
        if payload_bits != 7:
            raise ValueError("byte_aligned varint requires payload_bits=7 (LEB128)")

        out: list[int] = []
        off = 0
        n = len(data)

        for _ in range(count):
            if off >= n:
                break

            shift = 0
            val = 0

            while True:
                if off >= n:
                    # truncated stream: return what we have
                    return out
                b = data[off]
                off += 1

                val |= (b & 0x7F) << shift
                if (b & 0x80) == 0:
                    break
                shift += 7

                # Safety: prevent infinite loop on malformed input
                if shift > 63:  # supports up to 64-bit values safely
                    raise ValueError("LEB128 decode overflow / malformed input")

            out.append(val)

        return out
    else:
        if payload_bits <= 0 or payload_bits >= 8:
            raise ValueError("payload_bits must be in [1..7] for bit-packed mode")

        br = BitReader(data)
        out: list[int] = []
        mask = (1 << payload_bits) - 1

        for _ in range(count):
            shift = 0
            u = 0
            while True:
                cont = br.read_bits(1)
                if cont is None:
                    return out
                chunk = br.read_bits(payload_bits)
                if chunk is None:
                    return out

                u |= (int(chunk) & mask) << shift
                shift += payload_bits

                if cont == 0:
                    break

            out.append(u)

        return out