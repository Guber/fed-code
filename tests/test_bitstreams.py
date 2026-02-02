import random

from fl_compression.bitstream import BitWriter, BitReader


def _write_then_read_bits(pairs):
    bw = BitWriter()
    for value, nbits in pairs:
        bw.write_bits(value, nbits)
    data = bw.finish()

    br = BitReader(data)
    out = []
    for value, nbits in pairs:
        got = br.read_bits(nbits)
        out.append((got, nbits))
    return out, bw.bits_written

def test_bitwriter_bitreader_basic_patterns():
    pairs = [
        (0b1, 1),
        (0b0, 1),
        (0b1010, 4),
        (0b11111111, 8),
        (0b110011001100, 12),
        (0b0, 3),
    ]
    out, bits_written = _write_then_read_bits(pairs)
    assert bits_written == sum(n for _, n in pairs)
    for (got, nbits), (val, _) in zip(out, pairs):
        assert got == val

def test_bitwriter_cross_byte_boundaries():
    pairs = [(random.getrandbits(n), n) for n in [1, 7, 3, 10, 5, 9, 2, 16, 6]]
    out, bits_written = _write_then_read_bits(pairs)
    assert bits_written == sum(n for _, n in pairs)
    for (got, _), (val, _) in zip(out, pairs):
        assert got == val

def test_bitwriter_empty_finish():
    bw = BitWriter()
    data = bw.finish()
    assert data == b""
    assert bw.bits_written == 0

def test_bitreader_truncation_returns_none():
    br = BitReader(b"")  # no bytes
    assert br.read_bit() is None
    assert br.read_bits(1) is None
