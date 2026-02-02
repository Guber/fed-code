import pytest

from fl_compression.mappings import zigzag_encode, zigzag_decode


@pytest.mark.parametrize("width_bits, lo, hi", [
    (8, -128, 127),
    (16, -32768, 32767),
])
def test_zigzag_roundtrip_full_range_small(width_bits, lo, hi):
    for n in range(lo, hi + 1):
        u = zigzag_encode(n, width_bits)
        m = zigzag_decode(u)
        assert m == n

def test_zigzag_known_values_8bit():
    width = 8
    assert zigzag_encode(0, width) == 0
    assert zigzag_encode(-1, width) == 1
    assert zigzag_encode(1, width) == 2
    assert zigzag_encode(-2, width) == 3
    assert zigzag_decode(0) == 0
    assert zigzag_decode(1) == -1
    assert zigzag_decode(2) == 1
    assert zigzag_decode(3) == -2

def test_zigzag_roundtrip_sample_32bit():
    width = 32
    samples = [0, 1, -1, 2, -2, 123456, -123456, 2**31 - 1, -(2**31)]
    for n in samples:
        u = zigzag_encode(n, width)
        m = zigzag_decode(u)
        assert m == n
