import torch

from fl_compression.registry import get_compression_method


def test_delta_mode_encodes_more_zeros_on_small_deltas():
    # Create a "delta-like" tensor: many tiny values around 0
    g = torch.Generator().manual_seed(0)
    t = (torch.randn(1024, generator=g) * 0.001).view(32, 32)

    sd = {"w": t}

    # Compare baseline bytes (pickle) vs an integer coder delta_mode bytes.
    baseline = get_compression_method("baseline")
    eg = get_compression_method("elias_gamma", num_bits=8, delta_mode=True, delta_scale=0.01)

    b0 = baseline.compress(sd)
    b1 = eg.compress(sd)

    # Not guaranteed for tiny payloads, but for 1024 elems it should typically compress.
    assert len(b1) < len(b0)
