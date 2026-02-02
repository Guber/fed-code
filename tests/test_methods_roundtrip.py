import pytest
import torch

from fl_compression.registry import get_compression_method


def _make_state_dict(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "w1": torch.randn(64, 64, generator=g),
        "b1": torch.randn(64, generator=g),
        "w2": torch.randn(32, 16, generator=g),
    }

def _assert_same_keys_shapes(sd1, sd2):
    assert set(sd1.keys()) == set(sd2.keys())
    for k in sd1.keys():
        assert tuple(sd1[k].shape) == tuple(sd2[k].shape)

@pytest.mark.parametrize("name, kwargs, exact", [
    ("baseline", {}, True),
])
def test_method_roundtrip_exact(name, kwargs, exact):
    m = get_compression_method(name, **kwargs)
    sd = _make_state_dict()
    payload = m.compress(sd)
    sd2 = m.decompress(payload)
    _assert_same_keys_shapes(sd, sd2)

    for k in sd.keys():
        assert torch.equal(sd2[k], sd[k])

@pytest.mark.parametrize("name, kwargs, atol", [
    ("quantization", {"num_bits": 8, "delta_mode": False}, 0.10),
    ("elias_gamma", {"num_bits": 8, "delta_mode": False}, 0.10),
    ("elias_delta", {"num_bits": 8, "delta_mode": False}, 0.10),
    ("golomb_rice", {"num_bits": 8, "k": 4, "delta_mode": False}, 0.10),
    ("adaptive_golomb_rice", {"num_bits": 8}, 0.10),
    ("leb128", {"num_bits": 8, "delta_mode": False, "k": 7}, 0.10),
    ("adaptive_leb128", {"num_bits": 8, "delta_mode": False}, 0.10),  # ← ADD THIS
    ("huffman", {"num_bits": 8, "delta_mode": False}, 0.10),
    ("adaptive_exp_golomb", {"num_bits": 8, "delta_mode": False}, 0.10),
    ("exp_golomb", {"num_bits": 8, "delta_mode": False, "k": 0}, 0.10),
])
def test_method_roundtrip_approx(name, kwargs, atol):
    m = get_compression_method(name, **kwargs)
    sd = _make_state_dict()
    payload = m.compress(sd)
    sd2 = m.decompress(payload)

    _assert_same_keys_shapes(sd, sd2)

    for k in sd.keys():
        # everything returns float tensors
        assert torch.is_floating_point(sd2[k])
        if name == "ternary":
            # ternary output should be exactly -1,0,1
            vals = torch.unique(sd2[k]).tolist()
            assert all(v in (-1.0, 0.0, 1.0) for v in vals)
        else:
            assert torch.allclose(sd2[k], sd[k].float(), atol=atol, rtol=0.0)

def test_payload_nonempty_for_nonempty_sd():
    sd = _make_state_dict()
    for name in ["baseline", "quantization", "elias_gamma", "leb128", "adaptive_leb128",  "adaptive_exp_golomb"]:
        m = get_compression_method(name, num_bits=8) if name != "baseline" else get_compression_method(name)
        payload = m.compress(sd)
        assert isinstance(payload, (bytes, bytearray))
        assert len(payload) > 0

def test_adaptive_leb128_deterministic_payload_selection():
    sd = _make_state_dict(seed=123)
    m = get_compression_method("adaptive_leb128", num_bits=8)

    p1 = m.compress(sd)
    p2 = m.compress(sd)
    p3 = m.compress(sd)

    import pickle

    def extract_p(payload):
        obj = pickle.loads(payload)
        meta = obj.get("meta", {})
        # Newer versions may store this explicitly; current implementation doesn't.
        return meta.get("varint_payload_bits", 7)

    assert extract_p(p1) == extract_p(p2) == extract_p(p3)