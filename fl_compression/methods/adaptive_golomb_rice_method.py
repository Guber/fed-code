# fl_compression/methods/adaptive_golomb_rice_method.py

"""Adaptive Golomb-Rice compression method with per-client-round k selection.

This method adapts k per client-round based on whole-payload statistics,
selecting the k that minimizes exact total codeword bits for the entire payload.

Enhanced to log **experimental** codeword-length boxplot statistics (cw_*), computed from
*real measured* per-symbol bit lengths using BitWriter.tell_bits() deltas.

Atomic unit: one encoded unsigned integer symbol (zigzag-encoded quantized value).
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, List

import torch

from fl_compression.bitstream import BitWriter, BitReader
from fl_compression.coders.golomb_rice import golomb_rice_write, golomb_rice_read
from fl_compression.codeword_stats import compute_codeword_box_stats
from fl_compression.intcoders import _IntCoderMethod
from fl_compression.mappings import zigzag_encode, zigzag_decode
from fl_compression.quant import get_quant_spec
from fl_compression.registry import register
from fl_compression.tensor_codec import pack_state_dict, should_skip_key, tensor_to_bytes, bytes_to_tensor


def _bits_rice_u(u: int, k: int) -> int:
    """Compute exact codeword bits for a single value u with Rice parameter k."""
    k = int(max(0, k))
    return (int(u) >> k) + 1 + k


@register
class AdaptiveGolombRiceMethod(_IntCoderMethod):
    """
    Adaptive Golomb-Rice coding with per-client-round k selection.

    Pipeline: quantize → zigzag → Rice(k_current) → bitstream, where k_current
    is chosen for the entire payload by minimizing exact total codeword bits.

    Metadata exposed:
    - k_current: current k used for encoding
    - k_next: next k (precomputed externally)
    - k: alias for current (compatibility)
    """

    name = "adaptive_golomb_rice"
    coder_name = "adaptive_golomb_rice"

    def __init__(
        self,
        num_bits: int = 8,
        delta_mode: bool = False,
        delta_scale: float = 0.02,
        k_current: int = 0,
        k_max: int | None = None,
        block_size: int = 0,
        k_bits: int = 0,
        k: int = 0,
    ):
        super().__init__(num_bits=num_bits, delta_mode=delta_mode, delta_scale=delta_scale)
        if k != 0 and k_current == 0:
            k_current = k
        self.k_current = int(k_current)
        self.k_max = self.spec.num_bits - 1 if k_max is None else int(k_max)
        if self.k_current < 0:
            raise ValueError("k_current must be >= 0")
        if self.k_max < 0:
            raise ValueError("k_max must be >= 0")
        if self.k_current > self.k_max:
            self.k_current = self.k_max

    def choose_next_k(self, values_u: List[int]) -> int:
        """Choose next k by minimizing exact total bits over full payload."""
        best_k = 0
        best_bits = None
        for k in range(self.k_max + 1):
            bits = sum(_bits_rice_u(u, k) for u in values_u)
            if best_bits is None or bits < best_bits:
                best_bits = bits
                best_k = k
        return int(best_k)

    def compress(self, state_dict: Dict[str, torch.Tensor]) -> bytes:
        sd = pack_state_dict(state_dict)
        payload: Dict[str, Any] = {
            "method": self.name,
            "meta": {
                "num_bits": self.spec.num_bits,
                "coder": self.coder_name,
                "k_max": self.k_max,
            },
            "tensors": {},
        }

        width_bits = int(self.spec.num_bits)
        all_cw_bits: List[int] = []
        k_current = int(self.k_current)

        for kname, v in sd.items():
            if should_skip_key(kname):
                shape, dtype_str, raw = tensor_to_bytes(v.to(torch.float32))
                payload["tensors"][kname] = {"kind": "raw", "shape": shape, "dtype": dtype_str, "data": raw}
                continue

            ints, scale = self._tensor_to_ints_and_scale(v)
            values_u = [zigzag_encode(int(n), width_bits) for n in ints]

            bw = BitWriter()
            for u in values_u:
                b0 = bw.tell_bits()
                golomb_rice_write(bw, int(u), k_current)
                b1 = bw.tell_bits()
                all_cw_bits.append(int(b1 - b0))

            encoded = bw.finish()

            payload["tensors"][kname] = {
                "kind": "coded",
                "shape": tuple(v.shape),
                "count": len(ints),
                "scale": float(scale),
                "data": encoded,
            }

        payload["meta"]["k_current"] = k_current
        payload["meta"]["k"] = k_current

        if hasattr(self, "k_next"):
            payload["meta"]["k_next"] = int(self.k_next)

        payload["meta"].update(compute_codeword_box_stats(all_cw_bits))
        return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, payload_bytes: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(payload_bytes)

        self.spec = get_quant_spec(int(obj["meta"]["num_bits"]))
        self.k_current = int(obj["meta"].get("k_current", self.k_current))
        self.k_max = int(obj["meta"].get("k_max", self.k_max))

        out: Dict[str, torch.Tensor] = {}
        for kname, info in obj["tensors"].items():
            if info["kind"] == "raw":
                out[kname] = bytes_to_tensor(tuple(info["shape"]), info["dtype"], info["data"]).to(torch.float32)
                continue

            shape = tuple(info["shape"])
            count = int(info["count"])
            scale = float(info.get("scale", 1.0))

            br = BitReader(info["data"])
            out_vals: List[int] = []
            for _ in range(count):
                u = golomb_rice_read(br, self.k_current)
                if u is None:
                    break
                out_vals.append(int(u))

            ints = [zigzag_decode(int(u)) for u in out_vals]
            out[kname] = self._ints_to_tensor(ints, shape, scale)

        return out
