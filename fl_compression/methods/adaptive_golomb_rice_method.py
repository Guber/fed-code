# fl_compression/methods/adaptive_golomb_rice_method.py

"""Adaptive Golomb-Rice compression method.

This method adapts k during encoding based on recent symbol magnitudes (stream-state).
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


def _choose_k_from_recent(recent_u: List[int], k_max: int) -> int:
    """Heuristic: choose k from median magnitude of recent symbols."""
    if not recent_u:
        return 0
    med = sorted(recent_u)[len(recent_u) // 2]
    # k ~ floor(log2(med+1))
    k = 0
    v = int(med) + 1
    while v > 1:
        v >>= 1
        k += 1
    return max(0, min(int(k), int(k_max)))


@register
class AdaptiveGolombRiceMethod(_IntCoderMethod):
    """
    Adaptive Golomb-Rice coding with k updated per block.

    Pipeline: quantize → zigzag → Rice(k_t) → bitstream, where k_t adapts.

    We encode k at each block boundary as a fixed-width header.
    """

    name = "adaptive_golomb_rice"
    coder_name = "adaptive_golomb_rice"

    def __init__(
        self,
        num_bits: int = 8,
        delta_mode: bool = False,
        delta_scale: float = 0.02,
        k_max: int = 6,
        block_size: int = 64,
        k_bits: int = 3,
    ):
        super().__init__(num_bits=num_bits, delta_mode=delta_mode, delta_scale=delta_scale)
        self.k_max = int(k_max)
        self.block_size = int(block_size)
        self.k_bits = int(k_bits)
        if self.k_max < 0:
            raise ValueError("k_max must be >= 0")
        if self.block_size <= 0:
            raise ValueError("block_size must be > 0")
        if self.k_bits <= 0:
            raise ValueError("k_bits must be > 0")

    def _encode_unsigned_stream(self, values_u: List[int]) -> bytes:
        bw = BitWriter()
        recent: List[int] = []
        i = 0
        while i < len(values_u):
            block = values_u[i : i + self.block_size]
            k = _choose_k_from_recent(recent, self.k_max)
            bw.write_bits(k, self.k_bits)
            for u in block:
                golomb_rice_write(bw, int(u), int(k))
                recent.append(int(u))
                if len(recent) > self.block_size:
                    recent.pop(0)
            i += self.block_size
        return bw.finish()

    def _decode_unsigned_stream(self, data: bytes, count: int) -> List[int]:
        br = BitReader(data)
        out: List[int] = []
        while len(out) < count:
            k = br.read_bits(self.k_bits)
            if k is None:
                break
            k = int(k)
            for _ in range(min(self.block_size, count - len(out))):
                u = golomb_rice_read(br, k)
                if u is None:
                    return out
                out.append(int(u))
        return out

    def compress(self, state_dict: Dict[str, torch.Tensor]) -> bytes:
        sd = pack_state_dict(state_dict)
        payload: Dict[str, Any] = {
            "method": self.name,
            "meta": {
                "num_bits": self.spec.num_bits,
                "coder": self.coder_name,
                "k_max": self.k_max,
                "block_size": self.block_size,
                "k_bits": self.k_bits,
            },
            "tensors": {},
        }

        width_bits = int(self.spec.num_bits)
        all_cw_bits: List[int] = []

        for kname, v in sd.items():
            if should_skip_key(kname):
                shape, dtype_str, raw = tensor_to_bytes(v.to(torch.float32))
                payload["tensors"][kname] = {"kind": "raw", "shape": shape, "dtype": dtype_str, "data": raw}
                continue

            ints, scale = self._tensor_to_ints_and_scale(v)
            values_u = [zigzag_encode(int(n), width_bits) for n in ints]

            bw = BitWriter()
            recent: List[int] = []
            i = 0
            while i < len(values_u):
                block = values_u[i : i + self.block_size]
                k = _choose_k_from_recent(recent, self.k_max)

                # Log k header as its own transmitted unit (k_bits)
                b0 = bw.tell_bits()
                bw.write_bits(int(k), self.k_bits)
                b1 = bw.tell_bits()
                all_cw_bits.append(int(b1 - b0))

                for u in block:
                    b0 = bw.tell_bits()
                    golomb_rice_write(bw, int(u), int(k))
                    b1 = bw.tell_bits()
                    all_cw_bits.append(int(b1 - b0))

                    recent.append(int(u))
                    if len(recent) > self.block_size:
                        recent.pop(0)

                i += self.block_size

            encoded = bw.finish()

            payload["tensors"][kname] = {
                "kind": "coded",
                "shape": tuple(v.shape),
                "count": len(ints),
                "scale": float(scale),
                "data": encoded,
            }

        payload["meta"].update(compute_codeword_box_stats(all_cw_bits))
        return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, payload_bytes: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(payload_bytes)

        self.spec = get_quant_spec(int(obj["meta"]["num_bits"]))
        self.k_max = int(obj["meta"].get("k_max", self.k_max))
        self.block_size = int(obj["meta"].get("block_size", self.block_size))
        self.k_bits = int(obj["meta"].get("k_bits", self.k_bits))

        out: Dict[str, torch.Tensor] = {}
        for kname, info in obj["tensors"].items():
            if info["kind"] == "raw":
                out[kname] = bytes_to_tensor(tuple(info["shape"]), info["dtype"], info["data"]).to(torch.float32)
                continue

            shape = tuple(info["shape"])
            count = int(info["count"])
            scale = float(info.get("scale", 1.0))

            values_u = self._decode_unsigned_stream(info["data"], count)
            ints = [zigzag_decode(int(u)) for u in values_u]
            out[kname] = self._ints_to_tensor(ints, shape, scale)

        return out
