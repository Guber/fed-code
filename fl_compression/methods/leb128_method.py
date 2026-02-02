# fl_compression/methods/leb128_method.py

"""LEB128 (unsigned varint) compression method for quantized integer tensors.

Enhanced to log **experimental** codeword-length boxplot statistics (cw_*), computed from
*real measured* per-symbol sizes from the actual encoded varint byte sequences.

Atomic unit: one encoded unsigned integer symbol (zigzag-encoded quantized value).
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, List, Tuple

import torch

from fl_compression.coders.varint import leb128_encode_unsigned, leb128_decode_unsigned
from fl_compression.codeword_stats import compute_codeword_box_stats
from fl_compression.intcoders import _IntCoderMethod
from fl_compression.mappings import zigzag_encode, zigzag_decode
from fl_compression.quant import get_quant_spec
from fl_compression.registry import register
from fl_compression.tensor_codec import pack_state_dict, should_skip_key, tensor_to_bytes, bytes_to_tensor


def _encode_unsigned_stream_and_cw(values_u: List[int]) -> Tuple[bytes, List[int]]:
    """Encode values using unsigned LEB128 and return (byte_stream, per-symbol bits)."""
    out = bytearray()
    cw_bits: List[int] = []
    for u in values_u:
        b = leb128_encode_unsigned(int(u))
        out.extend(b)
        cw_bits.append(len(b) * 8)
    return bytes(out), cw_bits


def _decode_unsigned_stream(data: bytes, count: int) -> List[int]:
    """Decode `count` unsigned LEB128 integers from concatenated byte stream."""
    idx = 0
    out: List[int] = []
    for _ in range(count):
        v, idx = leb128_decode_unsigned(data, idx)
        out.append(int(v))
    return out


@register
class Leb128Method(_IntCoderMethod):
    """
    LEB128 coding on zigzag-encoded quantized integers.

    Pipeline: quantize → zigzag → unsigned LEB128 varints → byte stream.

    Key notes:
    - Per-symbol "codeword bits" are measured exactly as 8 × varint length in bytes.
    - Logs cw_* statistics in payload["meta"] computed from true encoder output.
    """

    name = "leb128"
    coder_name = "leb128"

    def compress(self, state_dict: Dict[str, torch.Tensor]) -> bytes:
        sd = pack_state_dict(state_dict)
        payload: Dict[str, Any] = {
            "method": self.name,
            "meta": {
                "num_bits": self.spec.num_bits,
                "coder": self.coder_name,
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

            encoded, cw_bits = _encode_unsigned_stream_and_cw(values_u)
            all_cw_bits.extend(cw_bits)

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

        out: Dict[str, torch.Tensor] = {}
        for kname, info in obj["tensors"].items():
            if info["kind"] == "raw":
                out[kname] = bytes_to_tensor(tuple(info["shape"]), info["dtype"], info["data"]).to(torch.float32)
                continue

            shape = tuple(info["shape"])
            count = int(info["count"])
            scale = float(info.get("scale", 1.0))

            values_u = _decode_unsigned_stream(info["data"], count)
            ints = [zigzag_decode(int(u)) for u in values_u]
            out[kname] = self._ints_to_tensor(ints, shape, scale)

        return out
