# fl_compression/methods/leb2k_method.py

"""LEB(2^k) (unsigned varint) compression method for quantized integer tensors.

Enhanced to log **experimental** codeword-length boxplot statistics (cw_*), computed from
*real measured* per-symbol sizes from the actual encoded varint byte sequences.

Atomic unit: one encoded unsigned integer symbol (zigzag-encoded quantized value).
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, List, Tuple

import torch

from fl_compression.coders.varint import leb128_encode_unsigned,leb128_decode_unsigned,varint_encode_unsigned_exact,varint_decode_unsigned_exact,varint_decode_unsigned_stream,varint_codeword_bits
from fl_compression.codeword_stats import compute_codeword_box_stats
from fl_compression.intcoders import _IntCoderMethod
from fl_compression.mappings import zigzag_encode, zigzag_decode
from fl_compression.quant import get_quant_spec
from fl_compression.registry import register
from fl_compression.tensor_codec import pack_state_dict, should_skip_key, tensor_to_bytes, bytes_to_tensor


def _encode_unsigned_stream_and_cw(values_u: List[int], k: int) -> Tuple[bytes, List[int], int]:
    """Encode values using unsigned LEB(2^k) and return (byte_stream, per-symbol bits, total_bits)."""
    payload_bits = int(k)
    byte_aligned = (payload_bits == 7)
    cw_bits: List[int] = []
    total_bits = 0
    for u in values_u:
        bits = varint_codeword_bits(int(u), payload_bits, byte_aligned)
        cw_bits.append(bits)
        total_bits += bits
    if byte_aligned:
        out = bytearray()
        for u in values_u:
            b, _ = varint_encode_unsigned_exact(int(u), payload_bits=payload_bits, byte_aligned=byte_aligned)
            out.extend(b)
        return bytes(out), cw_bits, total_bits
    else:
        from fl_compression.coders.varint import varint_encode_unsigned_stream
        return varint_encode_unsigned_stream(values_u, payload_bits), cw_bits, total_bits


def _decode_unsigned_stream(data: bytes, count: int, k: int, total_bits: int) -> List[int]:
    """Decode `count` unsigned LEB(2^k) integers from concatenated byte stream."""
    payload_bits = int(k)
    byte_aligned = (payload_bits == 7)
    if byte_aligned:
        return varint_decode_unsigned_stream(data, count, payload_bits, byte_aligned)
    else:
        from fl_compression.bitstream import BitReader
        br = BitReader(data)
        out: List[int] = []
        for _ in range(count):
            shift = 0
            u = 0
            while True:
                cont = br.read_bits(1)
                if cont is None:
                    raise ValueError("Truncated varint data (cont)")
                chunk = br.read_bits(payload_bits)
                if chunk is None:
                    raise ValueError("Truncated varint data (chunk)")
                u |= (int(chunk) & ((1 << payload_bits) - 1)) << shift
                shift += payload_bits
                if cont == 0:
                    break
            out.append(u)
        return out


@register
class Leb2kMethod(_IntCoderMethod):
    """
    LEB(2^k) coding on zigzag-encoded quantized integers.

    Pipeline: quantize → zigzag → unsigned LEB(2^k) varints → byte stream.

    Key notes:
    - Per-symbol "codeword bits" are measured exactly as 8 × varint length in bytes.
    - Logs cw_* statistics in payload["meta"] computed from true encoder output.
    """

    name = "leb2k"
    coder_name = "leb2k"

    def __init__(self, num_bits: int = 8, delta_mode: bool = False, delta_scale: float = 0.02, k: int = 7, **kwargs):
        super().__init__(num_bits=num_bits, delta_mode=delta_mode, delta_scale=delta_scale)
        self.k = int(k)
        if self.k < 1 or self.k > 7:
            raise ValueError("k must be between 1 and 7")

    def compress(self, state_dict: Dict[str, torch.Tensor]) -> bytes:
        sd = pack_state_dict(state_dict)
        payload: Dict[str, Any] = {
            "method": self.name,
            "meta": {
                "num_bits": self.spec.num_bits,
                "coder": self.coder_name,
                "k": self.k,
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

            encoded, cw_bits, total_bits = _encode_unsigned_stream_and_cw(values_u, self.k)
            all_cw_bits.extend(cw_bits)

            payload["tensors"][kname] = {
                "kind": "coded",
                "shape": tuple(v.shape),
                "count": len(ints),
                "scale": float(scale),
                "total_bits": total_bits,
                "data": encoded,
            }

        payload["meta"].update(compute_codeword_box_stats(all_cw_bits))
        return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, payload_bytes: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(payload_bytes)

        self.spec = get_quant_spec(int(obj["meta"]["num_bits"]))
        self.k = int(obj["meta"].get("k", 7))

        out: Dict[str, torch.Tensor] = {}
        for kname, info in obj["tensors"].items():
            if info["kind"] == "raw":
                out[kname] = bytes_to_tensor(tuple(info["shape"]), info["dtype"], info["data"]).to(torch.float32)
                continue

            shape = tuple(info["shape"])
            count = int(info["count"])
            scale = float(info.get("scale", 1.0))
            total_bits = int(info.get("total_bits", len(info["data"]) * 8))

            values_u = _decode_unsigned_stream(info["data"], count, self.k, total_bits)
            ints = [zigzag_decode(int(u)) for u in values_u]
            out[kname] = self._ints_to_tensor(ints, shape, scale)

        return out
