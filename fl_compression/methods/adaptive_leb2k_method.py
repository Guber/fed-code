# fl_compression/methods/adaptive_leb2k_method.py

"""Adaptive LEB(2^k) method with per-client-round payload_bits selection.

This method:
- Encodes unsigned integers using either standard byte-aligned LEB(2^k) (payload_bits==7)
  or bit-packed LEB(2^k) (payload_bits<7).
- Uses one payload_bits for the entire payload, chosen by minimizing exact total
  codeword bits over the full payload.
- Stores the current payload_bits in metadata for decoding.

Atomic unit:
- one encoded unsigned integer symbol (zigzag-encoded quantized value)
- single header (payload_bits_current) for the entire payload
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, List, Tuple

import torch

from fl_compression.coders.varint import (
    varint_codeword_bits,
    varint_decode_unsigned_stream,
    varint_encode_unsigned_exact,
    varint_encode_unsigned_stream,
)
from fl_compression.codeword_stats import compute_codeword_box_stats
from fl_compression.intcoders import _IntCoderMethod
from fl_compression.mappings import zigzag_encode, zigzag_decode
from fl_compression.quant import get_quant_spec
from fl_compression.registry import register
from fl_compression.tensor_codec import pack_state_dict, should_skip_key, tensor_to_bytes, bytes_to_tensor


def _choose_payload_bits(values_u: List[int], candidates: List[int]) -> Tuple[int, int]:
    """
    Pick a payload_bits candidate that minimizes total codeword bits.
    Returns (best_payload_bits, total_bits_for_best).
    """
    if not values_u or not candidates:
        return 7, 0

    best_payload_bits = candidates[0]
    best_bits = sum(varint_codeword_bits(u, best_payload_bits, byte_aligned=(best_payload_bits == 7)) for u in values_u)

    for p in candidates[1:]:
        byte_aligned = (p == 7)
        total = sum(varint_codeword_bits(u, p, byte_aligned) for u in values_u)
        if total < best_bits:
            best_bits = total
            best_payload_bits = p

    return best_payload_bits, best_bits


def _encode_whole_payload_bitpacked(values_u: List[int], payload_bits: int) -> Tuple[bytes, List[int]]:
    """Encode entire payload using bit-packed LEB(2^k) (payload_bits < 7)."""
    data = varint_encode_unsigned_stream(values_u, payload_bits)
    cw_bits = [varint_codeword_bits(u, payload_bits, byte_aligned=False) for u in values_u]
    return data, cw_bits


def _encode_whole_payload_leb2k(values_u: List[int]) -> Tuple[bytes, List[int]]:
    """Encode entire payload using standard byte-aligned LEB(2^k)."""
    out = bytearray()
    cw_bits: List[int] = []
    for u in values_u:
        b, bits = varint_encode_unsigned_exact(int(u), payload_bits=7, byte_aligned=True)
        out.extend(b)
        cw_bits.append(bits)
    return bytes(out), cw_bits


def _decode_whole_payload_bitpacked(data: bytes, count: int, payload_bits: int) -> List[int]:
    """Decode whole payload using bit-packed LEB(2^k)."""
    return varint_decode_unsigned_stream(data, count, payload_bits=payload_bits, byte_aligned=False)


def _decode_whole_payload_leb2k(data: bytes, count: int) -> List[int]:
    """Decode whole payload using standard LEB(2^k)."""
    return varint_decode_unsigned_stream(data, count, payload_bits=7, byte_aligned=True)


@register
class AdaptiveLeb2kMethod(_IntCoderMethod):
    """
    Adaptive LEB(2^k) coding on zigzag-encoded quantized integers.

    Uses one payload_bits for the entire payload, chosen by minimizing exact total
    codeword bits over the full payload. Uses standard LEB(2^k) when payload_bits==7,
    bit-packed otherwise.

    Metadata exposed:
    - varint_payload_bits_current: current value used for encoding
    - varint_payload_bits_next: next value (precomputed externally)
    - varint_payload_bits: alias for current (compatibility)
    """

    name = "adaptive_leb2k"
    coder_name = "adaptive_leb2k"

    def __init__(
        self,
        num_bits: int = 8,
        delta_mode: bool = False,
        delta_scale: float = 0.02,
        payload_bits_current: int = 7,
        payload_bits_candidates: str = "1,2,3,4,5,6,7",
        block_size: int = 0,
        header_bits: int = 0,
    ):
        super().__init__(num_bits=num_bits, delta_mode=delta_mode, delta_scale=delta_scale)
        self.payload_bits_current = int(payload_bits_current)
        self.payload_bits_candidates = [int(x) for x in str(payload_bits_candidates).split(",") if x.strip()]
        if not self.payload_bits_candidates:
            self.payload_bits_candidates = [7]
        if self.payload_bits_current < 0:
            raise ValueError("payload_bits_current must be >= 0")
        if self.payload_bits_current not in self.payload_bits_candidates:
            self.payload_bits_candidates.append(self.payload_bits_current)
            self.payload_bits_candidates.sort()

    def choose_next_payload_bits(self, values_u: List[int]) -> int:
        """Choose next payload_bits by minimizing exact total bits over full payload."""
        best_p, _ = _choose_payload_bits(values_u, self.payload_bits_candidates)
        return int(best_p)

    def compress(self, state_dict: Dict[str, torch.Tensor]) -> bytes:
        sd = pack_state_dict(state_dict)
        payload: Dict[str, Any] = {
            "method": self.name,
            "meta": {
                "num_bits": self.spec.num_bits,
                "coder": self.coder_name,
                "payload_bits_candidates": self.payload_bits_candidates,
            },
            "tensors": {},
        }

        width_bits = int(self.spec.num_bits)
        all_cw_bits: List[int] = []
        p_current = int(self.payload_bits_current)

        for kname, v in sd.items():
            if should_skip_key(kname):
                shape, dtype_str, raw = tensor_to_bytes(v.to(torch.float32))
                payload["tensors"][kname] = {"kind": "raw", "shape": shape, "dtype": dtype_str, "data": raw}
                continue

            ints, scale = self._tensor_to_ints_and_scale(v)
            values_u = [zigzag_encode(int(n), width_bits) for n in ints]

            if p_current == 7:
                encoded, cw = _encode_whole_payload_leb2k(values_u)
            else:
                encoded, cw = _encode_whole_payload_bitpacked(values_u, p_current)
            all_cw_bits.extend(cw)

            payload["tensors"][kname] = {
                "kind": "coded",
                "shape": tuple(v.shape),
                "count": len(ints),
                "scale": float(scale),
                "data": encoded,
            }

        payload["meta"]["varint_payload_bits_current"] = p_current
        payload["meta"]["varint_payload_bits"] = p_current

        if hasattr(self, "payload_bits_next"):
            payload["meta"]["varint_payload_bits_next"] = int(self.payload_bits_next)

        payload["meta"].update(compute_codeword_box_stats(all_cw_bits))
        return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, payload_bytes: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(payload_bytes)

        self.spec = get_quant_spec(int(obj["meta"]["num_bits"]))
        self.payload_bits_current = int(obj["meta"].get("varint_payload_bits_current", self.payload_bits_current))
        self.payload_bits_candidates = obj["meta"].get("payload_bits_candidates", self.payload_bits_candidates)

        out: Dict[str, torch.Tensor] = {}
        for kname, info in obj["tensors"].items():
            if info["kind"] == "raw":
                out[kname] = bytes_to_tensor(tuple(info["shape"]), info["dtype"], info["data"]).to(torch.float32)
                continue

            shape = tuple(info["shape"])
            count = int(info["count"])
            scale = float(info.get("scale", 1.0))
            data = info["data"]

            payload_bits = int(obj["meta"].get("varint_payload_bits_current", 7))
            byte_aligned = (payload_bits == 7)

            if byte_aligned:
                values_u = _decode_whole_payload_leb2k(data, count)
            else:
                values_u = _decode_whole_payload_bitpacked(data, count, payload_bits)

            ints = [zigzag_decode(int(u)) for u in values_u]
            out[kname] = self._ints_to_tensor(ints, shape, scale)

        return out