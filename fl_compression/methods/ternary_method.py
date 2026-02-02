# fl_compression/methods/ternary_method.py

"""Ternary-packed compression method.

This method encodes tensors into ternary symbols {-1, 0, +1} and packs them.
For the unified uplink "Codeword bits (per symbol / per unit)" plot, we define the
atomic unit as one ternary symbol.

We log cw_* statistics derived from the exact transmitted packed representation.

Design:
- If we pack ternary symbols into 2-bit codes (common), the exact per-symbol cost is 2 bits,
  with potential padding in the final byte. To avoid per-symbol raw arrays on disk, we:
  - compute cw_bits as [2] * n_symbols (exact for the coding of each symbol)
  - and treat any final byte padding as transmission overhead, not per-symbol codeword bits.

This matches the BitWriter.tell_bits() philosophy: padding is excluded from tell_bits().
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, Tuple

import torch

from fl_compression.codeword_stats import compute_codeword_box_stats
from fl_compression.registry import CompressionMethod, register


def _ternary_quantize(t: torch.Tensor, threshold: float) -> torch.Tensor:
    """Map tensor values to {-1,0,+1} based on threshold."""
    out = torch.zeros_like(t, dtype=torch.int8)
    out[t > threshold] = 1
    out[t < -threshold] = -1
    return out


def _pack_ternary_2bit(sym: torch.Tensor) -> bytes:
    """Pack int8 symbols in {-1,0,1} into 2-bit codes and return bytes."""
    # map: -1->0, 0->1, +1->2 (leave 3 unused)
    codes = (sym + 1).to(torch.uint8).flatten()  # -1..1 -> 0..2
    out = bytearray()
    cur = 0
    nbits = 0
    for c in codes.tolist():
        cur = (cur << 2) | (int(c) & 0x03)
        nbits += 2
        if nbits == 8:
            out.append(cur & 0xFF)
            cur = 0
            nbits = 0
    if nbits > 0:
        cur <<= (8 - nbits)
        out.append(cur & 0xFF)
    return bytes(out)


def _unpack_ternary_2bit(data: bytes, n_symbols: int) -> torch.Tensor:
    """Inverse of _pack_ternary_2bit."""
    codes = []
    for byte in data:
        # extract 4 codes (2 bits each) MSB-first
        for shift in (6, 4, 2, 0):
            codes.append((byte >> shift) & 0x03)
    codes = codes[:n_symbols]
    # inverse map: 0->-1, 1->0, 2->+1, 3->0 (unused)
    sym = torch.tensor(codes, dtype=torch.int8)
    sym[sym == 0] = -1
    sym[sym == 1] = 0
    sym[sym == 2] = 1
    sym[sym == 3] = 0
    return sym


@register
class TernaryPackedMethod(CompressionMethod):
    name = "ternary_packed"

    def __init__(self, threshold: float = 0.01, **kwargs: Any):
        self.threshold = float(threshold)

    def compress(self, d: Dict[str, torch.Tensor]) -> bytes:
        packed: Dict[str, Dict[str, Any]] = {}
        total_symbols = 0

        for k, v in d.items():
            t = v.detach().cpu()
            sym = _ternary_quantize(t, self.threshold)
            data = _pack_ternary_2bit(sym)
            packed[k] = {
                "shape": tuple(t.shape),
                "n": int(sym.numel()),
                "data": data,
            }
            total_symbols += int(sym.numel())

        # Per-symbol "codeword bits" is exactly 2 bits for the 2-bit code,
        # excluding any final padding in the last byte.
        stats = compute_codeword_box_stats([2] * total_symbols)

        wrapper = {
            "method": self.name,
            "meta": {
                "threshold": self.threshold,
                **stats,
            },
            "tensors": packed,
        }
        return pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, b: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(b)

        # Backwards compatibility: might be a raw pickled dict
        if not isinstance(obj, dict) or "tensors" not in obj:
            return obj

        out: Dict[str, torch.Tensor] = {}

        for k, info in obj["tensors"].items():
            shape = tuple(info["shape"])
            n = int(info["n"])
            data = info["data"]

            sym = _unpack_ternary_2bit(data, n).view(*shape).to(torch.float32)
            out[k] = sym

        return out
