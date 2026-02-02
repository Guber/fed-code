# fl_compression/methods/adaptive_leb128_method.py

"""Adaptive LEB128 method.

LEB128 itself is not parameterized, but in this framework an "adaptive" variant can
adapt the *varint payload width* (how many data bits per continuation group), or can
choose between a couple of encoding strategies based on symbol statistics.

This implementation:
- Encodes unsigned integers using standard unsigned LEB128 varints.
- Optionally groups symbols into blocks and writes a small header per block (payload_bits),
  which is currently logged as part of the transmitted units.
- Logs **experimental** codeword-length stats (cw_*) using exact per-symbol byte lengths.

Atomic unit:
- one encoded unsigned integer symbol (zigzag-encoded quantized value)
- plus optional block header unit (header bits), if enabled.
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


def _choose_payload_bits(values_u: List[int], candidates: List[int]) -> int:
    """Pick a payload_bits candidate that minimizes expected bytes (cheap heuristic)."""
    # In standard LEB128 payload_bits=7 always; we keep this for future extension.
    # For now, just return 7 (compat / correctness).
    _ = values_u
    _ = candidates
    return 7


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
    idx = 0
    out: List[int] = []
    for _ in range(count):
        v, idx = leb128_decode_unsigned(data, idx)
        out.append(int(v))
    return out


@register
class AdaptiveLeb128Method(_IntCoderMethod):
    """
    Adaptive LEB128 coding on zigzag-encoded quantized integers.

    Current behavior:
    - Encodes with standard unsigned LEB128.
    - Logs cw_* stats based on exact bytes per varint.

    Future-proof hooks:
    - payload_bits_candidates / block headers, for experiments on alternative varint payload widths.
    """

    name = "adaptive_leb128"
    coder_name = "adaptive_leb128"

    def __init__(
        self,
        num_bits: int = 8,
        delta_mode: bool = False,
        delta_scale: float = 0.02,
        block_size: int = 0,
        payload_bits_candidates: str = "7",
        header_bits: int = 3,
    ):
        super().__init__(num_bits=num_bits, delta_mode=delta_mode, delta_scale=delta_scale)
        self.block_size = int(block_size)
        self.header_bits = int(header_bits)
        self.payload_bits_candidates = [int(x) for x in str(payload_bits_candidates).split(",") if x.strip()]
        if not self.payload_bits_candidates:
            self.payload_bits_candidates = [7]
        if self.block_size < 0:
            raise ValueError("block_size must be >= 0")
        if self.header_bits < 0:
            raise ValueError("header_bits must be >= 0")

    def compress(self, state_dict: Dict[str, torch.Tensor]) -> bytes:
        sd = pack_state_dict(state_dict)
        payload: Dict[str, Any] = {
            "method": self.name,
            "meta": {
                "num_bits": self.spec.num_bits,
                "coder": self.coder_name,
                "block_size": self.block_size,
                "payload_bits_candidates": self.payload_bits_candidates,
                "header_bits": self.header_bits,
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

            # If block_size > 0, write a small header per block (future-proof),
            # but currently we still encode data with standard LEB128.
            if self.block_size > 0 and self.header_bits > 0:
                # Encode as: [header(payload_bits)] [varint stream for block] ...
                # For now payload_bits is always 7, but we log header as transmitted unit.
                out = bytearray()
                i = 0
                while i < len(values_u):
                    block = values_u[i : i + self.block_size]
                    payload_bits = _choose_payload_bits(block, self.payload_bits_candidates)
                    # header bits: store payload_bits as small integer
                    # We store header in a single byte for simplicity, but count only header_bits as "unit bits".
                    out.append(int(payload_bits) & 0xFF)
                    all_cw_bits.append(int(self.header_bits))

                    bstream, cw = _encode_unsigned_stream_and_cw(block)
                    out.extend(bstream)
                    all_cw_bits.extend(cw)

                    i += self.block_size
                encoded = bytes(out)
            else:
                encoded, cw = _encode_unsigned_stream_and_cw(values_u)
                all_cw_bits.extend(cw)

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
        self.block_size = int(obj["meta"].get("block_size", self.block_size))
        self.header_bits = int(obj["meta"].get("header_bits", self.header_bits))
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

            # If block headers were enabled, skip one byte header per block.
            if self.block_size > 0 and self.header_bits > 0:
                idx = 0
                values_u: List[int] = []
                remaining = count
                while remaining > 0:
                    if idx >= len(data):
                        break
                    _payload_bits = data[idx]  # currently ignored (future-proof)
                    idx += 1

                    take = min(self.block_size, remaining)
                    # Decode `take` values from the subsequent varint stream.
                    # leb128_decode_unsigned returns next index.
                    for _ in range(take):
                        v_u, idx = leb128_decode_unsigned(data, idx)
                        values_u.append(int(v_u))
                    remaining -= take
            else:
                values_u = _decode_unsigned_stream(data, count)

            ints = [zigzag_decode(int(u)) for u in values_u]
            out[kname] = self._ints_to_tensor(ints, shape, scale)

        return out
