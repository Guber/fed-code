"""
Uniform quantization compression method with exact codeword statistics.

Atomic unit for codeword stats:
    one transmitted quantized element (fixed-width integer).

This method logs *real experimental* codeword stats derived from the actual
transmitted representation (including true 4-bit packing), not estimators.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple, Union
import pickle

import torch

from fl_compression.codeword_stats import compute_codeword_box_stats
from fl_compression.registry import CompressionMethod, register

# NOTE:
# The previous version quantized values but stored them as int32 tensors, which
# transmits ~the same size as FP32 and yields ~0% "compression". :contentReference[oaicite:0]{index=0}
# This version serializes the *actual intended bitwidth representation*:
# - 8-bit -> int8 tensor
# - 16-bit -> int16 tensor
# - 32-bit -> int32 tensor
# - 4-bit -> packed nibbles (two 4-bit values per byte)


def _qmax(bits: int) -> int:
    # symmetric signed quantization: [-qmax, qmax]
    # bits=8 -> 127, bits=4 -> 7, etc.
    return (2 ** (bits - 1)) - 1


def _quantize_symmetric(t: torch.Tensor, bits: int) -> Tuple[torch.Tensor, float]:
    """
    Quantize t symmetrically to signed integers in [-qmax, qmax].

    Returns:
      q: integer tensor (int8 for bits<=8, int16 for 16, int32 for 32; 4-bit returns int8 values in [-7,7])
      scale: float scale used for dequantization
    """
    x = t.detach().cpu()
    scale = float(x.abs().max().item())
    qmax = _qmax(bits)

    if scale == 0.0:
        q = torch.zeros_like(x, dtype=torch.int8 if bits <= 8 else (torch.int16 if bits == 16 else torch.int32))
        return q, 0.0

    q = torch.round(x / scale * qmax)

    # clamp to representable range
    q = torch.clamp(q, -qmax, qmax)

    if bits <= 8:
        q = q.to(torch.int8)
    elif bits == 16:
        q = q.to(torch.int16)
    elif bits == 32:
        q = q.to(torch.int32)
    else:
        # bits == 4 path still returns int8 values in [-7,7] (will be packed later)
        q = q.to(torch.int8)

    return q, scale


def _pack_int4(q: torch.Tensor) -> bytes:
    """
    Pack signed int4 values stored in int8 tensor q (values must be in [-8, 7])
    into bytes: two nibbles per byte.

    Encoding: store as unsigned nibble via (v + 8) in [0..15].
    Layout: low nibble = even index, high nibble = odd index.
    """
    q_flat = q.reshape(-1).to(torch.int16)  # safe for arithmetic
    # ensure in range [-8,7]
    q_flat = torch.clamp(q_flat, -8, 7)

    u = (q_flat + 8).to(torch.uint8)  # 0..15

    n = u.numel()
    if n == 0:
        return b""

    # if odd, pad with zero (represents -8 after decoding; we'll trim by numel on unpack)
    if n % 2 == 1:
        u = torch.cat([u, torch.zeros(1, dtype=torch.uint8)], dim=0)
        n += 1

    lo = u[0:n:2]
    hi = u[1:n:2]

    packed = (lo & 0x0F) | ((hi & 0x0F) << 4)
    return packed.contiguous().cpu().numpy().tobytes()


def _unpack_int4(packed: bytes, numel: int, shape: torch.Size) -> torch.Tensor:
    """
    Unpack bytes produced by _pack_int4 into an int8 tensor of given shape,
    returning signed values in [-8,7]. Only the first `numel` values are used.
    """
    if numel == 0:
        return torch.empty(shape, dtype=torch.int8)

    b = torch.frombuffer(memoryview(packed), dtype=torch.uint8)
    lo = (b & 0x0F).to(torch.int16)
    hi = ((b >> 4) & 0x0F).to(torch.int16)

    u = torch.empty((b.numel() * 2,), dtype=torch.int16)
    u[0::2] = lo
    u[1::2] = hi

    u = u[:numel]
    q = (u - 8).to(torch.int8)
    return q.reshape(shape)


@register
class QuantizationMethod(CompressionMethod):
    name = "quantization"

    def __init__(self, bits: int = 8, **kwargs: Any):
        if bits not in (4, 8, 16, 32):
            raise ValueError(f"Unsupported quantization bits: {bits}")
        self.bits = bits

    def compress(self, d: Dict[str, torch.Tensor]) -> bytes:
        """
        Returns a pickled wrapper dict containing:
          - method, bits
          - meta: codeword stats (based on transmitted bitwidth)
          - data: dict per tensor with scale + representation
        """
        payload_data: Dict[str, Dict[str, Union[float, int, Tuple[int, ...], bytes]]] = {}
        cw_bits = []

        for k, v in d.items():
            q, scale = _quantize_symmetric(v, self.bits)
            cw_bits.extend([self.bits] * q.numel())

            if self.bits == 4:
                # true packing: store bytes + shape + numel
                packed = _pack_int4(q)  # q is int8 values in [-7,7] (or [-8,7] if scale=0)
                payload_data[k] = {
                    "scale": float(scale),
                    "shape": tuple(q.shape),
                    "numel": int(q.numel()),
                    "packed_int4": packed,
                }
            else:
                # store integer tensor in its true dtype (int8/int16/int32)
                # NOTE: pickling a torch tensor preserves dtype; this is the critical fix.
                payload_data[k] = {
                    "scale": float(scale),
                    "q": q,
                }

        stats = compute_codeword_box_stats(cw_bits)

        wrapper = {
            "method": self.name,
            "meta": stats,
            "bits": int(self.bits),
            "data": payload_data,
        }
        return pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, b: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(b)

        # Backwards compatibility: if old payloads were just a dict of tensors
        if not isinstance(obj, dict) or "data" not in obj:
            return obj

        bits = int(obj.get("bits", self.bits))
        qmax = _qmax(bits)

        payload_data = obj["data"]
        out: Dict[str, torch.Tensor] = {}

        for k, item in payload_data.items():
            scale = float(item["scale"])

            if bits == 4 and "packed_int4" in item:
                shape = torch.Size(item["shape"])
                numel = int(item["numel"])
                packed = item["packed_int4"]
                q = _unpack_int4(packed, numel=numel, shape=shape).to(torch.float32)
            else:
                q = item["q"].to(torch.float32)

            if scale == 0.0:
                out[k] = torch.zeros_like(q, dtype=torch.float32)
            else:
                out[k] = (q / float(qmax)) * float(scale)

        return out
