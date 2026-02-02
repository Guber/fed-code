"""
Quantization helpers used by compression methods.

Provides per-tensor symmetric quantization and a fixed-scale variant for delta updates.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from typing import Tuple


@dataclass(frozen=True)
class QuantSpec:
    """Quantization configuration for a given bit-width."""
    num_bits: int
    max_value: int
    min_value: int
    dtype: torch.dtype


def get_quant_spec(num_bits: int) -> QuantSpec:
    """Return integer range and dtype for a supported quantization bit-width (8/16/32)."""
    if num_bits == 8:
        return QuantSpec(8, 127, -128, torch.int8)
    if num_bits == 16:
        return QuantSpec(16, 32767, -32768, torch.int16)
    if num_bits == 32:
        return QuantSpec(32, 2147483647, -2147483648, torch.int32)
    raise ValueError("Unsupported bits. Use 8, 16, or 32.")


def quantize_tensor_symmetric(t: torch.Tensor, spec: QuantSpec) -> Tuple[torch.Tensor, float]:
    """
    Per-tensor symmetric quantization suitable for raw weights or deltas.
    We store one float scale per tensor to preserve magnitude.

    q = round(t / scale) clipped to [min_value, max_value]
    scale = max(abs(t)) / max_value

    Returns:
      (q_int_tensor, scale)
    """
    x = t.detach().cpu().to(torch.float32).contiguous()
    qmax = float(spec.max_value)

    max_abs = float(x.abs().max().item())
    if max_abs == 0.0:
        scale = 1.0
        q = torch.zeros_like(x, dtype=spec.dtype)
        return q, scale

    scale = max_abs / qmax
    q = torch.clamp((x / scale).round(), spec.min_value, spec.max_value).to(spec.dtype)
    return q, float(scale)


def dequantize_tensor_symmetric(q: torch.Tensor, scale: float) -> torch.Tensor:
    """Dequantize symmetric integer tensor back to float32 using the provided scale."""
    return q.to(torch.float32) * float(scale)

def quantize_tensor_fixed_scale(
    t: torch.Tensor,
    spec: QuantSpec,
    scale: float,
) -> Tuple[torch.Tensor, float]:
    """
    Fixed-scale symmetric quantization (delta mode).

    Uses a user-provided scale to encourage many zeros in quantized deltas.
    Returns (q, scale).
    """
    x = t.detach().cpu().to(torch.float32).contiguous()
    scale = float(scale)
    if scale <= 0:
        raise ValueError("scale must be > 0")

    q = torch.clamp(
        (x / scale).round(),
        spec.min_value,
        spec.max_value,
    ).to(spec.dtype)

    return q, scale


