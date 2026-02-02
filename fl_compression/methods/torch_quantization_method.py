# fl_compression/methods/torch_quantization_method.py

"""Torch-native quantization compression method.

This method uses PyTorch quantization-friendly dtypes for transmission (e.g., int8 / int16),
and serializes the quantized tensors plus per-tensor scale factors.

Atomic unit for codeword stats:
    one transmitted quantized element (fixed-width integer).

We log cw_* statistics derived from the exact transmitted representation (fixed bits per element),
not estimators.
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, Tuple

import torch

from fl_compression.codeword_stats import compute_codeword_box_stats
from fl_compression.registry import CompressionMethod, register


@register
class TorchQuantizationMethod(CompressionMethod):
    name = "torch_quantization"

    def __init__(self, dtype: str = "int8", **kwargs: Any):
        dtype = str(dtype).lower()
        if dtype not in ("int8", "int16", "int32"):
            raise ValueError(f"Unsupported dtype for TorchQuantizationMethod: {dtype}")
        self.dtype = dtype
        self.bits = {"int8": 8, "int16": 16, "int32": 32}[dtype]
        self.torch_dtype = {"int8": torch.int8, "int16": torch.int16, "int32": torch.int32}[dtype]

    def compress(self, d: Dict[str, torch.Tensor]) -> bytes:
        q_tensors = {}
        total_elems = 0

        for k, v in d.items():
            t = v.detach().cpu().to(torch.float32)
            scale = float(t.abs().max())
            if scale == 0.0:
                q = torch.zeros_like(t, dtype=self.torch_dtype)
            else:
                # Map into signed range of dtype
                qmax = float(2 ** (self.bits - 1) - 1)
                q = torch.round(t / scale * qmax).clamp(-qmax, qmax).to(self.torch_dtype)

            q_tensors[k] = (q, scale)
            total_elems += int(q.numel())

        stats = compute_codeword_box_stats([self.bits] * total_elems)

        wrapper = {
            "method": self.name,
            "meta": {
                "dtype": self.dtype,
                "bits": self.bits,
                **stats,
            },
            "data": pickle.dumps(q_tensors, protocol=pickle.HIGHEST_PROTOCOL),
        }
        return pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, b: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(b)

        # Backwards compatibility: might be raw pickled dict
        if not isinstance(obj, dict) or "data" not in obj:
            return obj

        q_tensors = pickle.loads(obj["data"])
        out: Dict[str, torch.Tensor] = {}

        qmax = float(2 ** (self.bits - 1) - 1)

        for k, (q, scale) in q_tensors.items():
            out[k] = (q.to(torch.float32) / qmax) * float(scale)

        return out
