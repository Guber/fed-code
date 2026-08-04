"""Baseline (identity) compression method using pickle serialization.

This method exists primarily as a reference point (no quantization, no entropy coding).
For the uplink "codeword bits (per symbol / per unit)" plot, we compute
bits-per-parameter so it's comparable to quantization and integer coders.
"""

from __future__ import annotations

import pickle
from typing import Any, Dict

import torch

from fl_compression.codeword_stats import compute_codeword_box_stats
from fl_compression.registry import CompressionMethod, register


@register
class BaselineCompression(CompressionMethod):
    """
    Baseline identity compression.

    Pipeline: pickle(state_dict) → bytes.

    Key notes:
    - No quantization or entropy coding.
    - Used as a reference baseline.
    - For codeword stats, computes bits-per-parameter (FP32 = 32 bits)
      so it's comparable to quantization and integer coders.
    """

    name = "baseline"

    def __init__(self, **kwargs: Any):
        pass

    def compress(self, d: Dict[str, torch.Tensor]) -> bytes:
        num_params = sum(t.numel() for t in d.values())

        state_bytes = pickle.dumps(d, protocol=pickle.HIGHEST_PROTOCOL)
        wrapper: Dict[str, Any] = {"method": self.name, "meta": {}, "data": state_bytes}

        b0 = pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)
        bits_per_param0 = (len(b0) * 8) / num_params if num_params > 0 else 0.0
        stats0 = compute_codeword_box_stats([bits_per_param0])
        wrapper["meta"] = stats0
        b1 = pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)

        bits_per_param1 = (len(b1) * 8) / num_params if num_params > 0 else 0.0
        stats1 = compute_codeword_box_stats([bits_per_param1])
        wrapper["meta"] = stats1
        return pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, b: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(b)

        if isinstance(obj, dict) and "data" in obj and isinstance(obj["data"], (bytes, bytearray)):
            return pickle.loads(obj["data"])
        return obj
