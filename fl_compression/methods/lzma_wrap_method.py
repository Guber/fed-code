# fl_compression/methods/lzma_wrap_method.py

"""LZMA wrapper compression method.

LZMA is a black-box byte-level compressor and does not expose meaningful per-symbol
codeword lengths. To include it in the unified uplink "Codeword bits (per symbol / per unit)"
boxplot, we define the atomic unit as the *entire payload* (one unit per client payload).

We log cw_* statistics based on the exact transmitted payload size in bits.
"""

from __future__ import annotations

import lzma
import pickle
from typing import Any, Dict

import torch

from fl_compression.codeword_stats import compute_codeword_box_stats
from fl_compression.registry import CompressionMethod, register


@register
class LzmaMethod(CompressionMethod):
    name = "lzma"

    def __init__(self, preset: int = 6, **kwargs: Any):
        self.preset = int(preset)

    def compress(self, d: Dict[str, torch.Tensor]) -> bytes:
        # Serialize the model update/state_dict first, then compress with LZMA.
        raw = pickle.dumps(d, protocol=pickle.HIGHEST_PROTOCOL)
        comp = lzma.compress(raw, preset=self.preset)

        wrapper = {
            "method": self.name,
            "meta": {"preset": self.preset},
            "data": comp,
        }

        # Ensure cw_* describes the exact transmitted wrapper size.
        b0 = pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)
        wrapper["meta"].update(compute_codeword_box_stats([len(b0) * 8]))
        b1 = pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)
        wrapper["meta"].update(compute_codeword_box_stats([len(b1) * 8]))

        return pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, b: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(b)

        # Backwards compatibility: old payloads might be directly-compressed bytes
        if isinstance(obj, (bytes, bytearray)):
            raw = lzma.decompress(obj)
            return pickle.loads(raw)

        comp = obj["data"]
        raw = lzma.decompress(comp)
        return pickle.loads(raw)
