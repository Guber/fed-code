"""Baseline (identity) compression method using pickle serialization.

This method exists primarily as a reference point (no quantization, no entropy coding).
For the uplink "codeword bits (per symbol / per unit)" plot, we define the atomic unit
as the *entire payload* (one unit per client payload), since pickle does not expose a
meaningful per-parameter code stream.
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
    - For codeword stats, treats one payload as one "unit" and logs cw_* based on
      exact transmitted payload size in bits.
    """

    name = "baseline"

    def __init__(self, **kwargs: Any):
        # Accept arbitrary kwargs so it plays nice with registry + sweep tooling.
        # Baseline ignores all compression-related parameters by design.
        pass

    def compress(self, d: Dict[str, torch.Tensor]) -> bytes:
        # Serialize the state_dict first (this is the baseline payload we historically sent).
        state_bytes = pickle.dumps(d, protocol=pickle.HIGHEST_PROTOCOL)

        # Wrap with method/meta so the runner can consistently extract experimental stats.
        # We compute stats based on the *actual transmitted bytes* of this wrapper.
        wrapper: Dict[str, Any] = {"method": self.name, "meta": {}, "data": state_bytes}

        # Fixed-point-ish: meta slightly affects pickle size; iterate twice and use the second.
        b0 = pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)
        stats0 = compute_codeword_box_stats([len(b0) * 8])
        wrapper["meta"] = stats0
        b1 = pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)

        # Recompute once more using the actual bytes length after stats were embedded.
        # This keeps the logged bits aligned with what is truly transmitted.
        stats1 = compute_codeword_box_stats([len(b1) * 8])
        wrapper["meta"] = stats1
        return pickle.dumps(wrapper, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, b: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(b)

        # Backwards compatibility: old baseline payloads were raw pickled state_dicts.
        if isinstance(obj, dict) and "data" in obj and isinstance(obj["data"], (bytes, bytearray)):
            return pickle.loads(obj["data"])
        return obj
