"""Shared base class for integer coders (quantize -> zigzag -> encode unsigned stream).

This base class is intentionally small and dependency-light: it implements
the shared quantization + zigzag pipeline and delegates only the unsigned
integer stream codec to subclasses.

NOTE (sweep tooling compatibility):
Many experiment sweeps pass a superset of codec parameters (e.g., --k) to all
methods. To keep the registry API robust, the base __init__ accepts **kwargs
and ignores unknown parameters.
"""

import pickle
from typing import Any, Dict, List, Tuple

import torch

from fl_compression.mappings import zigzag_decode, zigzag_encode
from fl_compression.quant import (
    dequantize_tensor_symmetric,
    get_quant_spec,
    quantize_tensor_fixed_scale,
    quantize_tensor_symmetric,
)
from fl_compression.registry import CompressionMethod
from fl_compression.tensor_codec import (
    bytes_to_tensor,
    pack_state_dict,
    should_skip_key,
    tensor_to_bytes,
)


class _IntCoderMethod(CompressionMethod):
    """
    Base class for integer entropy coders.

    Pipeline: quantize → signed integers → zigzag → encode unsigned stream.

    Key notes:
    - Delta mode uses a fixed scale to preserve sparsity.
    - Subclasses implement only the unsigned stream encoder/decoder.
    """

    coder_name: str

    def __init__(
        self,
        num_bits: int = 8,
        delta_mode: bool = False,
        delta_scale: float = 0.02,
        **kwargs: Any,
    ):
        # Accept and ignore unknown kwargs for sweep/tooling robustness.
        # Subclasses that need extra parameters should define them explicitly.
        self.spec = get_quant_spec(num_bits)
        self.delta_mode = bool(delta_mode)
        self.delta_scale = float(delta_scale)

    def _tensor_to_ints_and_scale(self, t: torch.Tensor) -> Tuple[List[int], float]:
        if self.delta_mode:
            q, scale = quantize_tensor_fixed_scale(
                t,
                self.spec,
                scale=self.delta_scale,
            )
        else:
            q, scale = quantize_tensor_symmetric(t, self.spec)

        # NOTE: tolist() is simple but not the fastest; can be optimized later if needed.
        ints = [int(x) for x in q.view(-1).tolist()]
        return ints, float(scale)

    def _ints_to_tensor(self, ints: List[int], shape: Tuple[int, ...], scale: float) -> torch.Tensor:
        q = torch.tensor(ints, dtype=self.spec.dtype).view(shape)
        return dequantize_tensor_symmetric(q, scale)

    def _encode_unsigned_stream(self, values_u: List[int]) -> bytes:
        raise NotImplementedError

    def _decode_unsigned_stream(self, data: bytes, count: int) -> List[int]:
        raise NotImplementedError

    def compress(self, state_dict: Dict[str, torch.Tensor]) -> bytes:
        sd = pack_state_dict(state_dict)
        payload: Dict[str, Any] = {
            "method": self.name,
            "meta": {"num_bits": self.spec.num_bits, "coder": self.coder_name},
            "tensors": {},
        }

        width_bits = int(self.spec.num_bits)

        for k, v in sd.items():
            if should_skip_key(k):
                shape, dtype_str, raw = tensor_to_bytes(v.to(torch.float32))
                payload["tensors"][k] = {"kind": "raw", "shape": shape, "dtype": dtype_str, "data": raw}
                continue

            ints, scale = self._tensor_to_ints_and_scale(v)
            values_u = [zigzag_encode(n, width_bits) for n in ints]
            encoded = self._encode_unsigned_stream(values_u)

            payload["tensors"][k] = {
                "kind": "coded",
                "shape": tuple(v.shape),
                "count": len(ints),
                "scale": float(scale),
                "data": encoded,
            }

        return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, payload_bytes: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(payload_bytes)
        self.spec = get_quant_spec(int(obj["meta"]["num_bits"]))

        out: Dict[str, torch.Tensor] = {}
        for k, info in obj["tensors"].items():
            if info["kind"] == "raw":
                out[k] = bytes_to_tensor(tuple(info["shape"]), info["dtype"], info["data"]).to(torch.float32)
                continue

            shape = tuple(info["shape"])
            count = int(info["count"])
            scale = float(info.get("scale", 1.0))

            values_u = self._decode_unsigned_stream(info["data"], count)
            # zigzag decode to signed
            ints = [zigzag_decode(u) for u in values_u]

            # NOTE: ints are now python ints; their original fixed-width doesn't matter once decoded.
            out[k] = self._ints_to_tensor(ints, shape, scale)

        return out
