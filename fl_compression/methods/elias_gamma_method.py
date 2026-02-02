# fl_compression/methods/elias_gamma_method.py

"""Elias-gamma integer coder method (quantize -> zigzag -> Elias-gamma bitstream).

Enhanced to log **experimental** codeword-length boxplot statistics (cw_*), computed
from *real measured* per-symbol bit lengths using BitWriter.tell_bits() deltas.

Atomic unit: one encoded unsigned integer symbol (zigzag-encoded quantized value).
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, List

import torch

from fl_compression.bitstream import BitWriter, BitReader
from fl_compression.coders.elias import elias_gamma_write, elias_gamma_read
from fl_compression.codeword_stats import compute_codeword_box_stats
from fl_compression.intcoders import _IntCoderMethod
from fl_compression.mappings import zigzag_encode, zigzag_decode
from fl_compression.quant import get_quant_spec
from fl_compression.registry import register
from fl_compression.tensor_codec import pack_state_dict, should_skip_key, tensor_to_bytes, bytes_to_tensor


@register
class EliasGammaMethod(_IntCoderMethod):
    """
    Elias-gamma coding on zigzag-encoded quantized integers.

    Pipeline: quantize → zigzag → Elias-gamma → bitstream.

    Key notes:
    - Elias-gamma requires positive integers; encodes u+1 and decodes u-1.
    - Logs cw_* statistics in payload["meta"] computed from true encoder output.
    """

    name = "elias_gamma"
    coder_name = "elias_gamma"

    # Keep the base helpers for compatibility / reuse.
    def _encode_unsigned_stream(self, values_u: List[int]) -> bytes:
        bw = BitWriter()
        for u in values_u:
            elias_gamma_write(bw, int(u) + 1)  # gamma needs >= 1
        return bw.finish()

    def _decode_unsigned_stream(self, data: bytes, count: int) -> List[int]:
        br = BitReader(data)
        out: List[int] = []
        for _ in range(count):
            x = elias_gamma_read(br)
            if x is None:
                break
            out.append(int(x) - 1)
        return out

    def compress(self, state_dict: Dict[str, torch.Tensor]) -> bytes:
        sd = pack_state_dict(state_dict)
        payload: Dict[str, Any] = {
            "method": self.name,
            "meta": {
                "num_bits": self.spec.num_bits,
                "coder": self.coder_name,
            },
            "tensors": {}
        }

        width_bits = int(self.spec.num_bits)

        # Aggregate experimental per-symbol codeword lengths across the whole payload
        all_cw_bits: List[int] = []

        for kname, v in sd.items():
            if should_skip_key(kname):
                shape, dtype_str, raw = tensor_to_bytes(v.to(torch.float32))
                payload["tensors"][kname] = {"kind": "raw", "shape": shape, "dtype": dtype_str, "data": raw}
                continue

            ints, scale = self._tensor_to_ints_and_scale(v)
            values_u = [zigzag_encode(int(n), width_bits) for n in ints]

            # Encode + measure true per-symbol bit lengths.
            bw = BitWriter()
            for u in values_u:
                b0 = bw.tell_bits()
                elias_gamma_write(bw, int(u) + 1)
                b1 = bw.tell_bits()
                all_cw_bits.append(int(b1 - b0))

            encoded = bw.finish()

            payload["tensors"][kname] = {
                "kind": "coded",
                "shape": tuple(v.shape),
                "count": len(ints),
                "scale": float(scale),
                "data": encoded
            }

        # Store cw_* stats in meta (lightweight; no raw arrays persisted)
        payload["meta"].update(compute_codeword_box_stats(all_cw_bits))

        return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, payload_bytes: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(payload_bytes)

        # Re-hydrate config from payload for correctness
        self.spec = get_quant_spec(int(obj["meta"]["num_bits"]))

        out: Dict[str, torch.Tensor] = {}
        for kname, info in obj["tensors"].items():
            if info["kind"] == "raw":
                out[kname] = bytes_to_tensor(tuple(info["shape"]), info["dtype"], info["data"]).to(torch.float32)
                continue

            shape = tuple(info["shape"])
            count = int(info["count"])
            scale = float(info.get("scale", 1.0))

            values_u = self._decode_unsigned_stream(info["data"], count)
            ints = [zigzag_decode(int(u)) for u in values_u]
            out[kname] = self._ints_to_tensor(ints, shape, scale)

        return out
