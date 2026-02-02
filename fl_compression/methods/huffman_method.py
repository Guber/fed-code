# fl_compression/methods/huffman_method.py

"""Huffman compression method for quantized integer tensors (payload includes codebook).

Enhanced to log **experimental** codeword-length boxplot statistics (cw_*), computed from
*real measured* codeword bit lengths implied by the actual Huffman codebook used for the
encoded payload (no estimators).

Atomic unit: one encoded integer symbol (signed quantized integer), plus EOF symbol.
"""

from __future__ import annotations

import pickle
from typing import Dict, List, Any

import torch

from fl_compression.coders.huffman import huffman_build_codebook, huffman_encode, huffman_decode
from fl_compression.codeword_stats import compute_codeword_box_stats
from fl_compression.intcoders import _IntCoderMethod
from fl_compression.quant import get_quant_spec
from fl_compression.registry import register
from fl_compression.tensor_codec import pack_state_dict, should_skip_key, tensor_to_bytes, bytes_to_tensor


@register
class HuffmanMethod(_IntCoderMethod):
    """
    Huffman coding on quantized integer tensors.

    Pipeline: quantize → signed integers → Huffman coding.

    Key notes:
    - Does NOT apply ZigZag encoding.
    - Signed quantized integers are Huffman-coded directly.
    - Stores a per-payload codebook and EOF symbol in payload["meta"].
    - Logs cw_* statistics in payload["meta"] computed from the actual code lengths
      in the built codebook for the symbols present in this payload.
    """
    name = "huffman"
    coder_name = "huffman"

    def compress(self, state_dict: Dict[str, torch.Tensor]) -> bytes:
        sd = pack_state_dict(state_dict)

        all_symbols: List[int] = []
        per_key: Dict[str, Dict[str, Any]] = {}

        # Build ints+scale per tensor
        for kname, v in sd.items():
            if should_skip_key(kname):
                continue
            ints, scale = self._tensor_to_ints_and_scale(v)
            per_key[kname] = {"shape": tuple(v.shape), "count": len(ints), "scale": float(scale), "ints": ints}
            all_symbols.extend(ints)

        codebook, eof = huffman_build_codebook(all_symbols if all_symbols else [0])

        payload: Dict[str, Any] = {
            "method": self.name,
            "meta": {
                "num_bits": self.spec.num_bits,
                "coder": self.coder_name,
                "eof": eof,
                "codebook": codebook,
            },
            "tensors": {},
        }

        # Store skipped keys raw
        for kname, v in sd.items():
            if should_skip_key(kname):
                shape, dtype_str, raw = tensor_to_bytes(v.to(torch.float32))
                payload["tensors"][kname] = {"kind": "raw", "shape": shape, "dtype": dtype_str, "data": raw}

        # Store coded keys + collect exact codeword lengths from the chosen codebook
        cw_bits: List[int] = []

        # huffman_encode appends EOF at the end of each encoded stream.
        eof_len = len(codebook[eof])

        for kname, info in per_key.items():
            ints = info["ints"]
            for sym in ints:
                cw_bits.append(len(codebook[sym]))
            cw_bits.append(eof_len)

            encoded = huffman_encode(ints, codebook, eof)
            payload["tensors"][kname] = {
                "kind": "coded",
                "shape": info["shape"],
                "count": info["count"],
                "scale": info["scale"],
                "data": encoded,
            }

        payload["meta"].update(compute_codeword_box_stats(cw_bits))

        return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    def decompress(self, payload_bytes: bytes) -> Dict[str, torch.Tensor]:
        obj = pickle.loads(payload_bytes)

        # Re-hydrate spec from payload
        self.spec = get_quant_spec(int(obj["meta"]["num_bits"]))

        codebook = obj["meta"]["codebook"]
        eof = int(obj["meta"]["eof"])

        # Build reverse map for decoding
        reverse = {bits: int(sym) for sym, bits in codebook.items()}

        out: Dict[str, torch.Tensor] = {}
        for kname, info in obj["tensors"].items():
            if info["kind"] == "raw":
                out[kname] = bytes_to_tensor(tuple(info["shape"]), info["dtype"], info["data"]).to(torch.float32)
                continue

            if info["kind"] != "coded":
                raise ValueError(f"Unexpected tensor kind for {self.name}: {info['kind']}")

            shape = tuple(info["shape"])
            count = int(info["count"])
            scale = float(info.get("scale", 1.0))

            ints = huffman_decode(info["data"], reverse=reverse, eof=eof, count_hint=count)
            out[kname] = self._ints_to_tensor(ints, shape, scale)

        return out
