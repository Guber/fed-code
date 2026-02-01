# compression_utils.py
from __future__ import annotations

# Public registry API (stable)
from fl_compression.registry import CompressionMethod, get_compression_method, register

# Shared helpers (stable imports for tools/scripts)
from fl_compression.bitstream import BitWriter, BitReader
from fl_compression.mappings import zigzag_encode, zigzag_decode

from fl_compression.tensor_codec import (
    SKIP_SUBSTRINGS,
    should_skip_key,
    pack_state_dict,
    torch_dtype_to_np,
    tensor_to_bytes,
    bytes_to_tensor,
)

# Coders (explicit)
from fl_compression.coders.elias import (
    elias_gamma_write, elias_gamma_read,
    elias_delta_write, elias_delta_read,
)
from fl_compression.coders.golomb_rice import (
    golomb_rice_write, golomb_rice_read,
    adaptive_golomb_rice_encode, adaptive_golomb_rice_decode,
)
from fl_compression.coders.exp_golomb import (
    exp_golomb_write, exp_golomb_read,
    exp_golomb_codeword_bits,
    AdaptiveEGState, aeg_update,
)
from fl_compression.coders.varint import (
    varint_decode_unsigned_stream, varint_encode_unsigned,
    leb128_encode_unsigned, leb128_decode_unsigned,
    varint_codeword_bits, varint_encode_unsigned_stream
)


from fl_compression.coders.huffman import (
    huffman_encode, huffman_decode, huffman_build_codebook,
)

# Import method modules so @register decorators run.
from fl_compression.methods import (  # noqa: F401
    baseline_method,
    lzma_wrap_method,
    quantization_method,
    torch_quantization_method,
    ternary_method,
    elias_gamma_method,
    elias_delta_method,
    golomb_rice_method,
    adaptive_golomb_rice_method,
    leb128_method,
    exp_golomb_method,
    adaptive_exp_golomb_method,
    huffman_method,
)
