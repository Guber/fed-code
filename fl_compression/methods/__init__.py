"""
Register all compression methods.

Importing this module populates the registry via @register decorators.
"""

from .baseline_method import BaselineCompression  # noqa: F401
from .quantization_method import QuantizationMethod  # noqa: F401
from .torch_quantization_method import TorchQuantizationMethod  # noqa: F401
from .ternary_method import TernaryPackedMethod  # noqa: F401

from .elias_gamma_method import EliasGammaMethod  # noqa: F401
from .elias_delta_method import EliasDeltaMethod  # noqa: F401
from .golomb_rice_method import GolombRiceMethod  # noqa: F401
from .adaptive_golomb_rice_method import AdaptiveGolombRiceMethod  # noqa: F401
from .leb128_method import Leb128Method  # noqa: F401
from .exp_golomb_method import ExpGolombMethod  # noqa: F401
from .adaptive_exp_golomb_method import AdaptiveExpGolombMethod  # noqa: F401
from .huffman_method import HuffmanMethod  # noqa: F401
from .lzma_wrap_method import LzmaMethod  # noqa: F401
from .adaptive_leb128_method import AdaptiveLeb128Method  # noqa: F401