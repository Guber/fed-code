"""
Tensor serialization helpers.

Provides small utilities to:
- standardize state_dict tensors for encoding (CPU + contiguous), and
- convert tensors to/from raw bytes with shape + dtype metadata.
"""

from __future__ import annotations
import torch
import re
import numpy as np
from typing import Dict, Tuple


# NOTE:
# - With params-only FL -> should NOT skip biases.
SKIP_SUBSTRINGS = ("running_mean", "running_var", "num_batches_tracked")


def should_skip_key(k: str) -> bool:
    """
    Return True if a state_dict key should be stored raw (not entropy-coded).

    Used to avoid encoding non-parameter buffers that may not be stable across runs.
    """
    return any(s in k for s in SKIP_SUBSTRINGS)


def pack_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
   Normalize tensors for encoding/serialization.

   Moves tensors to CPU, detaches from autograd, and ensures contiguous layout.
   """
    # Standardize tensors for serialization/encoding
    return {k: v.detach().cpu().contiguous() for k, v in sd.items()}


def torch_dtype_to_np(dtype: torch.dtype) -> np.dtype:
    """Map a torch dtype to a corresponding numpy dtype for byte serialization."""
    mapping = {
        torch.float32: np.float32,
        torch.float64: np.float64,
        torch.float16: np.float16,
        torch.int8: np.int8,
        torch.uint8: np.uint8,
        torch.int16: np.int16,
        torch.int32: np.int32,
        torch.int64: np.int64,
        torch.bool: np.bool_,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype for serialization: {dtype}")
    return mapping[dtype]


def tensor_to_bytes(t: torch.Tensor) -> Tuple[Tuple[int, ...], str, bytes]:
    """
    Serialize a tensor to (shape, dtype_str, raw_bytes).

    The returned dtype is a numpy dtype string that can be fed to np.dtype().
    """
    t = t.detach().cpu().contiguous()
    shape = tuple(t.shape)
    np_dtype = torch_dtype_to_np(t.dtype)
    data = t.numpy().astype(np_dtype, copy=False).tobytes(order="C")
    return shape, str(np_dtype), data


def _normalize_dtype_str(dtype_repr) -> str:
    """
    Accepts common dtype representations and converts them to something np.dtype understands.
    Examples:
      - "float32" -> "float32"
      - "torch.float32" -> "float32"
      - "<class 'numpy.float32'>" -> "float32"
      - "numpy.float32" -> "float32"
      - np.float32 -> "float32"
      - torch.float32 -> "float32"
    """
    if hasattr(dtype_repr, "name"):  # numpy dtype
        return str(dtype_repr.name)
    if isinstance(dtype_repr, torch.dtype):
        return str(dtype_repr).replace("torch.", "")

    s = str(dtype_repr)

    if s.startswith("torch."):
        return s.replace("torch.", "")

    m = re.match(r"<class 'numpy\.(.+)'>", s)
    if m:
        return m.group(1)

    if s.startswith("numpy."):
        return s.replace("numpy.", "")

    return s


def bytes_to_tensor(shape, dtype_repr, data_bytes):
    """
    Deserialize a tensor from (shape, dtype_repr, raw_bytes).

    dtype_repr is flexible and may be a numpy dtype, torch dtype, or string.
    """
    np_dtype_str = _normalize_dtype_str(dtype_repr)
    np_dtype = np.dtype(np_dtype_str)

    arr = np.frombuffer(data_bytes, dtype=np_dtype).copy()
    arr = arr.reshape(shape)
    return torch.from_numpy(arr)
