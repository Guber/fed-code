"""
Registry and factory for compression methods.

Provides a decorator-based registration mechanism and a stable
get_compression_method(name, **kwargs) entrypoint.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional, Type, TypeVar

T = TypeVar("T", bound="CompressionMethod")


class CompressionMethod(ABC):
    """
    Base interface for all compression methods.

    Required API:
      - compress(state_dict) -> bytes
      - decompress(payload_bytes) -> state_dict
    """

    name: str  # required on subclasses

    @abstractmethod
    def compress(self, state: Any, **kwargs: Any) -> bytes:
        """Compress a state_dict into a byte payload."""
        raise NotImplementedError

    @abstractmethod
    def decompress(self, payload: bytes, **kwargs: Any) -> Any:
        """Decompress a byte payload back into a state_dict."""
        raise NotImplementedError


# name -> constructor (usually the class itself)
_REGISTRY: Dict[str, Callable[..., CompressionMethod]] = {}


def register(arg: Optional[Any] = None) -> Callable[[Callable[..., CompressionMethod]], Callable[..., CompressionMethod]] | Callable[..., CompressionMethod]:
    """
    Register a CompressionMethod class by name.

    Supports both forms:
      @register
      class MyMethod(...): name = "my_method"

    and:
      @register("my_method")
      class MyMethod(...)
    """

    def _do_register(ctor: Callable[..., CompressionMethod], name: Optional[str] = None) -> Callable[..., CompressionMethod]:
        key = name or getattr(ctor, "name", None)
        if not key or not isinstance(key, str):
            raise ValueError(f"Registered method must define string .name (got {key!r})")
        if key in _REGISTRY:
            raise KeyError(f"Compression method already registered: {key}")
        _REGISTRY[key] = ctor
        return ctor

    # Case 1: used as @register on a class
    if callable(arg) and not isinstance(arg, str):
        return _do_register(arg)

    # Case 2: used as @register("name")
    name_arg = arg
    def _decorator(ctor: Callable[..., CompressionMethod]) -> Callable[..., CompressionMethod]:
        return _do_register(ctor, name=str(name_arg))
    return _decorator


def _ensure_registered() -> None:
    """
    Lazily import compression methods so decorators run.

    This avoids import-order and circular-dependency issues.
    """
    if _REGISTRY:
        return
    import fl_compression.methods  # noqa: F401


def get_compression_method(name: str, **kwargs: Any) -> CompressionMethod:
    """
    Instantiate a registered compression method by name.

    Raises KeyError if the method name is unknown.
    """
    _ensure_registered()

    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise KeyError(f"Unknown compression method: {name}. Available: {available}")

    ctor = _REGISTRY[name]
    return ctor(**kwargs)

def list_methods() -> list[str]:
    """Return sorted names of all registered compression methods."""
    _ensure_registered()
    return sorted(_REGISTRY.keys())