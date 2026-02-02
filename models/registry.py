from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Set

import torch.nn as nn

from .mnist import ImprovedNN, CNN_MNIST
from .cifar import VGG


@dataclass(frozen=True)
class ModelSpec:
    id: str
    datasets: Set[str]          # e.g. {"mnist"} or {"cifar10"}
    factory: Callable[[], nn.Module]
    description: str


# ---- Registry ----
_REGISTRY: Dict[str, ModelSpec] = {
    # MNIST
    "improved_mlp": ModelSpec(
        id="improved_mlp",
        datasets={"mnist"},
        factory=lambda: ImprovedNN(),
        description="Improved MLP for MNIST (LayerNorm + Dropout). Default for MNIST.",
    ),
    "cnn_mnist": ModelSpec(
        id="cnn_mnist",
        datasets={"mnist"},
        factory=lambda: CNN_MNIST(),
        description="Simple CNN for MNIST (1x28x28).",
    ),

    # CIFAR10
    "vgg11_gn": ModelSpec(
        id="vgg11_gn",
        datasets={"cifar10"},
        factory=lambda: VGG("VGG11"),
        description="VGG11 for CIFAR-10 using GroupNorm (FL-friendly). Default for CIFAR10.",
    ),
}


def list_models() -> List[str]:
    return sorted(_REGISTRY.keys())


def get_model_spec(model_id: str) -> ModelSpec:
    try:
        return _REGISTRY[model_id]
    except KeyError:
        opts = ", ".join(list_models())
        raise ValueError(f"Unknown model '{model_id}'. Available: {opts}")


def validate_model_for_dataset(model_id: str, dataset: str) -> None:
    spec = get_model_spec(model_id)
    if dataset not in spec.datasets:
        allowed = ", ".join(sorted(spec.datasets))
        raise ValueError(
            f"Model '{model_id}' is not compatible with dataset '{dataset}'. "
            f"Allowed datasets for this model: {allowed}."
        )


def default_model_for_dataset(dataset: str) -> str:
    if dataset == "mnist":
        return "improved_mlp"
    if dataset == "cifar10":
        return "vgg11_gn"
    raise ValueError(f"Unknown dataset '{dataset}'. No default model is defined.")


def create_model(model_id: str) -> nn.Module:
    spec = get_model_spec(model_id)
    return spec.factory()
