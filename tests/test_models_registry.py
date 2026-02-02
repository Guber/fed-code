from __future__ import annotations

import torch

from models.registry import list_models, get_model_spec, create_model


def _dummy_input_for_dataset(dataset: str, batch: int = 2) -> torch.Tensor:
    if dataset == "mnist":
        return torch.randn(batch, 1, 28, 28)
    if dataset == "cifar10":
        return torch.randn(batch, 3, 32, 32)
    raise ValueError(f"Unknown dataset for test: {dataset}")


def test_registry_has_models() -> None:
    keys = list_models()
    assert isinstance(keys, list)
    assert len(keys) > 0, "Registry should contain at least one model."


def test_each_registered_model_instantiates_and_forward_passes() -> None:
    for model_id in list_models():
        spec = get_model_spec(model_id)
        model = create_model(model_id)
        model.eval()

        dataset = sorted(spec.datasets)[0]
        x = _dummy_input_for_dataset(dataset, batch=2)

        with torch.no_grad():
            y = model(x)

        assert y.shape[0] == 2
        assert y.shape[1] == 10


def test_model_dataset_compatibility_inputs_match() -> None:
    """
    Each model must successfully forward on *all* datasets it declares compatibility with.
    This guards against registry mislabeling (e.g. MNIST model marked as CIFAR).
    """
    for model_id in list_models():
        spec = get_model_spec(model_id)
        model = create_model(model_id)
        model.eval()

        for dataset in sorted(spec.datasets):
            x = _dummy_input_for_dataset(dataset, batch=1)
            with torch.no_grad():
                y = model(x)

            assert y.shape == (1, 10), (
                f"{model_id} failed forward on dataset={dataset}: got {y.shape}"
            )
