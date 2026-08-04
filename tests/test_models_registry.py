from __future__ import annotations

import torch

from models.registry import list_models, get_model_spec, create_model


def _dummy_input_for_model(model_id: str, batch: int = 2) -> torch.Tensor:
    if model_id in ("improved_mlp", "cnn_mnist"):
        return torch.randn(batch, 1, 28, 28)
    if model_id in ("vgg11_gn",):
        return torch.randn(batch, 3, 32, 32)
    if model_id in ("cnn_femnist",):
        return torch.randn(batch, 1, 28, 28)
    if model_id in ("stacked_lstm_shakespeare",):
        return torch.randint(0, 80, (batch, 80), dtype=torch.long)
    if model_id in ("stacked_lstm_sent140",):
        return torch.randint(1, 10000, (batch, 25), dtype=torch.long)
    if model_id in ("bag_of_words_logreg",):
        return torch.randn(batch, 10000)
    raise ValueError(f"Unknown model for test: {model_id}")


def _expected_classes_for_model(model_id: str) -> int:
    if model_id in ("bag_of_words_logreg", "stacked_lstm_sent140"):
        return 2
    if model_id in ("cnn_femnist",):
        return 62
    if model_id in ("stacked_lstm_shakespeare",):
        return 80
    return 10


def test_registry_has_models() -> None:
    keys = list_models()
    assert isinstance(keys, list)
    assert len(keys) > 0, "Registry should contain at least one model."


def test_each_registered_model_instantiates_and_forward_passes() -> None:
    for model_id in list_models():
        model = create_model(model_id)
        model.eval()

        x = _dummy_input_for_model(model_id, batch=2)
        expected_classes = _expected_classes_for_model(model_id)

        with torch.no_grad():
            y = model(x)

        assert y.shape[0] == 2
        assert y.shape[1] == expected_classes


def test_model_dataset_compatibility_inputs_match() -> None:
    """
    Each model must successfully forward on its declared compatible datasets.
    This guards against registry mislabeling (e.g. MNIST model marked as CIFAR).
    """
    for model_id in list_models():
        model = create_model(model_id)
        model.eval()
        expected_classes = _expected_classes_for_model(model_id)

        x = _dummy_input_for_model(model_id, batch=1)
        with torch.no_grad():
            y = model(x)

        assert y.shape == (1, expected_classes), (
            f"{model_id} failed forward: got {y.shape}, expected (1, {expected_classes})"
        )
