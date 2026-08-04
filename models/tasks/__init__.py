from __future__ import annotations

from typing import Dict, List

from models.tasks.base import TaskSpec
from models.tasks.image_classification import ImageClassificationTaskSpec
from models.tasks.leaf_femnist import LeafFemnistTaskSpec
from models.tasks.leaf_shakespeare import LeafShakespeareTaskSpec
from models.tasks.leaf_sent140 import LeafSent140TaskSpec


_SPECS: Dict[str, TaskSpec] = {}


def _configure_tasks():
    from models import registry as model_registry

    _SPECS["mnist"] = ImageClassificationTaskSpec(
        task_id="mnist",
        num_classes=10,
        allowed_models=["improved_mlp", "cnn_mnist"],
        default_model=model_registry.default_model_for_dataset("mnist"),
    )

    _SPECS["cifar10"] = ImageClassificationTaskSpec(
        task_id="cifar10",
        num_classes=10,
        allowed_models=["vgg11_gn"],
        default_model=model_registry.default_model_for_dataset("cifar10"),
    )

    _SPECS["leaf:femnist"] = LeafFemnistTaskSpec()

    _SPECS["leaf:shakespeare"] = LeafShakespeareTaskSpec()

    _SPECS["leaf:sent140"] = LeafSent140TaskSpec()


def get_task_spec(dataset: str) -> TaskSpec:
    dataset = dataset.strip().lower()

    if not _SPECS:
        _configure_tasks()

    if dataset not in _SPECS:
        available = ", ".join(sorted(_SPECS.keys()))
        raise ValueError(
            f"Unknown dataset '{dataset}'. Available tasks: {available}"
        )

    return _SPECS[dataset]


def list_tasks() -> List[str]:
    if not _SPECS:
        _configure_tasks()
    return sorted(_SPECS.keys())


__all__ = [
    "TaskSpec",
    "ImageClassificationTaskSpec",
    "LeafFemnistTaskSpec",
    "LeafShakespeareTaskSpec",
    "LeafSent140TaskSpec",
    "get_task_spec",
    "list_tasks",
]