from __future__ import annotations

from typing import Dict, List, Optional

from models.tasks.base import TaskSpec


_REGISTRY: Dict[str, type[TaskSpec]] = {}


def register_task(task_id: str, task_class: type[TaskSpec]) -> None:
    """Register a TaskSpec class for a dataset identifier."""
    _REGISTRY[task_id] = task_class


def get_task_spec(dataset: str) -> TaskSpec:
    """
    Get TaskSpec instance for a dataset.

    Args:
        dataset: Dataset identifier (e.g., "mnist", "cifar10", "leaf:femnist")

    Returns:
        TaskSpec instance for the dataset
    """
    dataset = dataset.strip().lower()

    if dataset not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(
            f"Unknown dataset '{dataset}'. Available tasks: {available}"
        )

    return _REGISTRY[dataset]()


def list_tasks() -> List[str]:
    """List all registered task IDs."""
    return sorted(_REGISTRY.keys())


def default_task_for_dataset(dataset: str) -> str:
    """Get the default task ID for a dataset."""
    dataset = dataset.strip().lower()
    return dataset


__all__ = [
    "register_task",
    "get_task_spec",
    "list_tasks",
    "default_task_for_dataset",
    "TaskSpec",
]