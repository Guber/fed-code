from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch
from torch.utils.data import default_collate


@dataclass
class TaskSpec(ABC):
    task_id: str
    allowed_models: List[str] = field(default_factory=list)
    default_model: str = ""

    @abstractmethod
    def build_client_datasets(
        self,
        train_data: Dataset,
        test_data: Dataset,
        num_clients: Optional[int] = None,
        client_frac: float = 1.0,
        seed: int = 0,
        leaf_stat_test_frac: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Build client datasets from train/test data.

        Args:
            leaf_stat_test_frac: Fraction (0-1) of each client's train data to reserve
                as per-client test set. Enables stat_metrics.csv for non-LEAF datasets.
                Default 0.0 = disabled.

        Returns:
            Dict with keys:
                - "train_client_datasets": List[Dataset]
                - "test_dataset": Dataset
                - "client_ids": List[str]
                - "test_client_datasets": Optional[List[Dataset]] - per-client test datasets
                - "client_hierarchies": Optional[Dict[str, str]] - client hierarchy strings
        """
        raise NotImplementedError

    def collate_fn(self, batch: List[Any]) -> tuple:
        """Collate function for DataLoader. Default passthrough."""
        return default_collate(batch)

    @abstractmethod
    def loss_fn(self, outputs: Any, batch: tuple) -> torch.Tensor:
        """Compute loss from model outputs and batch."""
        raise NotImplementedError

    @abstractmethod
    def metrics_fn(self, outputs: Any, batch: tuple) -> Dict[str, float]:
        """
        Compute metrics from model outputs and batch.

        Returns:
            Dict of metric_name -> value (e.g., {"accuracy": 85.5})
        """
        raise NotImplementedError

    def num_classes(self) -> Optional[int]:
        """Return number of classes if known, else None."""
        return None

    def validate_model(self, model_id: str) -> None:
        """Validate that model_id is compatible with this task."""
        if model_id not in self.allowed_models:
            allowed = ", ".join(sorted(self.allowed_models))
            raise ValueError(
                f"Model '{model_id}' is not compatible with task '{self.task_id}'. "
                f"Allowed models: {allowed}."
            )