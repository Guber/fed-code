from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset, Subset, default_collate, random_split

from models.tasks.base import TaskSpec
from data_utils import create_client_data, load_mnist_data, load_cifar_data


class ImageClassificationTaskSpec(TaskSpec):
    """
    TaskSpec for image classification (MNIST, CIFAR-10).

    Uses IID partitioning for client data.
    """

    def __init__(
        self,
        task_id: str,
        num_classes: int,
        allowed_models: List[str],
        default_model: str,
    ):
        super().__init__(
            task_id=task_id,
            allowed_models=allowed_models,
            default_model=default_model,
        )
        self._num_classes = num_classes

    def build_client_datasets(
        self,
        train_data: Dataset,
        test_data: Dataset,
        num_clients: Optional[int] = None,
        client_frac: float = 1.0,
        seed: int = 0,
        leaf_stat_test_frac: float = 0.0,
    ) -> Dict[str, Any]:
        if num_clients is None:
            num_clients = 10

        train_client_datasets = create_client_data(
            train_data, num_clients=num_clients, seed=seed, shuffle=True
        )

        client_ids = [f"client_{i}" for i in range(num_clients)]

        test_client_datasets: Optional[List[Dataset]] = None
        if leaf_stat_test_frac > 0 and leaf_stat_test_frac < 1.0:
            test_client_datasets = []
            rng = torch.Generator()
            rng.manual_seed(int(seed))
            for client_ds in train_client_datasets:
                client_len = len(client_ds)
                test_len = max(1, int(client_len * leaf_stat_test_frac))
                train_len = client_len - test_len
                train_subset, test_subset = random_split(
                    client_ds, [train_len, test_len], generator=rng
                )
                test_client_datasets.append(test_subset)

        return {
            "train_client_datasets": train_client_datasets,
            "test_dataset": test_data,
            "client_ids": client_ids,
            "test_client_datasets": test_client_datasets,
            "client_hierarchies": None,
            "leaf_num_users": None,
        }

    def collate_fn(self, batch: List[Any]) -> tuple:
        return default_collate(batch)

    def loss_fn(self, outputs: torch.Tensor, batch: tuple) -> torch.Tensor:
        _, targets = batch
        return torch.nn.functional.cross_entropy(outputs, targets)

    def metrics_fn(self, outputs: torch.Tensor, batch: tuple) -> Dict[str, float]:
        _, targets = batch
        predictions = outputs.argmax(dim=1)
        correct = (predictions == targets).sum().item()
        total = targets.size(0)
        accuracy = 100.0 * correct / total if total > 0 else 0.0
        return {"accuracy": accuracy}

    def num_classes(self) -> Optional[int]:
        return self._num_classes

    def load_data(self) -> tuple:
        if self.task_id == "cifar10":
            return load_cifar_data()
        return load_mnist_data()