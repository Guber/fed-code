from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset, default_collate

from models.tasks.base import TaskSpec
from data_utils_leaf import load_leaf_client_bundle


NUM_CLASSES = 2
SEQ_LEN = 25


class LeafSent140TaskSpec(TaskSpec):
    """
    TaskSpec for LEAF sent140 (Twitter sentiment analysis).

    Binary sentiment classification (negative/positive).
    Default model: Bag-of-Words Logistic Regression (LEAF paper compliant).
    Also supports stacked LSTM as optional experimental model.
    """

    NUM_CLASSES = NUM_CLASSES
    ALLOWED_MODELS = ["stacked_lstm_sent140", "bag_of_words_logreg"]

    def __init__(self):
        super().__init__(
            task_id="leaf:sent140",
            allowed_models=self.ALLOWED_MODELS,
            default_model="bag_of_words_logreg",
        )

    def build_client_datasets(
        self,
        train_data: Dataset,
        test_data: Dataset,
        num_clients: Optional[int] = None,
        client_frac: float = 1.0,
        seed: int = 0,
        leaf_root: str = "./data/leaf",
        leaf_stat_test_frac: float = 0.0,
        pool_size: Optional[int] = None,
        pool_size_frac: Optional[float] = None,
        min_train_samples: Optional[int] = None,
        min_test_samples: Optional[int] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Build client datasets using LEAF loader.

        Args:
            train_data: Ignored (LEAF provides its own train data)
            test_data: Ignored (LEAF provides its own test data)
            num_clients: Clients per round (for sampling), NOT pool size
            client_frac: Fraction of users to sample (legacy, use pool_size/pool_size_frac)
            seed: Random seed for user sampling
            leaf_root: Root directory for LEAF data
            pool_size: Exact number of users to select for pool
            pool_size_frac: Fraction of users to select for pool
            min_train_samples: Minimum train samples per user
            min_test_samples: Minimum test samples per user
            model: Model ID to determine dataset output format (BoW vs LSTM)
        """
        use_bow = (model == "bag_of_words_logreg")
        
        bundle = load_leaf_client_bundle(
            dataset_name="sent140",
            leaf_root=Path(leaf_root),
            max_clients=None,
            client_frac=client_frac,
            seed=seed,
            pool_size=pool_size,
            pool_size_frac=pool_size_frac,
            min_train_samples=min_train_samples,
            min_test_samples=min_test_samples,
            use_bow=use_bow,
        )

        return {
            "train_client_datasets": bundle.train_client_datasets,
            "test_dataset": bundle.test_dataset,
            "client_ids": bundle.user_ids,
            "test_client_datasets": bundle.test_client_datasets,
            "client_hierarchies": bundle.client_hierarchies,
            "leaf_num_users": bundle.total_users,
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
        return self.NUM_CLASSES

    def load_data(self) -> tuple:
        return None, None