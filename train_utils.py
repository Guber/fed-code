# train_utils.py
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.optim as optim
from torch.utils.data import DataLoader


class TrainingAbstractClass(ABC):
    @abstractmethod
    def train(self, model, data_loader, epochs: int = 1, lr: float = 0.1):
        """Train a model and return its state_dict()."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, model, test_data) -> float:
        """Evaluate a model on a dataset and return accuracy in percent."""
        raise NotImplementedError


@dataclass
class TrainingConfig:
    epochs: int = 5
    lr: float = 0.01
    batch_size: int = 32
    batch_size_eval: int = 1000
    optimizer: str = "sgd"  # "sgd" or "adam"
    momentum: float = 0.0
    weight_decay: float = 0.0
    device: Optional[str] = None  # "cpu", "cuda", or None for auto


class BasicTraining(TrainingAbstractClass):
    """
    Minimal, robust training implementation that works for MNIST + CIFAR-10 models,
    as long as the model architecture matches the dataset shape.
    """

    def __init__(self, config: Optional[TrainingConfig] = None):
        self.config = config or TrainingConfig()

    def _get_device(self) -> torch.device:
        # If user forced a device, validate it
        if self.config.device:
            if self.config.device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    "Requested --device cuda but CUDA is not available. "
                    "Install a CUDA-enabled PyTorch build or run with --device cpu."
                )
            return torch.device(self.config.device)

        # Auto mode
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _make_optimizer(self, model) -> optim.Optimizer:
        if self.config.optimizer == "adam":
            return optim.Adam(
                model.parameters(),
                lr=self.config.lr,
                weight_decay=self.config.weight_decay,
            )
        # default SGD
        return optim.SGD(
            model.parameters(),
            lr=self.config.lr,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay,
        )

    def train(self, model, data_loader, epochs: int = None, lr: float = None):
        device = self._get_device()
        model.to(device)
        model.train()

        epochs = self.config.epochs if epochs is None else epochs
        if lr is not None and lr != self.config.lr:
            # allow override per call if you want, but keep config as base
            self.config.lr = lr

        optimizer = self._make_optimizer(model)
        criterion = torch.nn.CrossEntropyLoss()

        for _ in range(epochs):
            for data, target in data_loader:
                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

        # Return CPU state dict for consistent downstream fl_compression/serialization
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        return state

    def evaluate(self, model, test_data) -> float:
        device = self._get_device()
        model.to(device)
        model.eval()

        correct = 0
        total = 0

        loader = DataLoader(test_data, batch_size=self.config.batch_size_eval, shuffle=False)

        with torch.no_grad():
            for data, target in loader:
                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)

                output = model(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)

        if total == 0:
            return 0.0
        return 100.0 * correct / total
