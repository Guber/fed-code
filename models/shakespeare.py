from __future__ import annotations

import torch
import torch.nn as nn


NUM_LETTERS = 80


class StackedLSTMShakespeare(nn.Module):
    """
    Stacked LSTM for Shakespeare next-character prediction.

    Architecture matches LEAF baseline:
    - Character embedding (80 chars → 8 dim)
    - 2-layer stacked LSTM (256 hidden units)
    - Dense output layer (80 classes)
    """

    def __init__(
        self,
        num_classes: int = NUM_LETTERS,
        embedding_dim: int = 8,
        hidden_dim: int = 256,
        num_layers: int = 2,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(num_classes, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        last_output = lstm_out[:, -1, :]
        return self.fc(last_output)