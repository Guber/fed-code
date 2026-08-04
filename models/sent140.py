from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn


DEFAULT_EMBS_PATH = Path("./data/leaf/sent140/embs.json")
VOCAB_SIZE_DEFAULT = 10000
SEQ_LEN_DEFAULT = 25
BOW_VOCAB_SIZE_DEFAULT = 10000


class BagOfWordsLogReg(nn.Module):
    """
    Bag-of-Words Logistic Regression for Twitter sentiment classification.

    This model matches the LEAF paper's Sent140 setup for bag-of-words features:
    - Input: sparse/dense bag-of-words vector (vocab_size dimensions)
    - Single linear layer mapping to 2-class sentiment output

    Architecture:
    - Linear(vocab_size, 2)
    - Raw logits output for cross-entropy loss
    """

    def __init__(
        self,
        vocab_size: int = BOW_VOCAB_SIZE_DEFAULT,
        num_classes: int = 2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.linear = nn.Linear(vocab_size, num_classes)
        nn.init.zeros_(self.linear.bias)
        nn.init.xavier_uniform_(self.linear.weight)
        with torch.no_grad():
            self.linear.weight.fill_(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # Handle Long input (word indices from LeafSent140Dataset) - convert to bag-of-words
        if x.dtype == torch.long:
            batch_size = x.size(0)
            bow = torch.zeros(batch_size, self.vocab_size, dtype=torch.float, device=x.device)
            indices = x.clamp(0, self.vocab_size - 1)
            bow.scatter_add_(1, indices, torch.ones_like(indices, dtype=torch.float))
            x = bow
        elif x.dim() == 3:
            x = x.squeeze(1)

        logits = self.linear(x)
        return logits


def load_glove_vocab(embs_path: Optional[Path] = None) -> Tuple[dict[str, int], int]:
    if embs_path is None:
        embs_path = DEFAULT_EMBS_PATH

    if not embs_path.exists():
        return {}, 0

    with open(embs_path, "r", encoding="utf-8") as f:
        embs_data = json.load(f)

    word_to_idx = embs_data.get("word_to_idx", {})
    vocab_size = len(word_to_idx) + 1

    return word_to_idx, vocab_size


class StackedLSTMSent140(nn.Module):
    """
    Stacked LSTM for Twitter sentiment classification.

    Architecture matches LEAF baseline:
    - Word embedding (vocab_size → 100)
    - 2-layer stacked LSTM (100 hidden units)
    - Dense(128) → ReLU → Dense(2)
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE_DEFAULT,
        embedding_dim: int = 100,
        hidden_dim: int = 100,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.0,
        pretrained_embeddings: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data = pretrained_embeddings

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.fc1 = nn.Linear(hidden_dim, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        lstm_out, (h_n, c_n) = self.lstm(embedded)
        last_output = lstm_out[:, -1, :]
        x = self.fc1(last_output)
        x = self.relu(x)
        x = self.fc2(x)
        return x