from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import ConcatDataset, Dataset


LEAF_DATASETS = {"femnist", "sent140", "shakespeare"}


class LeafDataError(ValueError):
    """Raised when a LEAF shard or directory structure is malformed."""


def _validate_leaf_dir(path: str | Path, split_name: str) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"LEAF {split_name} directory does not exist: {p}")
    if not p.is_dir():
        raise NotADirectoryError(f"LEAF {split_name} path is not a directory: {p}")
    return p


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
    except json.JSONDecodeError as e:
        raise LeafDataError(f"Malformed JSON in shard '{path}': {e}") from e

    if not isinstance(obj, dict):
        raise LeafDataError(f"Shard '{path}' must contain a JSON object at the top level.")
    return obj


def _validate_shard_structure(obj: Dict[str, Any], path: Path) -> None:
    required = ("users", "user_data")
    missing = [k for k in required if k not in obj]
    if missing:
        raise LeafDataError(f"Shard '{path}' is missing required keys: {missing}")

    users = obj["users"]
    user_data = obj["user_data"]

    if not isinstance(users, list):
        raise LeafDataError(f"Shard '{path}' key 'users' must be a list.")
    if not isinstance(user_data, dict):
        raise LeafDataError(f"Shard '{path}' key 'user_data' must be a dict.")

    for user_id in users:
        if user_id not in user_data:
            raise LeafDataError(
                f"Shard '{path}' lists user '{user_id}' in 'users' but not in 'user_data'."
            )

    for user_id, payload in user_data.items():
        if not isinstance(payload, dict):
            raise LeafDataError(
                f"Shard '{path}' user_data['{user_id}'] must be an object with 'x' and 'y'."
            )
        if "x" not in payload or "y" not in payload:
            raise LeafDataError(
                f"Shard '{path}' user_data['{user_id}'] must contain both 'x' and 'y'."
            )
        xs = payload["x"]
        ys = payload["y"]
        if not isinstance(xs, list) or not isinstance(ys, list):
            raise LeafDataError(
                f"Shard '{path}' user_data['{user_id}']['x'] and ['y'] must both be lists."
            )
        if len(xs) != len(ys):
            raise LeafDataError(
                f"Shard '{path}' user '{user_id}' has mismatched sample counts: "
                f"len(x)={len(xs)} len(y)={len(ys)}."
            )


def _merge_leaf_split(split_dir: Path) -> Dict[str, Any]:
    shard_paths = sorted(split_dir.glob("*.json"))
    if not shard_paths:
        raise LeafDataError(f"No LEAF shard JSON files found in: {split_dir}")

    merged_users: List[str] = []
    merged_user_data: Dict[str, Dict[str, List[Any]]] = {}
    merged_hierarchies: Optional[List[Any]] = None
    seen_users = set()

    for shard_path in shard_paths:
        obj = _load_json(shard_path)
        _validate_shard_structure(obj, shard_path)

        users = obj["users"]
        user_data = obj["user_data"]
        hierarchies = obj.get("hierarchies")

        if hierarchies is not None:
            if not isinstance(hierarchies, list):
                raise LeafDataError(f"Shard '{shard_path}' key 'hierarchies' must be a list if present.")
            if merged_hierarchies is None:
                merged_hierarchies = []
            merged_hierarchies.extend(hierarchies)

        for user_id in users:
            if user_id in seen_users:
                raise LeafDataError(
                    f"Duplicate LEAF user '{user_id}' encountered across shards in '{split_dir}'."
                )
            seen_users.add(user_id)
            merged_users.append(user_id)

            payload = user_data[user_id]
            merged_user_data[user_id] = {
                "x": list(payload["x"]),
                "y": list(payload["y"]),
            }

    if not merged_users:
        raise LeafDataError(f"LEAF split directory '{split_dir}' contained no users.")

    out: Dict[str, Any] = {
        "users": merged_users,
        "user_data": merged_user_data,
    }
    if merged_hierarchies is not None:
        out["hierarchies"] = merged_hierarchies
    return out


def read_leaf_json(train_dir: str | Path, test_dir: str | Path) -> Dict[str, Any]:
    """
    Read preprocessed LEAF shards from:

      <data_root>/<dataset>/data/train/*.json
      <data_root>/<dataset>/data/test/*.json

    Returns a merged structure:
      {
        "train_data": {user_id: {"x": [...], "y": [...]}},
        "test_data": {user_id: {"x": [...], "y": [...]}},
        "users": [...],               # union of train/test users, stable sorted order
        "train_users": [...],
        "test_users": [...],
        "hierarchies": optional
      }
    """
    train_path = _validate_leaf_dir(train_dir, "train")
    test_path = _validate_leaf_dir(test_dir, "test")

    train_split = _merge_leaf_split(train_path)
    test_split = _merge_leaf_split(test_path)

    train_users = list(train_split["users"])
    test_users = list(test_split["users"])
    all_users = sorted(set(train_users) | set(test_users))

    out: Dict[str, Any] = {
        "train_data": train_split["user_data"],
        "test_data": test_split["user_data"],
        "users": all_users,
        "train_users": train_users,
        "test_users": test_users,
    }

    hierarchies: List[Any] = []
    if "hierarchies" in train_split:
        hierarchies.extend(train_split["hierarchies"])
    if "hierarchies" in test_split:
        hierarchies.extend(test_split["hierarchies"])
    if hierarchies:
        out["hierarchies"] = hierarchies

    return out


class LeafFemnistDataset(Dataset):
    """
    Torch dataset wrapper for LEAF FEMNIST user samples.

    LEAF FEMNIST stores each image as a flattened length-784 list.
    This wrapper converts samples to float32 tensors of shape (1, 28, 28)
    and applies the same rough normalization convention used by the MNIST path.
    """

    def __init__(self, x: Sequence[Sequence[float]], y: Sequence[int]):
        if len(x) != len(y):
            raise LeafDataError(f"FEMNIST dataset length mismatch: len(x)={len(x)} len(y)={len(y)}")

        self._x = list(x)
        self._y = [int(v) for v in y]

    def __len__(self) -> int:
        return len(self._y)

    def __getitem__(self, idx: int):
        raw = self._x[idx]
        label = self._y[idx]

        t = torch.tensor(raw, dtype=torch.float32)
        if t.numel() != 28 * 28:
            raise LeafDataError(
                f"Expected flattened FEMNIST image of length 784, got {int(t.numel())} at sample index {idx}."
            )

        t = t.view(1, 28, 28)

        # Normalize pixel scale if necessary.
        if float(t.max().item()) > 1.0:
            t = t / 255.0

        # Match the existing MNIST pipeline convention approximately.
        t = (t - 0.5) / 0.5
        return t, label


_LETTERS = "\n !\"&'(),-.0123456789:;>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz}"
_NUM_LETTERS = len(_LETTERS)


def _char_to_index(char: str) -> int:
    idx = _LETTERS.find(char)
    if idx == -1:
        raise LeafDataError(f"Invalid character in Shakespeare data: {char!r}")
    return idx


class LeafShakespeareDataset(Dataset):
    """
    Torch dataset wrapper for LEAF Shakespeare user samples.

    LEAF Shakespeare stores character sequences as lists of character strings.
    This wrapper converts character sequences to integer tensors for LSTM input.
    """

    def __init__(self, x: Sequence[Sequence[str]], y: Sequence[str]):
        if len(x) != len(y):
            raise LeafDataError(f"Shakespeare dataset length mismatch: len(x)={len(x)} len(y)={len(y)}")

        self._x = [list(seq) for seq in x]
        self._y = [_char_to_index(char) for char in y]

    def __len__(self) -> int:
        return len(self._y)

    def __getitem__(self, idx: int):
        sequence = self._x[idx]
        label = self._y[idx]

        indices = [_char_to_index(c) for c in sequence]
        tensor = torch.tensor(indices, dtype=torch.long)
        return tensor, label


def _build_vocabulary_from_data(train_data: Dict[str, Any], vocab_size: int = 10000) -> tuple[dict[str, int], int]:
    word_counts: dict[str, int] = {}
    for user_data in train_data.values():
        for words in user_data.get("x", []):
            if len(words) > 4:
                text = " ".join(words[4:])
                tokens = text.lower().split()
                for token in tokens:
                    cleaned = ''.join(c for c in token if c.isalnum())
                    if cleaned:
                        word_counts[cleaned] = word_counts.get(cleaned, 0) + 1

    sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    max_real_words = max(0, vocab_size - 2)
    for i, (word, _) in enumerate(sorted_words[:max_real_words], start=2):
        vocab[word] = i

    return vocab, len(vocab)


def _words_to_indices(words: list[str], vocab: dict[str, int]) -> list[int]:
    return [vocab.get(w, vocab["<UNK>"]) for w in words]


class LeafSent140Dataset(Dataset):
    """
    Torch dataset wrapper for LEAF sent140 user samples.

    LEAF sent140 stores tweets as lists of words.
    Labels are binary sentiment (0=negative, 1=positive).

    Supports two output modes:
    - use_bow=False (default): returns padded word indices (seq_len,) - for LSTM
    - use_bow=True: returns bag-of-words vector (vocab_size,) - for BoW LogReg
    """

    def __init__(
        self,
        x: Sequence[Sequence[str]],
        y: Sequence[int],
        vocab: Optional[dict[str, int]] = None,
        max_len: int = 25,
        use_bow: bool = False,
    ):
        if len(x) != len(y):
            raise LeafDataError(f"sent140 dataset length mismatch: len(x)={len(x)} len(y)={len(y)}")

        self._x_raw = [list(seq) for seq in x]
        self._y = list(y)
        self._vocab = vocab or {}
        self._max_len = max_len
        self._use_bow = use_bow
        self._vocab_size = max(self._vocab.values()) + 1 if self._vocab else 10000

    def __len__(self) -> int:
        return len(self._y)

    def __getitem__(self, idx: int):
        words = self._x_raw[idx]
        label = self._y[idx]

        if self._use_bow:
            bow = torch.zeros(self._vocab_size, dtype=torch.float)
            if len(words) > 4:
                text = " ".join(words[4:])
                tokens = text.lower().split()
                if self._vocab:
                    for token in tokens:
                        cleaned = ''.join(c for c in token if c.isalnum())
                        if cleaned and cleaned in self._vocab:
                            bow[self._vocab[cleaned]] += 1
            return bow, label

        if self._vocab:
            indices = _words_to_indices(words, self._vocab)
        else:
            indices = [hash(w) % 10000 for w in words]

        if len(indices) > self._max_len:
            indices = indices[: self._max_len]
        else:
            indices = indices + [0] * (self._max_len - len(indices))

        tensor = torch.tensor(indices, dtype=torch.long)
        return tensor, label


@dataclass(frozen=True)
class LeafClientBundle:
    dataset_name: str
    train_client_datasets: List[Dataset]
    test_dataset: Dataset
    user_ids: List[str]
    raw_data: Dict[str, Any]
    test_client_datasets: List[Dataset] = None
    client_hierarchies: Dict[str, str] = None
    total_users: int = 0


def _select_user_ids(
    user_ids: Sequence[str],
    *,
    max_clients: Optional[int] = None,
    client_frac: float = 1.0,
    seed: int = 0,
    pool_size: Optional[int] = None,
    pool_size_frac: Optional[float] = None,
) -> List[str]:
    ids = sorted(str(u) for u in user_ids)

    if not ids:
        raise LeafDataError("No LEAF users are available for selection.")

    if pool_size is not None and pool_size > 0:
        ids = ids[: int(pool_size)]
    elif pool_size_frac is not None and 0.0 < pool_size_frac <= 1.0:
        k = max(1, int(len(ids) * pool_size_frac))
        rng = random.Random(int(seed))
        ids = sorted(rng.sample(ids, k))
    else:
        if client_frac <= 0.0 or client_frac > 1.0:
            raise ValueError("client_frac must be in the range (0, 1].")

        if client_frac < 1.0:
            k = max(1, int(len(ids) * client_frac))
            rng = random.Random(int(seed))
            ids = sorted(rng.sample(ids, k))

        if max_clients is not None and max_clients > 0:
            ids = ids[: int(max_clients)]

    if not ids:
        raise LeafDataError("No LEAF users remained after applying selection filters.")
    return ids


def load_leaf_client_bundle(
    *,
    dataset_name: str,
    leaf_root: str | Path,
    max_clients: Optional[int] = None,
    client_frac: float = 1.0,
    seed: int = 0,
    pool_size: Optional[int] = None,
    pool_size_frac: Optional[float] = None,
    min_train_samples: Optional[int] = None,
    min_test_samples: Optional[int] = None,
    use_bow: bool = False,
) -> LeafClientBundle:
    dataset_name = str(dataset_name).strip().lower()
    if dataset_name not in LEAF_DATASETS:
        raise ValueError(
            f"Unknown LEAF dataset '{dataset_name}'. Supported CLI names: {sorted(LEAF_DATASETS)}"
        )

    if dataset_name != "femnist" and dataset_name != "shakespeare" and dataset_name != "sent140":
        raise NotImplementedError(
            f"LEAF dataset '{dataset_name}' is recognized by the CLI, but only 'femnist', "
            f"'shakespeare', and 'sent140' are implemented in this repository right now."
        )

    base = Path(leaf_root) / dataset_name / "data"
    merged = read_leaf_json(base / "train", base / "test")

    selected_user_ids = _select_user_ids(
        merged["users"],
        max_clients=max_clients,
        client_frac=client_frac,
        seed=seed,
        pool_size=pool_size,
        pool_size_frac=pool_size_frac,
    )

    train_client_datasets: List[Dataset] = []
    test_client_datasets: List[Dataset] = []

    train_data = merged["train_data"]
    test_data = merged["test_data"]

    client_hierarchies: Dict[str, str] = {}
    if "hierarchies" in merged:
        hierarchies_list = merged["hierarchies"]
        for i, user_id in enumerate(selected_user_ids):
            if i < len(hierarchies_list):
                client_hierarchies[user_id] = str(hierarchies_list[i])
            else:
                client_hierarchies[user_id] = ""

    sent140_vocab = None
    if dataset_name == "sent140":
        sent140_vocab, _ = _build_vocabulary_from_data(train_data)

    users_dropped_for_min_samples = 0
    filtered_user_ids = []

    for user_id in selected_user_ids:
        if user_id not in train_data:
            raise LeafDataError(f"Selected LEAF user '{user_id}' does not exist in train_data.")
        if user_id not in test_data:
            raise LeafDataError(f"Selected LEAF user '{user_id}' does not exist in test_data.")

        train_payload = train_data[user_id]
        test_payload = test_data[user_id]

        train_n = len(train_payload["y"])
        test_n = len(test_payload["y"])

        if min_train_samples is not None and train_n < min_train_samples:
            users_dropped_for_min_samples += 1
            continue
        if min_test_samples is not None and test_n < min_test_samples:
            users_dropped_for_min_samples += 1
            continue

        filtered_user_ids.append(user_id)

        if dataset_name == "femnist":
            train_client_datasets.append(LeafFemnistDataset(train_payload["x"], train_payload["y"]))
            test_client_datasets.append(LeafFemnistDataset(test_payload["x"], test_payload["y"]))
        elif dataset_name == "shakespeare":
            train_client_datasets.append(LeafShakespeareDataset(train_payload["x"], train_payload["y"]))
            test_client_datasets.append(LeafShakespeareDataset(test_payload["x"], test_payload["y"]))
        elif dataset_name == "sent140":
            train_client_datasets.append(
                LeafSent140Dataset(train_payload["x"], train_payload["y"], vocab=sent140_vocab, use_bow=use_bow)
            )
            test_client_datasets.append(
                LeafSent140Dataset(test_payload["x"], test_payload["y"], vocab=sent140_vocab, use_bow=use_bow)
            )

    if users_dropped_for_min_samples > 0:
        print(f"[INFO] {dataset_name}: {users_dropped_for_min_samples} users dropped due to minimum sample requirements")
        print(f"[INFO] Remaining users: {len(train_client_datasets)}")

    if len(train_client_datasets) == 0:
        raise LeafDataError(
            f"No users remain after applying minimum sample filters. "
            f"min_train_samples={min_train_samples}, min_test_samples={min_test_samples}. "
            f"Consider lowering thresholds or using a different pool selection."
        )

    return LeafClientBundle(
        dataset_name=dataset_name,
        train_client_datasets=train_client_datasets,
        test_dataset=ConcatDataset(test_client_datasets),
        user_ids=filtered_user_ids,
        raw_data=merged,
        test_client_datasets=test_client_datasets,
        client_hierarchies=client_hierarchies if client_hierarchies else None,
        total_users=len(merged["users"]),
    )
