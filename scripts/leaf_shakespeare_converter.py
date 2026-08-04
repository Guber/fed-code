from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


LETTERS = "\n !\"&'(),-.0123456789:;>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz}"
NUM_LETTERS = len(LETTERS)


class ShakespeareConvertError(ValueError):
    pass


def _char_to_index(char: str) -> int:
    idx = LETTERS.find(char)
    if idx == -1:
        raise ShakespeareConvertError(f"Invalid character: {char!r}")
    return idx


def _load_raw_shakespeare(text_path: Path) -> list[tuple[str, list[str]]]:
    with open(text_path, "r", encoding="utf-8") as f:
        content = f.read()

    user_data: dict[str, list[str]] = defaultdict(list)
    lines = content.split("\n")
    current_user = None

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("<< THIS TEXT"):
            continue

        parts = line.split(":", 1)
        if len(parts) == 2:
            current_user = parts[0].strip()
            dialogue = parts[1].strip()
        else:
            dialogue = line

        if current_user and dialogue:
            user_data[current_user].extend(list(dialogue))

    result = [(user, "".join(chars)) for user, chars in user_data.items() if len(chars) >= 80]
    return result


def _split_sequence(sequence: str, seq_length: int = 80) -> tuple[list[str], list[int]]:
    inputs = []
    targets = []
    for i in range(len(sequence) - seq_length):
        inputs.append(sequence[i : i + seq_length])
        targets.append(_char_to_index(sequence[i + seq_length]))
    return inputs, targets


def convert_shakespeare_raw_to_leaf_json(
    text_path: Path,
    output_root: Path,
    *,
    train_frac: float = 0.9,
    seed: int = 0,
    seq_length: int = 80,
    min_samples_per_user: int = 10,
) -> dict[str, Any]:
    rng = random.Random(seed)

    raw_data = _load_raw_shakespeare(text_path)
    if not raw_data:
        raise ShakespeareConvertError("No valid user data extracted from Shakespeare text.")

    user_sequences: dict[str, list[tuple[list[str], int]]] = defaultdict(list)

    for user, sequence in raw_data:
        inputs, targets = _split_sequence(sequence, seq_length)
        if len(inputs) >= min_samples_per_user:
            user_sequences[user] = list(zip(inputs, targets))

    all_users = sorted(user_sequences.keys())
    rng.shuffle(all_users)

    split_idx = int(len(all_users) * train_frac)
    train_users = all_users[:split_idx]
    test_users = all_users[split_idx:]

    train_data: dict[str, dict[str, Any]] = {}
    for user in train_users:
        seqs = user_sequences[user]
        inputs, targets = zip(*seqs)
        train_data[user] = {
            "x": [list(inp) for inp in inputs],
            "y": list(targets),
        }

    test_data: dict[str, dict[str, Any]] = {}
    for user in test_users:
        seqs = user_sequences[user]
        inputs, targets = zip(*seqs)
        test_data[user] = {
            "x": [list(inp) for inp in inputs],
            "y": list(targets),
        }

    train_output = output_root / "train"
    test_output = output_root / "test"
    train_output.mkdir(parents=True, exist_ok=True)
    test_output.mkdir(parents=True, exist_ok=True)

    shard_size = 100
    for split_name, split_data in [("train", train_data), ("test", test_data)]:
        users = sorted(split_data.keys())
        for i in range(0, len(users), shard_size):
            shard_users = users[i : i + shard_size]
            shard = {
                "users": shard_users,
                "user_data": {u: split_data[u] for u in shard_users},
            }
            shard_file = (train_output if split_name == "train" else test_output) / f"all_data_{i // shard_size:04d}.json"
            with open(shard_file, "w", encoding="utf-8") as f:
                json.dump(shard, f)

    return {
        "num_train_users": len(train_users),
        "num_test_users": len(test_users),
        "num_train_samples": sum(len(v["y"]) for v in train_data.values()),
        "num_test_samples": sum(len(v["y"]) for v in test_data.values()),
    }