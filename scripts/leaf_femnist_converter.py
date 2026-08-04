from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class FemnistConvertError(ValueError):
    pass


def _ascii_class_to_label(ch: str) -> int:
    if len(ch) != 1:
        raise FemnistConvertError(f"Expected a single character for class mapping, got: {ch!r}")
    if ch.isdigit():
        return ord(ch) - ord("0")
    if "a" <= ch <= "z":
        return 10 + (ord(ch) - ord("a"))
    if "A" <= ch <= "Z":
        return 36 + (ord(ch) - ord("A"))
    raise FemnistConvertError(f"Unsupported FEMNIST class character: {ch!r}")


def _class_dir_name_to_label(name: str) -> int:
    name = str(name).strip()
    if len(name) == 2:
        try:
            ch = chr(int(name, 16))
            return _ascii_class_to_label(ch)
        except Exception:
            pass
    if len(name) == 1:
        return _ascii_class_to_label(name)
    raise FemnistConvertError(f"Could not infer FEMNIST label from class directory name: {name!r}")


def _iter_image_files(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            yield p


def _md5_file(path: Path) -> str | None:
    data = path.read_bytes()
    if not data:
        return None
    return hashlib.md5(data).hexdigest()


def _image_to_flattened_28x28(path: Path) -> list[int]:
    with Image.open(path) as img:
        img = img.convert("L")
        if img.size != (28, 28):
            img = img.resize((28, 28))
        return list(img.getdata())


def build_hash_to_label(raw_root: Path) -> tuple[dict[str, int], dict[str, int]]:
    by_class = raw_root / "by_class"
    if not by_class.exists():
        raise FemnistConvertError(f"Missing FEMNIST by_class directory: {by_class}")

    hash_to_label: dict[str, int] = {}
    stats = {
        "class_images_seen": 0,
        "class_hashes_added": 0,
        "class_empty_files_skipped": 0,
        "class_hash_collisions_same_label": 0,
        "class_hash_collisions_different_label": 0,
    }

    class_dirs = sorted([p for p in by_class.iterdir() if p.is_dir()])
    if not class_dirs:
        raise FemnistConvertError(f"No class directories found under: {by_class}")

    print(f"[build_hash_to_label] Scanning {len(class_dirs)} class directories...")
    for class_dir in class_dirs:
        label = _class_dir_name_to_label(class_dir.name)
        img_count = 0
        for img_path in _iter_image_files(class_dir):
            stats["class_images_seen"] += 1
            img_count += 1
            h = _md5_file(img_path)
            if h is None:
                stats["class_empty_files_skipped"] += 1
                continue

            existing = hash_to_label.get(h)
            if existing is None:
                hash_to_label[h] = label
                stats["class_hashes_added"] += 1
            elif existing == label:
                stats["class_hash_collisions_same_label"] += 1
            else:
                stats["class_hash_collisions_different_label"] += 1
        print(f"  [{class_dir.name}] label={label}, images={img_count}")

    print(f"[build_hash_to_label] Processed {stats['class_images_seen']} images, added {stats['class_hashes_added']} unique hashes")
    if stats["class_empty_files_skipped"]:
        print(f"  Skipped {stats['class_empty_files_skipped']} empty files")
    if stats["class_hash_collisions_same_label"]:
        print(f"  {stats['class_hash_collisions_same_label']} hash collisions (same label)")
    if stats["class_hash_collisions_different_label"]:
        print(f"  WARNING: {stats['class_hash_collisions_different_label']} hash collisions (different label)")

    if not hash_to_label:
        raise FemnistConvertError("No usable class hashes were extracted from by_class.")
    return hash_to_label, stats


def collect_writer_samples(raw_root: Path, hash_to_label: dict[str, int]) -> tuple[dict[str, list[tuple[list[int], int]]], dict[str, int]]:
    by_write = raw_root / "by_write"
    if not by_write.exists():
        raise FemnistConvertError(f"Missing FEMNIST by_write directory: {by_write}")

    writer_samples: dict[str, list[tuple[list[int], int]]] = defaultdict(list)
    stats = {
        "write_images_seen": 0,
        "write_empty_files_skipped": 0,
        "write_unmatched_hash_skipped": 0,
        "write_samples_kept": 0,
    }

    print(f"[collect_writer_samples] Processing by_write directory...")
    writers_found = set()
    for img_path in _iter_image_files(by_write):
        stats["write_images_seen"] += 1
        rel = img_path.relative_to(by_write)
        if len(rel.parts) < 2:
            continue

        writer_id = f"{rel.parts[0]}/{rel.parts[1]}"
        writers_found.add(writer_id)

        h = _md5_file(img_path)
        if h is None:
            stats["write_empty_files_skipped"] += 1
            continue

        label = hash_to_label.get(h)
        if label is None:
            stats["write_unmatched_hash_skipped"] += 1
            continue

        pixels = _image_to_flattened_28x28(img_path)
        writer_samples[writer_id].append((pixels, int(label)))
        stats["write_samples_kept"] += 1

    print(f"[collect_writer_samples] Scanned {stats['write_images_seen']} images from {len(writers_found)} writers")
    print(f"  Matched and kept: {stats['write_samples_kept']} samples")

    if not writer_samples:
        raise FemnistConvertError("No writer samples were collected from by_write.")
    return writer_samples, stats


def collect_class_samples(
    raw_root: Path,
    *,
    min_samples_per_class: int = 10,
) -> tuple[dict[str, list[tuple[list[int], int]]], dict[str, int]]:
    by_class = raw_root / "by_class"
    if not by_class.exists():
        raise FemnistConvertError(f"Missing FEMNIST by_class directory: {by_class}")

    class_samples: dict[str, list[tuple[list[int], int]]] = defaultdict(list)
    stats = {
        "class_dirs_seen": 0,
        "class_dirs_skipped": 0,
        "class_images_seen": 0,
        "class_samples_kept": 0,
    }

    print(f"[collect_class_samples] Processing by_class directory...")
    class_dirs = sorted([p for p in by_class.iterdir() if p.is_dir()])
    stats["class_dirs_seen"] = len(class_dirs)

    for class_dir in class_dirs:
        label = _class_dir_name_to_label(class_dir.name)
        class_id = f"class_{class_dir.name}"

        img_count = 0
        for img_path in _iter_image_files(class_dir):
            stats["class_images_seen"] += 1
            try:
                pixels = _image_to_flattened_28x28(img_path)
                class_samples[class_id].append((pixels, int(label)))
                stats["class_samples_kept"] += 1
                img_count += 1
            except Exception as e:
                continue

        if img_count < min_samples_per_class:
            stats["class_dirs_skipped"] += 1

    print(f"[collect_class_samples] Processed {stats['class_dirs_seen']} class directories")
    print(f"  Classes with >= {min_samples_per_class} samples: {len(class_samples)}")
    print(f"  Total samples kept: {stats['class_samples_kept']}")
    if stats["class_dirs_skipped"]:
        print(f"  Classes skipped (too few samples): {stats['class_dirs_skipped']}")

    if not class_samples:
        raise FemnistConvertError("No class samples collected from by_class.")
    return class_samples, stats


def split_user_samples(
    user_samples: dict[str, list[tuple[list[int], int]]],
    *,
    train_frac: float,
    seed: int,
    min_samples_per_user: int = 2,
) -> tuple[dict[str, dict[str, list[Any]]], dict[str, dict[str, list[Any]]], dict[str, int]]:
    rng = random.Random(int(seed))

    train_data: dict[str, dict[str, list[Any]]] = {}
    test_data: dict[str, dict[str, list[Any]]] = {}

    stats = {
        "users_seen": len(user_samples),
        "users_kept": 0,
        "users_skipped_too_small": 0,
        "train_samples_total": 0,
        "test_samples_total": 0,
    }

    print(f"[split_user_samples] Splitting {stats['users_seen']} users (train_frac={train_frac}, seed={seed})")
    for user_id in sorted(user_samples.keys()):
        samples = list(user_samples[user_id])
        if len(samples) < int(min_samples_per_user):
            stats["users_skipped_too_small"] += 1
            continue

        rng.shuffle(samples)

        n_total = len(samples)
        n_train = max(1, int(round(n_total * float(train_frac))))
        n_train = min(n_train, n_total - 1)
        n_test = n_total - n_train
        if n_test <= 0:
            stats["users_skipped_too_small"] += 1
            continue

        train_samples = samples[:n_train]
        test_samples = samples[n_train:]

        train_data[user_id] = {
            "x": [x for x, _ in train_samples],
            "y": [int(y) for _, y in train_samples],
        }
        test_data[user_id] = {
            "x": [x for x, _ in test_samples],
            "y": [int(y) for _, y in test_samples],
        }

        stats["users_kept"] += 1
        stats["train_samples_total"] += len(train_samples)
        stats["test_samples_total"] += len(test_samples)

    print(f"[split_user_samples] Kept {stats['users_kept']} users, skipped {stats['users_skipped_too_small']} (too few samples)")
    print(f"  Train samples: {stats['train_samples_total']}, Test samples: {stats['test_samples_total']}")

    if not train_data or not test_data:
        raise FemnistConvertError("No usable users remained after train/test splitting.")

    return train_data, test_data, stats


def _write_leaf_shards(split_data: dict[str, dict[str, list[Any]]], split_dir: Path, shard_size: int) -> int:
    split_dir.mkdir(parents=True, exist_ok=True)

    users = sorted(split_data.keys())
    shard_count = 0
    total_users = len(users)

    print(f"[_write_leaf_shards] Writing {total_users} users to {split_dir.name}/ (shard_size={shard_size})")
    for shard_idx, start in enumerate(range(0, len(users), int(shard_size))):
        shard_users = users[start : start + int(shard_size)]
        payload = {
            "users": shard_users,
            "num_samples": [len(split_data[u]["y"]) for u in shard_users],
            "user_data": {u: split_data[u] for u in shard_users},
        }
        shard_path = split_dir / f"all_data_{shard_idx:04d}.json"
        shard_path.write_text(json.dumps(payload), encoding="utf-8")
        shard_count += 1

        if shard_idx == 0 or (shard_idx + 1) % 10 == 0 or shard_idx == (total_users // shard_size):
            print(f"  Wrote shard {shard_idx + 1}/{(total_users + shard_size - 1) // shard_size}")

    return shard_count


def convert_femnist_raw_to_leaf_json(
    *,
    raw_root: str | Path,
    output_root: str | Path,
    train_frac: float = 0.9,
    seed: int = 0,
    shard_size: int = 100,
    min_samples_per_user: int = 10,
    use_class_mode: bool = False,
) -> dict[str, int]:
    raw_root = Path(raw_root)
    output_root = Path(output_root)

    if not raw_root.exists():
        raise FemnistConvertError(f"FEMNIST raw root does not exist: {raw_root}")
    if train_frac <= 0.0 or train_frac >= 1.0:
        raise FemnistConvertError("train_frac must be in the open interval (0, 1).")
    if shard_size <= 0:
        raise FemnistConvertError("shard_size must be > 0")

    if use_class_mode:
        print("[convert_femnist_raw_to_leaf_json] Using CLASS-BASED mode (by_class)")
        class_samples, class_stats = collect_class_samples(
            raw_root,
            min_samples_per_class=min_samples_per_user,
        )
        train_data, test_data, split_stats = split_user_samples(
            class_samples,
            train_frac=train_frac,
            seed=seed,
            min_samples_per_user=min_samples_per_user,
        )
    else:
        print("[convert_femnist_raw_to_leaf_json] Using WRITER-BASED mode (by_write)")
        hash_to_label, hash_stats = build_hash_to_label(raw_root)
        writer_samples, write_stats = collect_writer_samples(raw_root, hash_to_label)
        train_data, test_data, split_stats = split_user_samples(
            writer_samples,
            train_frac=train_frac,
            seed=seed,
            min_samples_per_user=min_samples_per_user,
        )

    if output_root.exists():
        for child in output_root.iterdir():
            if child.is_dir():
                import shutil
                shutil.rmtree(child)
            else:
                child.unlink()
    output_root.mkdir(parents=True, exist_ok=True)

    train_shards = _write_leaf_shards(train_data, output_root / "train", shard_size=shard_size)
    test_shards = _write_leaf_shards(test_data, output_root / "test", shard_size=shard_size)

    stats = {
        "unique_hashes": len(hash_to_label) if not use_class_mode else 0,
        "train_users": len(train_data),
        "test_users": len(test_data),
        "train_shards": train_shards,
        "test_shards": test_shards,
        **split_stats,
    }
    if not use_class_mode:
        stats["class_images_seen"] = hash_stats["class_images_seen"]
        stats["class_hashes_added"] = hash_stats["class_hashes_added"]
        stats["write_images_seen"] = write_stats["write_images_seen"]
        stats["write_samples_kept"] = write_stats["write_samples_kept"]
    else:
        stats["class_images_seen"] = class_stats["class_images_seen"]
        stats["class_samples_kept"] = class_stats["class_samples_kept"]
    return stats
