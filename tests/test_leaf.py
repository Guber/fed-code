from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from data_utils_leaf import (
    LeafClientBundle,
    LeafDataError,
    LeafFemnistDataset,
    _merge_leaf_split,
    _select_user_ids,
    _validate_leaf_dir,
    load_leaf_client_bundle,
)


class TestLeafValidShardMerge:
    def test_two_shards_merge(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()

            shard1 = {
                "users": ["u1", "u2"],
                "user_data": {
                    "u1": {"x": [[1.0] * 784, [2.0] * 784], "y": [0, 1]},
                    "u2": {"x": [[3.0] * 784], "y": [2]},
                },
            }
            shard2 = {
                "users": ["u3"],
                "user_data": {
                    "u3": {"x": [[4.0] * 784], "y": [3]},
                },
            }

            (train_dir / "shard_00.json").write_text(json.dumps(shard1))
            (train_dir / "shard_01.json").write_text(json.dumps(shard2))

            result = _merge_leaf_split(train_dir)

            assert result["users"] == ["u1", "u2", "u3"]
            assert set(result["user_data"].keys()) == {"u1", "u2", "u3"}
            assert len(result["user_data"]["u1"]["x"]) == 2


class TestLeafMalformedShard:
    def test_missing_users_key(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()

            bad_shard = {
                "user_data": {
                    "u1": {"x": [[1.0] * 784], "y": [0]},
                }
            }
            (train_dir / "bad.json").write_text(json.dumps(bad_shard))

            with pytest.raises(LeafDataError, match="missing required keys"):
                _merge_leaf_split(train_dir)

    def test_mismatched_xy_lengths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()

            bad_shard = {
                "users": ["u1"],
                "user_data": {
                    "u1": {"x": [[1.0] * 784], "y": [0, 1]},
                },
            }
            (train_dir / "bad.json").write_text(json.dumps(bad_shard))

            with pytest.raises(LeafDataError, match="mismatched sample counts"):
                _merge_leaf_split(train_dir)

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()

            (train_dir / "bad.json").write_text("not valid json {")

            with pytest.raises(LeafDataError, match="Malformed JSON"):
                _merge_leaf_split(train_dir)


class TestLeafDuplicateUsers:
    def test_duplicate_user_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()

            shard1 = {
                "users": ["u1"],
                "user_data": {
                    "u1": {"x": [[1.0] * 784], "y": [0]},
                },
            }
            shard2 = {
                "users": ["u1"],
                "user_data": {
                    "u1": {"x": [[2.0] * 784], "y": [1]},
                },
            }

            (train_dir / "s1.json").write_text(json.dumps(shard1))
            (train_dir / "s2.json").write_text(json.dumps(shard2))

            with pytest.raises(LeafDataError, match="Duplicate"):
                _merge_leaf_split(train_dir)


class TestLeafHierarchyPreservation:
    def test_hierarchies_merged(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()

            shard1 = {
                "users": ["u1"],
                "user_data": {
                    "u1": {"x": [[1.0] * 784], "y": [0]},
                },
                "hierarchies": [[["group_a"]]],
            }
            shard2 = {
                "users": ["u2"],
                "user_data": {
                    "u2": {"x": [[2.0] * 784], "y": [1]},
                },
                "hierarchies": [[["group_b"]]],
            }

            (train_dir / "s1.json").write_text(json.dumps(shard1))
            (train_dir / "s2.json").write_text(json.dumps(shard2))

            result = _merge_leaf_split(train_dir)

            assert "hierarchies" in result
            assert len(result["hierarchies"]) == 2


class TestLeafDeterministicSubsampling:
    def test_same_seed_same_selection(self):
        users = [f"u{i}" for i in range(100)]

        result_a = _select_user_ids(users, max_clients=None, client_frac=0.3, seed=42)
        result_b = _select_user_ids(users, max_clients=None, client_frac=0.3, seed=42)

        assert result_a == result_b

    def test_different_seed_different_selection(self):
        users = [f"u{i}" for i in range(100)]

        result_a = _select_user_ids(users, max_clients=None, client_frac=0.3, seed=42)
        result_b = _select_user_ids(users, max_clients=None, client_frac=0.3, seed=99)

        assert result_a != result_b

    def test_max_clients_limits(self):
        users = [f"u{i}" for i in range(100)]

        result = _select_user_ids(users, max_clients=10, client_frac=1.0, seed=0)

        assert len(result) == 10

    def test_client_frac_100_percent(self):
        users = [f"u{i}" for i in range(20)]

        result = _select_user_ids(users, max_clients=None, client_frac=1.0, seed=0)

        assert len(result) == 20


class TestLeafPoolSelection:
    def test_pool_size_exact(self):
        users = [f"u{i:04d}" for i in range(200)]

        result = _select_user_ids(users, pool_size=118, seed=0)

        assert len(result) == 118
        assert result == sorted(users)[:118]

    def test_pool_size_frac(self):
        users = [f"u{i}" for i in range(1000)]

        result = _select_user_ids(users, pool_size_frac=0.05, seed=42)

        assert len(result) == 50

    def test_pool_size_overrides_frac(self):
        users = [f"u{i}" for i in range(1000)]

        result = _select_user_ids(users, pool_size=50, pool_size_frac=0.1, seed=42)

        assert len(result) == 50

    def test_pool_size_deterministic(self):
        users = [f"u{i}" for i in range(200)]

        result_a = _select_user_ids(users, pool_size=118, seed=42)
        result_b = _select_user_ids(users, pool_size=118, seed=42)

        assert result_a == result_b

    def test_pool_size_frac_deterministic(self):
        users = [f"u{i}" for i in range(1000)]

        result_a = _select_user_ids(users, pool_size_frac=0.05, seed=42)
        result_b = _select_user_ids(users, pool_size_frac=0.05, seed=42)

        assert result_a == result_b

    def test_pool_size_frac_different_seeds(self):
        users = [f"u{i}" for i in range(1000)]

        result_a = _select_user_ids(users, pool_size_frac=0.05, seed=42)
        result_b = _select_user_ids(users, pool_size_frac=0.05, seed=99)

        assert result_a != result_b

    def test_backward_compat_max_clients(self):
        users = [f"u{i}" for i in range(100)]

        result = _select_user_ids(users, max_clients=10, pool_size=None, pool_size_frac=None, seed=0)

        assert len(result) == 10

    def test_pool_size_priority_over_max_clients(self):
        users = [f"u{i}" for i in range(200)]

        result = _select_user_ids(users, max_clients=10, pool_size=50, pool_size_frac=None, seed=0)

        assert len(result) == 50


class TestLeafRootValidation:
    def test_nonexistent_root_raises(self):
        with pytest.raises(FileNotFoundError):
            _validate_leaf_dir("/tmp/this_directory_does_not_exist_12345", "train")

    def test_file_not_directory_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "file"
            file_path.write_text("not a dir")

            with pytest.raises(NotADirectoryError):
                _validate_leaf_dir(file_path, "train")


@pytest.mark.integration
class TestLeafFemnistIntegration:
    def test_load_femnist_if_present(self):
        leaf_root = Path("./data/leaf")
        femnist_dir = leaf_root / "femnist" / "data"

        if not femnist_dir.exists() or not (femnist_dir / "train").exists():
            pytest.skip("FEMNIST data not present at ./data/leaf/femnist/data")

        bundle = load_leaf_client_bundle(
            dataset_name="femnist",
            leaf_root=str(leaf_root),
            max_clients=None,
            client_frac=1.0,
            seed=0,
        )

        assert isinstance(bundle, LeafClientBundle)
        assert bundle.dataset_name == "femnist"
        assert len(bundle.user_ids) > 0
        assert len(bundle.train_client_datasets) > 0
        assert bundle.test_dataset is not None
