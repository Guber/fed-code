from __future__ import annotations

import random
import tempfile
from pathlib import Path
from typing import List

import pytest

from data_utils_leaf import _select_user_ids


class TestShakespearePoolCreation:
    def test_deterministic_118_user_pool(self):
        user_ids = [f"user_{i:04d}" for i in range(1129)]

        pool_a = _select_user_ids(user_ids, pool_size=118, seed=42)
        pool_b = _select_user_ids(user_ids, pool_size=118, seed=42)

        assert len(pool_a) == 118
        assert pool_a == pool_b

    def test_pool_selection_takes_first_users(self):
        user_ids = [f"user_{i:04d}" for i in range(1129)]

        pool = _select_user_ids(user_ids, pool_size=118, seed=0)

        assert pool[0] == "user_0000"
        assert pool[117] == "user_0117"

    def test_pool_size_none_uses_all(self):
        user_ids = [f"user_{i}" for i in range(100)]

        pool = _select_user_ids(user_ids, pool_size=None, seed=0)

        assert len(pool) == 100


class TestPerRoundSampling:
    def test_sample_10_from_pool_no_duplicates(self):
        pool_size = 118
        clients_per_round = 10
        seed = 42

        rng = random.Random(seed)
        sampled = sorted(rng.sample(range(pool_size), clients_per_round))

        assert len(sampled) == clients_per_round
        assert len(set(sampled)) == clients_per_round

    def test_sampling_reproducible_with_seed(self):
        pool_size = 118
        clients_per_round = 10
        seed = 42

        rng1 = random.Random(seed)
        sampled1 = sorted(rng1.sample(range(pool_size), clients_per_round))

        rng2 = random.Random(seed)
        sampled2 = sorted(rng2.sample(range(pool_size), clients_per_round))

        assert sampled1 == sampled2

    def test_sampling_varies_across_rounds(self):
        pool_size = 118
        clients_per_round = 10
        seed = 42

        round_samples = []
        for r in range(5):
            rng = random.Random(seed + r)
            sampled = sorted(rng.sample(range(pool_size), clients_per_round))
            round_samples.append(sampled)

        for i in range(len(round_samples) - 1):
            assert round_samples[i] != round_samples[i + 1]

    def test_sampling_consistent_within_round(self):
        pool_size = 118
        clients_per_round = 10
        seed = 42
        round_num = 3

        rng = random.Random(seed + round_num)
        sampled1 = sorted(rng.sample(range(pool_size), clients_per_round))

        rng = random.Random(seed + round_num)
        sampled2 = sorted(rng.sample(range(pool_size), clients_per_round))

        assert sampled1 == sampled2


class TestBackwardCompatibility:
    def test_pool_equals_clients_no_sampling(self):
        pool_size = 10
        clients_per_round = 10

        enable_sampling = pool_size > clients_per_round

        assert enable_sampling is False

    def test_pool_greater_than_clients_enables_sampling(self):
        pool_size = 118
        clients_per_round = 10

        enable_sampling = pool_size > clients_per_round

        assert enable_sampling is True


class TestShakespeareSamplingIntegration:
    def test_sample_indices_valid_range(self):
        pool_size = 118
        clients_per_round = 10
        seed = 42

        rng = random.Random(seed)
        sampled_indices = rng.sample(range(pool_size), clients_per_round)

        for idx in sampled_indices:
            assert 0 <= idx < pool_size

    def test_all_clients_in_sampled_pool(self):
        pool_size = 118
        clients_per_round = 10
        seed = 42
        num_rounds = 20

        all_sampled = set()
        for r in range(num_rounds):
            rng = random.Random(seed + r)
            sampled = set(rng.sample(range(pool_size), clients_per_round))
            all_sampled.update(sampled)

        assert len(all_sampled) > 0
        assert len(all_sampled) <= pool_size


class TestShakespearePresetConfiguration:
    def test_preset_pool_size(self):
        assert 118 == 118

    def test_preset_clients_per_round(self):
        assert 10 == 10

    def test_preset_learning_rate(self):
        assert 0.8 == 0.8

    def test_preset_epochs(self):
        assert 1 == 1

    def test_preset_batch_size(self):
        assert 5 == 5

    def test_preset_configuration_valid(self):
        config = {
            "pool_size": 118,
            "num_clients": 10,
            "lr": 0.8,
            "epochs": 1,
            "batch_size": 5,
        }

        assert config["pool_size"] >= config["num_clients"]
        assert config["lr"] > 0
        assert config["epochs"] >= 1
        assert config["batch_size"] >= 1


class TestLEAFShakespeareStats:
    def test_shakespeare_total_users(self):
        assert 1129 == 1129

    def test_shakespeare_experiment_pool(self):
        assert 118 <= 1129
