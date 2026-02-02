# tests/test_delta_collector.py
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest
import torch

from delta_collect_utils import (
    ReservoirSampler,
    DeltaCollector,
    DeltaCollectConfig,
    quantize_fixed_scale_to_ints,
    ints_to_u_zigzag,
)
from fl_compression.coders.exp_golomb import exp_golomb_codeword_bits
from fl_compression.coders.varint import varint_codeword_bits


def _gamma_bits(x: int) -> int:
    assert x >= 1
    return 2 * (x.bit_length() - 1) + 1


def _delta_bits(x: int) -> int:
    assert x >= 1
    n = x.bit_length()
    return _gamma_bits(n) + (n - 1)


def _rice_bits(u: int, k: int) -> int:
    assert u >= 0
    assert k >= 0
    q = u >> k
    return (q + 1) + k


def _pmf_from_u(u: np.ndarray, u_max: int) -> Tuple[np.ndarray, np.ndarray]:
    u = np.asarray(u).reshape(-1)
    clipped = np.where(u <= u_max, u, u_max + 1).astype(np.int64, copy=False)
    counts = np.bincount(clipped, minlength=u_max + 2).astype(np.float64, copy=False)
    pmf = counts / max(1.0, counts.sum())
    bins = np.arange(u_max + 2, dtype=np.int64)
    bins[-1] = u_max + 1
    return pmf, bins


def _expected_bits(pmf: np.ndarray, bins_u: np.ndarray, length_fn) -> float:
    p = np.asarray(pmf, dtype=np.float64)
    p = p / max(1e-18, p.sum())
    lens = np.fromiter((float(length_fn(int(u))) for u in bins_u), dtype=np.float64, count=bins_u.size)
    return float(np.sum(p * lens))


def test_reservoir_sampler_deterministic() -> None:
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)

    r1 = ReservoirSampler(capacity=50, dtype=np.int64, rng=rng1)
    r2 = ReservoirSampler(capacity=50, dtype=np.int64, rng=rng2)

    stream = np.arange(10_000, dtype=np.int64)
    # add in chunks
    for i in range(0, stream.size, 333):
        r1.add_batch(stream[i : i + 333])
        r2.add_batch(stream[i : i + 333])

    a1 = r1.to_array()
    a2 = r2.to_array()
    assert a1.shape == a2.shape
    assert np.array_equal(a1, a2)


def test_quantize_fixed_scale_rounding_and_clamp() -> None:
    # width=8 => clamp to [-128,127]
    x = torch.tensor([-1000.0, -1.6, -1.4, -0.6, -0.4, 0.4, 0.6, 1.4, 1.6, 1000.0], dtype=torch.float32)
    q = quantize_fixed_scale_to_ints(x, num_bits=8, delta_scale=1.0)
    q_np = q.cpu().numpy().astype(np.int64)

    # torch.round uses bankers rounding for .5; we avoid .5 values here
    assert q_np[0] == -128
    assert q_np[-1] == 127
    assert q_np[1] == -2
    assert q_np[2] == -1
    assert q_np[3] == -1
    assert q_np[4] == 0
    assert q_np[5] == 0
    assert q_np[6] == 1
    assert q_np[7] == 1
    assert q_np[8] == 2


def test_ints_to_u_zigzag_basic() -> None:
    q = torch.tensor([0, -1, 1, -2, 2, -3, 3], dtype=torch.int8)
    u = ints_to_u_zigzag(q, width_bits=8)
    # Zigzag: 0->0, -1->1, 1->2, -2->3, 2->4, ...
    assert u.tolist() == [0, 1, 2, 3, 4, 5, 6]


def test_collector_collects_and_dumps(tmp_path: Path) -> None:
    cfg = DeltaCollectConfig(enabled=True, every_n_rounds=1, sample_per_round=5000, u_reservoir_size=20000, x_reservoir_size=5000, seed=0)
    c = DeltaCollector(cfg)

    # Fake update dict
    update = {
        "w1": torch.randn(5000, dtype=torch.float32) * 0.1,
        "w2": torch.randn(5000, dtype=torch.float32) * 0.01,
    }

    c.maybe_collect(round_idx=0, update_dict=update, delta_scale=0.02, num_bits=8)
    assert c.rounds_collected == 1
    assert c.total_values_sampled > 0

    out = c.dump_to_run_dir(run_path=tmp_path, meta={"dataset": "mnist", "update_type": "delta", "num_bits": 8, "delta_scale": 0.02})
    assert (out / "meta.json").exists()
    assert (out / "x_samples.npz").exists()
    assert (out / "u_samples.npz").exists()

    meta2, x2, u2 = DeltaCollector.load_artifacts(out)
    assert meta2["dataset"] == "mnist"
    assert u2.size > 0
    assert x2.size > 0


def test_expected_bits_sanity_small_distribution() -> None:
    # Construct an artificial u distribution with a heavy mass at 0 and small tail.
    u = np.array([0] * 9000 + [1] * 600 + [2] * 250 + [3] * 100 + [10] * 50, dtype=np.int64)
    pmf, bins = _pmf_from_u(u, u_max=64)

    eb_gamma = _expected_bits(pmf, bins, lambda uu: _gamma_bits(uu + 1))
    eb_delta = _expected_bits(pmf, bins, lambda uu: _delta_bits(uu + 1))
    eb_rice0 = _expected_bits(pmf, bins, lambda uu: _rice_bits(uu, 0))
    eb_eg0 = _expected_bits(pmf, bins, lambda uu: exp_golomb_codeword_bits(int(uu), 0))
    eb_v7 = _expected_bits(pmf, bins, lambda uu: varint_codeword_bits(int(uu), 7, True))

    # Sanity: all finite and positive
    for v in [eb_gamma, eb_delta, eb_rice0, eb_eg0, eb_v7]:
        assert np.isfinite(v)
        assert v > 0.0

    # Typical expectation: delta coding tends to be >= gamma on average
    assert eb_delta >= eb_gamma

    # Rice with k=0 is unary-like and should be relatively large vs gamma for this distribution
    # (not guaranteed universally, but for this construction it should hold)
    assert eb_rice0 >= eb_gamma * 0.9


@pytest.mark.skipif("DELTA_ARTIFACT_DIR" not in os.environ, reason="Set DELTA_ARTIFACT_DIR to validate saved artifacts")
def test_validate_previous_artifacts_invariants() -> None:
    """
    Optional: validate previously collected artifacts.

    Usage:
      DELTA_ARTIFACT_DIR=runs/2026-01-18_.../delta_samples pytest -q

    Checks invariants that should hold regardless of dataset/method:
      - meta exists and has minimal keys
      - x/u arrays exist and non-empty (x might be empty if collection disabled; but then dir shouldn't exist)
      - PMF sums to ~1
      - expected bits are finite
    """
    d = Path(os.environ["DELTA_ARTIFACT_DIR"]).expanduser().resolve()
    meta, x, u = DeltaCollector.load_artifacts(d)

    assert isinstance(meta, dict)
    assert meta.get("dataset") in ("mnist", "cifar10", "cifar")

    assert u is not None and np.asarray(u).size > 0
    # x may be empty in some edge cases; prefer >0 but allow present-and-empty
    assert x is not None

    pmf, bins = _pmf_from_u(np.asarray(u), u_max=4096)
    s = float(pmf.sum())
    assert abs(s - 1.0) < 1e-9

    eb_gamma = _expected_bits(pmf, bins, lambda uu: _gamma_bits(uu + 1))
    eb_delta = _expected_bits(pmf, bins, lambda uu: _delta_bits(uu + 1))
    eb_eg0 = _expected_bits(pmf, bins, lambda uu: exp_golomb_codeword_bits(int(uu), 0))
    eb_v7 = _expected_bits(pmf, bins, lambda uu: varint_codeword_bits(int(uu), 7, True))
    eb_rice2 = _expected_bits(pmf, bins, lambda uu: _rice_bits(uu, 2))

    for v in [eb_gamma, eb_delta, eb_eg0, eb_v7, eb_rice2]:
        assert np.isfinite(v)
        assert v > 0.0
