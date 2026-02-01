# delta_collect_utils.py
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from fl_compression.mappings import zigzag_encode
from fl_compression.quant import get_quant_spec

# -----------------------------
# Defaults (no extra CLI flags)
# -----------------------------
DEFAULT_EVERY_N_ROUNDS = 1
DEFAULT_SAMPLE_PER_ROUND = 50_000          # cap total sampled elements per round
DEFAULT_U_RESERVOIR_SIZE = 1_000_000       # stored unsigned u samples
DEFAULT_X_RESERVOIR_SIZE = 200_000         # stored float x samples (for Laplace fit)
DEFAULT_COLLECT_SEED = 0
DEFAULT_OUT_SUBDIR = "delta_samples"


# -----------------------------
# Reservoir sampler
# -----------------------------
class ReservoirSampler:
    """
    Classic reservoir sampling (Algorithm R) for streaming samples.

    Keeps a uniform sample of size k from a stream of unknown length.
    Deterministic given rng.
    """

    def __init__(self, capacity: int, dtype: np.dtype, rng: np.random.Generator):
        if capacity <= 0:
            raise ValueError("Reservoir capacity must be > 0")
        self.capacity = int(capacity)
        self.dtype = np.dtype(dtype)
        self.rng = rng
        self._buf = np.empty((self.capacity,), dtype=self.dtype)
        self._size = 0
        self._seen = 0  # total items seen across all add_batch calls

    @property
    def size(self) -> int:
        return int(self._size)

    @property
    def seen(self) -> int:
        return int(self._seen)

    def add_batch(self, arr: np.ndarray) -> None:
        arr = np.asarray(arr, dtype=self.dtype).reshape(-1)
        n = int(arr.size)
        if n == 0:
            return

        # Stream in (vectorized-ish; but keep correctness simple/robust)
        for v in arr:
            i = self._seen
            self._seen += 1

            if self._size < self.capacity:
                self._buf[self._size] = v
                self._size += 1
                continue

            # replace with probability capacity/(i+1)
            j = int(self.rng.integers(0, i + 1))
            if j < self.capacity:
                self._buf[j] = v

    def to_array(self) -> np.ndarray:
        return self._buf[: self._size].copy()


# -----------------------------
# Collection config + collector
# -----------------------------
@dataclass(frozen=True)
class DeltaCollectConfig:
    enabled: bool = False
    every_n_rounds: int = DEFAULT_EVERY_N_ROUNDS
    sample_per_round: int = DEFAULT_SAMPLE_PER_ROUND
    u_reservoir_size: int = DEFAULT_U_RESERVOIR_SIZE
    x_reservoir_size: int = DEFAULT_X_RESERVOIR_SIZE
    seed: int = DEFAULT_COLLECT_SEED
    out_subdir: str = DEFAULT_OUT_SUBDIR


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _round_seed(base_seed: int, round_idx: int) -> int:
    # deterministic per-round RNG stream
    # (simple mixing; avoids requiring Python's hash randomization)
    return int((base_seed * 1_000_003 + (round_idx + 1) * 9_973) & 0xFFFFFFFF)


def _sample_tensor_values(
    t: torch.Tensor,
    n: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    """
    Sample up to n elements from tensor t uniformly at random.
    Uses sampling WITH replacement for speed and simplicity.
    Deterministic given rng.
    """
    flat = t.view(-1)
    numel = int(flat.numel())
    if numel <= 0 or n <= 0:
        return flat[:0]

    take = min(int(n), numel)
    # rng.integers produces numpy ints; convert to torch long
    idx = rng.integers(0, numel, size=(take,), endpoint=False, dtype=np.int64)
    idx_t = torch.from_numpy(idx).to(dtype=torch.long)
    return flat.index_select(0, idx_t)


def quantize_fixed_scale_to_ints(
    x: torch.Tensor,
    *,
    num_bits: int,
    delta_scale: float,
) -> torch.Tensor:
    """
    Match the integer-coder delta quantization pipeline:
      q = clamp(round(x / delta_scale), [min_value, max_value])

    Returns: int tensor (spec.dtype) on CPU.
    """
    spec = get_quant_spec(int(num_bits))
    scale = float(delta_scale)
    if scale <= 0:
        raise ValueError("delta_scale must be > 0")

    xf = x.detach().cpu().to(torch.float32).contiguous()
    q = torch.clamp((xf / scale).round(), spec.min_value, spec.max_value).to(spec.dtype)
    return q


def ints_to_u_zigzag(
    q: torch.Tensor,
    *,
    width_bits: int,
) -> np.ndarray:
    """
    Convert signed fixed-width ints -> unsigned zigzag u (python-int semantics),
    returned as np.int64 array.
    """
    # q is small int dtype; move to CPU list
    ints = [int(v) for v in q.view(-1).tolist()]
    us = [zigzag_encode(n, width_bits) for n in ints]
    return np.asarray(us, dtype=np.int64)


class DeltaCollector:
    """
    Collects:
      - x_samples: float deltas (for Laplace fit)
      - u_samples: zigzag( round(x/delta_scale) clipped ) (for PMF/expected-bits)
    """

    def __init__(self, config: DeltaCollectConfig):
        self.cfg = config
        self._rng_global = np.random.default_rng(int(self.cfg.seed))

        self._x_res = ReservoirSampler(
            capacity=self.cfg.x_reservoir_size,
            dtype=np.float32,
            rng=np.random.default_rng(int(self.cfg.seed) ^ 0xA5A5A5A5),
        )
        self._u_res = ReservoirSampler(
            capacity=self.cfg.u_reservoir_size,
            dtype=np.int64,
            rng=np.random.default_rng(int(self.cfg.seed) ^ 0x5A5A5A5A),
        )

        # meta counters
        self._rounds_collected = 0
        self._total_values_sampled = 0

    @property
    def rounds_collected(self) -> int:
        return int(self._rounds_collected)

    @property
    def total_values_sampled(self) -> int:
        return int(self._total_values_sampled)

    def maybe_collect(
        self,
        *,
        round_idx: int,
        update_dict: Dict[str, torch.Tensor],
        delta_scale: float,
        num_bits: int,
    ) -> None:
        """
        Called by FL loop. Safe no-op if disabled or not this round.
        """
        if not self.cfg.enabled:
            return
        if self.cfg.every_n_rounds <= 0:
            return
        if (round_idx % int(self.cfg.every_n_rounds)) != 0:
            return

        # per-round RNG to keep sampling stable even if code around it changes slightly
        rng = np.random.default_rng(_round_seed(self.cfg.seed, int(round_idx)))

        budget = int(self.cfg.sample_per_round)
        if budget <= 0:
            return

        # sample across tensors until budget exhausted
        # (simple fair-ish approach: iterate stable key order; sample a chunk from each)
        keys = sorted(update_dict.keys())
        if not keys:
            return

        # chunk size per tensor to spread samples out (but still allow early tensors)
        per_tensor_cap = max(256, budget // max(1, len(keys)))

        collected_any = False

        for k in keys:
            if budget <= 0:
                break

            t = update_dict[k]
            if not isinstance(t, torch.Tensor):
                continue
            if t.numel() == 0:
                continue

            take = min(budget, per_tensor_cap)

            # sample x values
            x_s = _sample_tensor_values(t.detach().cpu().to(torch.float32), take, rng=rng)
            if x_s.numel() == 0:
                continue

            x_np = x_s.numpy().astype(np.float32, copy=False)
            self._x_res.add_batch(x_np)

            # compute u values from sampled x (matching delta_mode quant + clamp + zigzag)
            q = quantize_fixed_scale_to_ints(x_s, num_bits=num_bits, delta_scale=delta_scale)
            u_np = ints_to_u_zigzag(q, width_bits=int(num_bits))
            self._u_res.add_batch(u_np)

            n_taken = int(x_s.numel())
            budget -= n_taken
            self._total_values_sampled += n_taken
            collected_any = True

        if collected_any:
            self._rounds_collected += 1

    def dump_to_run_dir(
        self,
        *,
        run_path: str | Path,
        meta: Dict[str, Any],
    ) -> Path:
        """
        Writes artifacts to:
          <run_path>/<out_subdir>/
            meta.json
            x_samples.npz
            u_samples.npz

        Returns output directory path.
        """
        out_dir = Path(run_path) / self.cfg.out_subdir
        _ensure_dir(out_dir)

        x_arr = self._x_res.to_array()
        u_arr = self._u_res.to_array()

        # meta.json
        meta_out = dict(meta)
        meta_out.update({
            "collector_config": asdict(self.cfg),
            "collector_rounds_collected": self.rounds_collected,
            "collector_total_values_sampled": self.total_values_sampled,
            "x_samples_count": int(x_arr.size),
            "u_samples_count": int(u_arr.size),
            "x_samples_dtype": str(x_arr.dtype),
            "u_samples_dtype": str(u_arr.dtype),
        })

        (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2, sort_keys=True), encoding="utf-8")

        # arrays
        np.savez_compressed(out_dir / "x_samples.npz", x=x_arr)
        np.savez_compressed(out_dir / "u_samples.npz", u=u_arr)

        return out_dir

    @staticmethod
    def load_artifacts(samples_dir: str | Path) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        """
        Load previously saved artifacts for analysis/tests.
        Returns: (meta, x_samples, u_samples)
        """
        d = Path(samples_dir)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        x = np.load(d / "x_samples.npz")["x"]
        u = np.load(d / "u_samples.npz")["u"]
        return meta, x, u
