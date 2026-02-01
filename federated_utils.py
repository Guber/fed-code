# federated_utils.py

# federated_utils.py
"""
Federated learning simulation loop with:
- params-only communication (no buffers)
- update_type: full | delta
- update strategies: dense | sparse_threshold | topk (produce dense tensors with many zeros)
- adaptive delta_scale:
    - legacy: --adaptive_compression (maps to adaptive_scale_mode=zero_frac)
    - new modes: none | zero_frac | zero_frac_drift | zero_frac_drift_coder
- coder-aware scale search for ALL integer coders:
    leb128, adaptive_leb128
    exp_golomb, adaptive_exp_golomb
    golomb_rice, adaptive_golomb_rice
    elias_gamma, elias_delta
    huffman

NEW (optional, default disabled):
- uplink_byte_budget (bytes): reject candidate scales whose estimated uplink payload exceeds budget
- max_uplink_encode_time_ms (ms): reject candidate scales whose predicted encode time exceeds budget
  (prediction uses last observed encode_time_ms scaled by candidate_bits / last_bits)

Notes:
- "coder-aware" search estimates bits (fast) without calling compress() multiple times.
- For dense transmission, leb128 with payload_bits=7 is constant 8 bits/value; coder-aware won't change bytes
  unless you use sparse update strategies or payload_bits<7/adaptive_leb128 chooses <7.
"""

from __future__ import annotations

import json
import math
import pickle
import time
import heapq
from typing import Dict, List, Tuple, Any, Optional
import os
import torch
from torch.utils.data import DataLoader

import result_utils

# NEW: delta collection utilities (opt-in via --collect_deltas)
from delta_collect_utils import DeltaCollectConfig, DeltaCollector

from models.registry import (
    create_model,
    default_model_for_dataset,
    validate_model_for_dataset,
)

# Optional: these exist in your repo; used for bit estimates
# zigzag_encode requires (x, width_bits)
from fl_compression.mappings import zigzag_encode
from fl_compression.coders.varint import varint_codeword_bits

# === UNIFIED method-agnostic codeword debug print helper ===
def _print_codeword_debug(method_name: str, meta: dict):
    """
    Print unified codeword-length debug info for any compression method.

    Uses new cw_* fields if present, otherwise falls back to legacy
    codeword_bits_* fields. Missing values are printed as 'nan'.
    """
    def _get(*keys):
        for k in keys:
            if k in meta and meta[k] is not None:
                return meta[k]
        return None

    mean = _get("cw_mean_bits", "codeword_bits_mean")
    med = _get("cw_p50", "codeword_bits_median")
    mx = _get("cw_max", "codeword_bits_max")
    n = _get("cw_n")

    def _fmt(x, is_int=False):
        if x is None:
            return "nan"
        return str(int(x)) if is_int else f"{float(x):.3f}"

    extra = []
    if "k" in meta:
        extra.append(f"k={meta['k']}")
    if "k_avg" in meta:
        extra.append(f"k_avg={float(meta['k_avg']):.3f}")
    if "varint_payload_bits" in meta:
        extra.append(f"p={meta['varint_payload_bits']}")

    extra_s = (" " + " ".join(extra)) if extra else ""

    print(
        f"  [{method_name}]"
        f"{extra_s} "
        f"mean={_fmt(mean)} "
        f"med={_fmt(med)} "
        f"max={_fmt(mx, is_int=True)}"
        + (f" n={int(n)}" if n is not None else "")
    )


# -----------------------------
# Model registry helpers
# -----------------------------
def _resolve_model_id(dataset: str, run_config: Dict[str, Any]) -> str:
    # Allow run_config to override; otherwise use dataset default.
    model_id = str(run_config.get("model") or "").strip()
    if not model_id:
        model_id = default_model_for_dataset(dataset)

    validate_model_for_dataset(model_id, dataset)
    return model_id


def _param_keys(model: torch.nn.Module) -> List[str]:
    # Stable order matters for debugging/repro; keep list not set
    return [name for name, _ in model.named_parameters()]


def _to_canonical_tensor_dict(d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    # Make codec inputs stable: CPU + float32 + contiguous
    out: Dict[str, torch.Tensor] = {}
    for k, v in d.items():
        out[k] = v.detach().cpu().float().contiguous()
    return out


def _extract_params(state_dict: Dict[str, torch.Tensor], param_keys: List[str]) -> Dict[str, torch.Tensor]:
    return {k: state_dict[k] for k in param_keys}


def _sub_params(
    local_params: Dict[str, torch.Tensor],
    global_params: Dict[str, torch.Tensor],
    param_keys: List[str],
) -> Dict[str, torch.Tensor]:
    return {k: local_params[k] - global_params[k] for k in param_keys}


def _add_params(
    global_params: Dict[str, torch.Tensor],
    delta_params: Dict[str, torch.Tensor],
    param_keys: List[str],
) -> Dict[str, torch.Tensor]:
    return {k: global_params[k] + delta_params[k] for k in param_keys}


# -----------------------------
# Delta update strategies
# -----------------------------
def _apply_sparse_threshold(update: Dict[str, torch.Tensor], tau: float) -> Dict[str, torch.Tensor]:
    """
    Keeps only entries with |delta| >= tau, sets the rest to 0 (dense tensor with zeros).
    Works with all existing compressors (entropy coders benefit the most).
    """
    if tau <= 0:
        return update
    out: Dict[str, torch.Tensor] = {}
    for k, t in update.items():
        mask = t.abs() >= tau
        out[k] = torch.where(mask, t, torch.zeros_like(t))
    return out


def _apply_topk(update: Dict[str, torch.Tensor], k: int = 0, frac: float = 0.0) -> Dict[str, torch.Tensor]:
    """
    Global Top-K across ALL tensors: keep the K largest |delta| entries overall.
    If k<=0, uses frac (0..1) of total elements. Produces dense tensors with many zeros.
    """
    flats: List[torch.Tensor] = []
    for _, t in update.items():
        flats.append(t.view(-1))

    if not flats:
        return update

    all_flat = torch.cat(flats, dim=0)
    n = int(all_flat.numel())
    if n <= 0:
        return update

    if k <= 0:
        if frac <= 0.0:
            return update
        k = int(max(1, min(n, round(frac * n))))
    else:
        k = int(max(1, min(n, k)))

    abs_all = all_flat.abs()
    if k >= n:
        thr = 0.0
    else:
        thr = float(torch.topk(abs_all, k, largest=True, sorted=False).values.min().item())

    out: Dict[str, torch.Tensor] = {}
    for name, t in update.items():
        mask = t.abs() >= thr
        out[name] = torch.where(mask, t, torch.zeros_like(t))
    return out


def apply_update_strategy(
    update: Dict[str, torch.Tensor],
    strategy: str,
    sparse_threshold: float = 0.0,
    topk_k: int = 0,
    topk_frac: float = 0.0,
) -> Dict[str, torch.Tensor]:
    if strategy == "dense":
        return update
    if strategy == "sparse_threshold":
        return _apply_sparse_threshold(update, sparse_threshold)
    if strategy == "topk":
        return _apply_topk(update, k=topk_k, frac=topk_frac)
    raise ValueError(f"Unknown update_strategy={strategy}")


# -----------------------------
# Adaptivity helpers
# -----------------------------
def _zero_frac_exact(update: Dict[str, torch.Tensor]) -> float:
    tot = 0
    z = 0
    for _, t in update.items():
        tot += int(t.numel())
        z += int((t == 0).sum().item())
    return float(z) / float(max(1, tot))


def _zero_frac_rounding_estimate(update: Dict[str, torch.Tensor], delta_scale: float) -> float:
    """
    Estimate fraction of entries that will quantize to 0 with rounding:
      round(x/scale) == 0  <=>  |x| < scale/2
    """
    half = 0.5 * float(delta_scale)
    tot = 0
    z = 0
    for _, t in update.items():
        a = t.abs()
        tot += int(a.numel())
        z += int((a < half).sum().item())
    return float(z) / float(max(1, tot))


def _drift_rms(update: Dict[str, torch.Tensor]) -> float:
    """
    RMS delta magnitude: sqrt(mean(delta^2)).
    This is an explicit local-vs-global "model drift" signal.
    """
    tot = 0
    ssq = 0.0
    for _, t in update.items():
        x = t.detach().float().view(-1)
        tot += int(x.numel())
        ssq += float((x * x).sum().item())
    if tot <= 0:
        return 0.0
    return math.sqrt(ssq / float(tot))


def _parse_multipliers(s: str) -> List[float]:
    out: List[float] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(float(part))
        except Exception:
            pass
    return out if out else [0.7, 0.85, 1.0, 1.15, 1.3]


def _maybe_adapt_delta_scale(
    compression_obj: Any,
    update_dict: Dict[str, torch.Tensor],
    *,
    target_zero_frac: float,
    adapt_rate: float,
    delta_scale_min: float,
    delta_scale_max: float,
) -> Optional[float]:
    """
    Adapt delta_scale on compression_obj if it supports (delta_mode=True and has delta_scale attr).
    Returns new delta_scale if changed, else None.
    """
    # Only meaningful for integer-coder style compressors that use delta_mode + delta_scale
    if not hasattr(compression_obj, "delta_mode") or not getattr(compression_obj, "delta_mode", False):
        return None
    if not hasattr(compression_obj, "delta_scale"):
        return None

    scale = float(getattr(compression_obj, "delta_scale"))
    if scale <= 0:
        scale = 1e-6

    zero_frac = _zero_frac_rounding_estimate(update_dict, delta_scale=scale)
    err = float(target_zero_frac) - float(zero_frac)

    # positive err => want MORE zeros => increase scale
    # negative err => too many zeros => decrease scale
    factor = math.exp(err)  # mild multiplicative update for stability
    proposal = scale * factor

    # EMA smoothing
    new_scale = (1.0 - float(adapt_rate)) * scale + float(adapt_rate) * proposal
    new_scale = max(float(delta_scale_min), min(float(delta_scale_max), float(new_scale)))

    setattr(compression_obj, "delta_scale", float(new_scale))
    return float(new_scale)


# -----------------------------
# Coder-aware bit estimators (all integer coders)
# -----------------------------
def _quantized_values_u_from_update(
    update_dict: Dict[str, torch.Tensor],
    *,
    delta_scale: float,
    num_bits: int,
    sample_frac: float = 1.0,
    max_samples: int = 250_000,
) -> List[int]:
    """
    Convert float deltas -> quantized signed ints -> zigzag unsigned u values.
    This is the shared input for all integer-coder bit estimators.

    - Uses: q = round(delta / delta_scale), clamped to signed num_bits range.
    - zigzag_encode(q, width_bits=num_bits)
    """
    num_bits = int(max(2, num_bits))
    delta_scale = float(delta_scale if delta_scale > 0 else 1e-6)

    max_q = (1 << (num_bits - 1)) - 1
    min_q = -max_q

    values_u: List[int] = []
    # Sampling: simple stride sampling to avoid RNG + reproducibility headaches
    take_every = 1
    if sample_frac < 1.0:
        sample_frac = max(1e-6, float(sample_frac))
        take_every = int(max(1, round(1.0 / sample_frac)))

    count = 0
    for _, t in update_dict.items():
        q = torch.round(t.detach().cpu().float() / delta_scale).to(torch.int64)
        q = torch.clamp(q, min=min_q, max=max_q).view(-1)

        # stride sample
        if take_every > 1:
            q = q[::take_every]

        for v in q.tolist():
            values_u.append(int(zigzag_encode(int(v), width_bits=num_bits)))
            count += 1
            if count >= max_samples:
                return values_u

    return values_u


def _bits_elias_gamma_u(u: int) -> int:
    # Gamma coding needs positive integers. We code x = u + 1 (so u=0 is representable).
    x = int(u) + 1
    b = x.bit_length()
    # gamma length = 2*b - 1
    return 2 * b - 1


def _bits_elias_delta_u(u: int) -> int:
    # Delta coding needs positive integers. We code x = u + 1.
    x = int(u) + 1
    b = x.bit_length()  # length of x in bits
    # delta length = gamma(b) + (b - 1)
    return _bits_elias_gamma_u(b - 1) + (b - 1)


def _bits_rice_u(u: int, k: int) -> int:
    # Rice for nonnegative u: q = u >> k, r = k bits, unary(q) => q+1 bits
    k = int(max(0, k))
    return (int(u) >> k) + 1 + k


def _bits_exp_golomb_u(u: int, k: int) -> int:
    # Exp-Golomb(k) for nonnegative u:
    # q = u >> k; code length = 2*floor(log2(q+1)) + 1 + k
    k = int(max(0, k))
    q = int(u) >> k
    # floor(log2(q+1)) = bit_length(q+1) - 1
    m = (q + 1).bit_length() - 1
    return 2 * m + 1 + k


def _estimate_bits_huffman(values_u: List[int]) -> float:
    """
    Huffman expected bits for the empirical distribution (sum freq * code_len).
    This matches the optimal prefix code length under the histogram (no header overhead).
    """
    if not values_u:
        return 0.0

    # histogram
    freq: Dict[int, int] = {}
    for u in values_u:
        freq[u] = freq.get(u, 0) + 1

    if len(freq) == 1:
        # single symbol: can be coded with 1 bit trivially (or 0 in some schemes)
        n = next(iter(freq.values()))
        return float(n)

    # Huffman via heap (weight, node)
    heap: List[Tuple[int, Any]] = []
    for sym, w in freq.items():
        heap.append((w, sym))
    heapq.heapify(heap)

    # build tree
    while len(heap) > 1:
        w1, n1 = heapq.heappop(heap)
        w2, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, (n1, n2)))

    _, root = heap[0]

    # compute depths
    total_bits = 0

    def walk(node: Any, depth: int) -> None:
        nonlocal total_bits
        if isinstance(node, tuple):
            walk(node[0], depth + 1)
            walk(node[1], depth + 1)
        else:
            # leaf
            total_bits += int(freq[int(node)]) * int(depth)

    walk(root, 0)
    return float(total_bits)


def _estimate_bits_for_scale(
    compression_obj: Any,
    update_dict: Dict[str, torch.Tensor],
    *,
    delta_scale: float,
    num_bits: int,
    sample_frac: float = 1.0,
    max_samples: int = 250_000,
) -> Optional[float]:
    """
    Return estimated total bits for update_dict under the currently selected integer coder,
    at a given delta_scale. Returns None for unsupported coders.
    """
    name = str(getattr(compression_obj, "name", "")).strip()

    # Only meaningful for delta_mode integer coders
    if not hasattr(compression_obj, "delta_mode") or not getattr(compression_obj, "delta_mode", False):
        return None

    values_u = _quantized_values_u_from_update(
        update_dict,
        delta_scale=delta_scale,
        num_bits=num_bits,
        sample_frac=sample_frac,
        max_samples=max_samples,
    )

    if not values_u:
        return 0.0

    # --- varint / leb128 ---
    if name == "leb128":
        p = int(getattr(compression_obj, "varint_payload_bits", 7))
        byte_aligned = (p == 7)
        return float(sum(varint_codeword_bits(u, p, byte_aligned) for u in values_u))

    if name == "adaptive_leb128":
        best = None
        for p in (5, 6, 7):
            byte_aligned = (p == 7)
            bits = float(sum(varint_codeword_bits(u, p, byte_aligned) for u in values_u))
            if best is None or bits < best:
                best = bits
        return float(best if best is not None else 0.0)

    # --- exp-golomb ---
    if name == "exp_golomb":
        k = int(getattr(compression_obj, "k", getattr(compression_obj, "exp_golomb_k", 0)))
        return float(sum(_bits_exp_golomb_u(u, k) for u in values_u))

    if name == "adaptive_exp_golomb":
        # Prefer a live parameter if present; fall back to init_k.
        k = None
        for attr in ("k", "_k", "current_k", "init_k"):
            if hasattr(compression_obj, attr):
                try:
                    k = int(getattr(compression_obj, attr))
                    break
                except Exception:
                    pass
        if k is None:
            k = 0
        return float(sum(_bits_exp_golomb_u(u, int(k)) for u in values_u))

    # --- golomb-rice ---
    if name == "golomb_rice":
        k = int(getattr(compression_obj, "k", getattr(compression_obj, "rice_k", 2)))
        return float(sum(_bits_rice_u(u, k) for u in values_u))

    if name == "adaptive_golomb_rice":
        k = None
        for attr in ("k", "_k", "current_k", "init_k"):
            if hasattr(compression_obj, attr):
                try:
                    k = int(getattr(compression_obj, attr))
                    break
                except Exception:
                    pass
        if k is None:
            k = 2
        return float(sum(_bits_rice_u(u, int(k)) for u in values_u))

    # --- elias ---
    if name == "elias_gamma":
        return float(sum(_bits_elias_gamma_u(u) for u in values_u))

    if name == "elias_delta":
        return float(sum(_bits_elias_delta_u(u) for u in values_u))

    # --- huffman ---
    if name == "huffman":
        return float(_estimate_bits_huffman(values_u))

    return None


def _ceil_div(a: float, b: float) -> int:
    return int(math.ceil(float(a) / float(b))) if b != 0 else 0


# -----------------------------
# Federated Learning Simulation
# -----------------------------
class FederatedLearningSimulation:
    def __init__(
        self,
        num_rounds: int,
        num_clients: int,
        client_data,
        test_data,
        compression,
        training,
        dataset: str,
        update_type: str = "full",
        run_config: Optional[Dict[str, Any]] = None,
        downlink_protocol: str = "auto",  # NEW (kept as-is)
    ):
        self.num_rounds = num_rounds
        self.num_clients = num_clients
        self.client_data = client_data
        self.test_data = test_data
        self.compression = compression  # compress(dict)->bytes, decompress(bytes)->dict
        self.training = training
        self.dataset = dataset

        if update_type not in ("full", "delta"):
            raise ValueError("update_type must be 'full' or 'delta'")
        self.update_type = update_type

        if downlink_protocol not in ("auto", "full", "delta"):
            raise ValueError("downlink_protocol must be one of: auto, full, delta")
        self.downlink_protocol = downlink_protocol

        # Resolve "auto" to preserve legacy behavior but make it explicit in metadata
        if downlink_protocol == "auto":
            self.downlink_protocol_resolved = "delta" if update_type == "delta" else "full"
        else:
            self.downlink_protocol_resolved = downlink_protocol

        self.run_config = run_config or {}

        # ---- update strategy controls ----
        self.update_strategy = str(self.run_config.get("update_strategy", "dense"))
        self.sparse_threshold = float(self.run_config.get("sparse_threshold", 0.0))
        self.topk_k = int(self.run_config.get("topk_k", 0))
        self.topk_frac = float(self.run_config.get("topk_frac", 0.0))

        # ---- adaptive compression controls ----
        self.adaptive_compression = bool(self.run_config.get("adaptive_compression", False))
        self.adaptive_scale_mode = str(self.run_config.get("adaptive_scale_mode", "none"))

        self.target_zero_frac = float(self.run_config.get("target_zero_frac", 0.90))
        self.delta_scale_min = float(self.run_config.get("delta_scale_min", 1e-5))
        self.delta_scale_max = float(self.run_config.get("delta_scale_max", 1.0))
        self.adapt_rate = float(self.run_config.get("adapt_rate", 0.2))

        # drift prior knobs
        self.drift_alpha = float(self.run_config.get("drift_alpha", 1.0))
        self.drift_lambda = float(self.run_config.get("drift_lambda", 0.25))

        # coder-aware knobs
        self.coder_aware_multipliers = str(self.run_config.get("coder_aware_multipliers", "0.7,0.85,1.0,1.15,1.3"))
        self.coder_aware_zero_margin = float(self.run_config.get("coder_aware_zero_margin", 0.05))
        self.coder_aware_sample_frac = float(self.run_config.get("coder_aware_sample_frac", 0.05))
        self.coder_aware_max_samples = int(self.run_config.get("coder_aware_max_samples", 250_000))

        # ---- NEW: execution-context constraints (uplink-only) ----
        # Disabled by default (0 or None)
        self.uplink_byte_budget = int(self.run_config.get("uplink_byte_budget", 0) or 0)
        self.max_uplink_encode_time_ms = float(self.run_config.get("max_uplink_encode_time_ms", 0) or 0.0)

        # ---- per-client delta_scale state (prevents bleed across clients) ----
        init_scale = float(self.run_config.get("delta_scale", 0.01))
        self._delta_scale_per_client: List[float] = [init_scale for _ in range(self.num_clients)]

        # ---- NEW: per-client observed uplink encode cost (for time-budget prediction) ----
        # last observed "actual bits" and "encode time ms" after compression
        self._uplink_last_bits_per_client: List[float] = [0.0 for _ in range(self.num_clients)]
        self._uplink_last_encode_ms_per_client: List[float] = [0.0 for _ in range(self.num_clients)]

        # ---- NEW: delta collector (opt-in) ----
        collect_enabled = bool(self.run_config.get("collect_deltas", False)) and (self.update_type == "delta")
        self.delta_collector: Optional[DeltaCollector] = None
        if collect_enabled:
            self.delta_collector = DeltaCollector(DeltaCollectConfig(enabled=True))

    def federated_averaging(self, decoded_updates: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        avg: Dict[str, torch.Tensor] = {}
        keys = decoded_updates[0].keys()
        n = float(len(decoded_updates))
        for k in keys:
            avg[k] = sum(d[k] for d in decoded_updates) / n
        return avg

    def _baseline_bytes(self, obj: Dict[str, torch.Tensor]) -> int:
        return len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))

    def calculate_compression_rate(self, original_obj: Dict[str, torch.Tensor], payload: bytes) -> float:
        orig = self._baseline_bytes(original_obj)
        comp = len(payload)
        if orig == 0:
            return 0.0
        return 100.0 * (orig - comp) / orig

    def _current_delta_scale_for_collection(self) -> float:
        """
        Use the actual delta_scale that will be used by integer-coder compressors
        if available; otherwise fall back to run_config delta_scale.
        """
        if hasattr(self.compression, "delta_mode") and getattr(self.compression, "delta_mode", False):
            if hasattr(self.compression, "delta_scale"):
                try:
                    return float(getattr(self.compression, "delta_scale"))
                except Exception:
                    pass
        return float(self.run_config.get("delta_scale", 0.01))

    def _predict_encode_time_ms(self, client_idx: int, cand_bits: float) -> Optional[float]:
        """
        Very lightweight predictor:
          pred_ms = last_encode_ms * (cand_bits / last_bits)
        Returns None if there is no usable history.
        """
        last_bits = float(self._uplink_last_bits_per_client[client_idx])
        last_ms = float(self._uplink_last_encode_ms_per_client[client_idx])
        if last_bits <= 0.0 or last_ms <= 0.0:
            return None
        return float(last_ms) * (float(cand_bits) / float(last_bits))

    def run(self) -> Tuple[List[float], List[float], List[float]]:
        resolved_model_id = _resolve_model_id(self.dataset, self.run_config)

        global_model = create_model(resolved_model_id)
        param_keys = _param_keys(global_model)

        accuracy_per_round: List[float] = []
        uplink_compression_rates: List[float] = []
        downlink_compression_rates: List[float] = []

        run_path = result_utils.create_directory()
        print(run_path)
        self.run_dir = run_path

        run_meta = dict(self.run_config)
        run_meta.update(
            {
                "dataset": self.dataset,
                "update_type": self.update_type,
                "downlink_protocol": self.downlink_protocol,
                "downlink_protocol_resolved": self.downlink_protocol_resolved,
                "compression_method": getattr(self.compression, "name", self.compression.__class__.__name__),
                "num_clients": self.num_clients,
                "num_rounds": self.num_rounds,
                "model": resolved_model_id,  # store the model key, not class name
            }
        )
        result_utils.save_run_config(run_path, run_meta)

        # before the round loop
        batch_size = int(self.run_config.get("batch_size", 32))


        pin_memory = str(self.run_config.get("device", "")).startswith("cuda")

        client_loaders = []
        for i in range(self.num_clients):
            client_loaders.append(
                DataLoader(
                    self.client_data[i],
                    batch_size=batch_size,
                    shuffle=True,
                    pin_memory=pin_memory,
                )
            )

        client_models = [create_model(resolved_model_id) for _ in range(self.num_clients)]

        for r in range(self.num_rounds):
            print(f"Round {r + 1}/{self.num_rounds}")
            round_t0 = time.perf_counter()

            uplink_codeword_rows_this_round = []

            # global full state on CPU, then slice params
            global_state_cpu = {k: v.detach().cpu() for k, v in global_model.state_dict().items()}
            global_params = _extract_params(global_state_cpu, param_keys)

            client_payloads: List[bytes] = []
            uplink_rates_this_round: List[float] = []
            uplink_bytes_this_round: List[int] = []

            uplink_encode_s_this_round: List[float] = []
            uplink_decode_s_this_round: List[float] = []

            # NEW: collect per-round constraint info
            constraints_this_round: List[Dict[str, Any]] = []

            # Optional: show strategy once per round
            if self.update_type == "delta":
                print(f"  update_strategy={self.update_strategy}")
                if self.update_strategy == "sparse_threshold":
                    print(f"  sparse_threshold={self.sparse_threshold}")
                if self.update_strategy == "topk":
                    print(f"  topk_k={self.topk_k} topk_frac={self.topk_frac}")
                if self.adaptive_compression:
                    print(
                        f"  adaptive_compression=on target_zero_frac={self.target_zero_frac} "
                        f"delta_scale_range=[{self.delta_scale_min},{self.delta_scale_max}] adapt_rate={self.adapt_rate}"
                    )
                if self.uplink_byte_budget > 0:
                    print(f"  uplink_byte_budget={self.uplink_byte_budget} bytes")
                if self.max_uplink_encode_time_ms > 0:
                    print(f"  max_uplink_encode_time_ms={self.max_uplink_encode_time_ms} ms")



            for i in range(self.num_clients):
                local_model = client_models[i]
                local_model.load_state_dict(global_model.state_dict())

                loader = client_loaders[i]

                # training.train returns a state_dict-like mapping
                local_state = self.training.train(local_model, loader)
                local_state_cpu = {k: v.detach().cpu() for k, v in local_state.items()}
                local_params = _extract_params(local_state_cpu, param_keys)

                if self.update_type == "delta":
                    update_dict = _sub_params(local_params, global_params, param_keys)
                else:
                    # full = full parameters (not buffers) for fair comms
                    update_dict = local_params

                update_dict = _to_canonical_tensor_dict(update_dict)

                # Apply strategies (intended for delta, but safe for full as well)
                update_dict = apply_update_strategy(
                    update_dict,
                    strategy=self.update_strategy,
                    sparse_threshold=self.sparse_threshold,
                    topk_k=self.topk_k,
                    topk_frac=self.topk_frac,
                )

                # If strategy created zeros, it's useful to know
                if self.update_type == "delta" and self.update_strategy != "dense":
                    zf = _zero_frac_exact(update_dict)
                    print(f"  [client {i+1}] strategy_zero_frac={zf:.3f}")

                # -----------------------------
                # Per-client adaptive delta_scale (prevents bleed between clients)
                # -----------------------------
                cand_reject_bytes = 0
                cand_reject_time = 0
                used_constraint_filter = False
                est_bits_selected: Optional[float] = None
                est_bytes_selected: Optional[int] = None
                est_pred_encode_ms_selected: Optional[float] = None

                if self.update_type == "delta" and self.adaptive_compression:
                    mode = str(self.adaptive_scale_mode)

                    # Load and apply client's current scale to compressor
                    s_i = float(self._delta_scale_per_client[i])
                    if hasattr(self.compression, "delta_mode") and getattr(self.compression, "delta_mode", False):
                        if hasattr(self.compression, "delta_scale"):
                            setattr(self.compression, "delta_scale", s_i)

                    if mode in ("none", ""):
                        pass

                    elif mode == "zero_frac":
                        new_scale = _maybe_adapt_delta_scale(
                            self.compression,
                            update_dict,
                            target_zero_frac=self.target_zero_frac,
                            adapt_rate=self.adapt_rate,
                            delta_scale_min=self.delta_scale_min,
                            delta_scale_max=self.delta_scale_max,
                        )
                        if new_scale is not None:
                            s_i = float(new_scale)

                    elif mode in ("zero_frac_drift", "zero_frac_drift_coder"):
                        # 1) controller step
                        new_scale = _maybe_adapt_delta_scale(
                            self.compression,
                            update_dict,
                            target_zero_frac=self.target_zero_frac,
                            adapt_rate=self.adapt_rate,
                            delta_scale_min=self.delta_scale_min,
                            delta_scale_max=self.delta_scale_max,
                        )
                        if new_scale is not None:
                            s_i = float(new_scale)

                        # 2) drift prior blend
                        d = _drift_rms(update_dict)
                        s_drift = float(self.drift_alpha) * float(d)
                        lam = float(self.drift_lambda)
                        s_i = (1.0 - lam) * float(s_i) + lam * float(s_drift)
                        s_i = max(float(self.delta_scale_min), min(float(self.delta_scale_max), float(s_i)))

                        # 3) coder-aware refinement (works for ALL integer coders via estimator dispatch)
                        if mode == "zero_frac_drift_coder":
                            multipliers = _parse_multipliers(self.coder_aware_multipliers)
                            z_limit = float(self.target_zero_frac) + float(self.coder_aware_zero_margin)
                            num_bits = int(self.run_config.get("num_bits", 8))

                            best_s = float(s_i)
                            best_bits = None

                            # For fallback reporting: smallest-bytes (even if it violates budgets)
                            smallest_bits = None
                            smallest_s = float(s_i)

                            for m in multipliers:
                                cand = float(s_i) * float(m)
                                cand = max(float(self.delta_scale_min), min(float(self.delta_scale_max), float(cand)))

                                z_est = _zero_frac_rounding_estimate(update_dict, delta_scale=cand)
                                if z_est > z_limit:
                                    continue

                                bits = _estimate_bits_for_scale(
                                    self.compression,
                                    update_dict,
                                    delta_scale=cand,
                                    num_bits=num_bits,
                                    sample_frac=self.coder_aware_sample_frac,
                                    max_samples=self.coder_aware_max_samples,
                                )
                                if bits is None:
                                    # unsupported coder -> fall back to non-coder-aware
                                    continue

                                bits_f = float(bits)
                                if smallest_bits is None or bits_f < float(smallest_bits):
                                    smallest_bits = bits_f
                                    smallest_s = float(cand)

                                # ---- NEW: constraint filtering ----
                                violates = False
                                if self.uplink_byte_budget > 0:
                                    used_constraint_filter = True
                                    cand_bytes = _ceil_div(bits_f, 8.0)
                                    if cand_bytes > int(self.uplink_byte_budget):
                                        cand_reject_bytes += 1
                                        violates = True

                                if not violates and self.max_uplink_encode_time_ms > 0:
                                    used_constraint_filter = True
                                    pred = self._predict_encode_time_ms(i, bits_f)
                                    if pred is not None and pred > float(self.max_uplink_encode_time_ms):
                                        cand_reject_time += 1
                                        violates = True

                                if violates:
                                    continue

                                if best_bits is None or bits_f < float(best_bits):
                                    best_bits = bits_f
                                    best_s = float(cand)

                            # If all feasible candidates got rejected, fall back to smallest-bits candidate
                            # (run continues; we just log that budgets were not met)
                            if best_bits is None and smallest_bits is not None:
                                best_bits = float(smallest_bits)
                                best_s = float(smallest_s)

                            s_i = float(best_s)
                            if best_bits is not None:
                                est_bits_selected = float(best_bits)
                                est_bytes_selected = _ceil_div(float(best_bits), 8.0)
                                est_pred_encode_ms_selected = (
                                    self._predict_encode_time_ms(i, float(best_bits))
                                    if self.max_uplink_encode_time_ms > 0
                                    else None
                                )

                    # Persist and re-apply
                    self._delta_scale_per_client[i] = float(s_i)
                    if hasattr(self.compression, "delta_mode") and getattr(self.compression, "delta_mode", False):
                        if hasattr(self.compression, "delta_scale"):
                            setattr(self.compression, "delta_scale", float(s_i))

                    z_est_final = _zero_frac_rounding_estimate(update_dict, delta_scale=float(s_i))

                    extra = ""
                    if mode == "zero_frac_drift_coder" and used_constraint_filter:
                        extra = (
                            f" | est_bytes={est_bytes_selected} "
                            f"rej_bytes={cand_reject_bytes} rej_time={cand_reject_time}"
                        )
                    print(f"  [client {i+1}] scale={float(s_i):.6g} z_est={z_est_final:.3f} mode={mode}{extra}")

                # ---- collect the exact tensor dict that will be encoded (right before compression) ----
                if self.delta_collector is not None:
                    num_bits = int(self.run_config.get("num_bits", 8))
                    delta_scale_used = self._current_delta_scale_for_collection()
                    self.delta_collector.maybe_collect(
                        round_idx=r,
                        update_dict=update_dict,
                        delta_scale=delta_scale_used,
                        num_bits=num_bits,
                    )

                t0 = time.perf_counter()
                payload = self.compression.compress(update_dict)


                try:
                    obj = pickle.loads(payload)
                    meta = obj.get("meta", {}) if isinstance(obj, dict) else {}
                except Exception:
                    meta = {}

                cw_n = meta.get("cw_n", None)
                cw_mean_bits = meta.get("cw_mean_bits", None)

                # store per-client cw stats for sweep plotting (uplink side)
                if "uplink_codeword_rows_this_round" not in locals():
                    uplink_codeword_rows_this_round: List[Dict[str, Any]] = []


                row: Dict[str, Any] = {
                    "round": int(r + 1),
                    "client": int(i + 1),
                    "method": str(getattr(self.compression, "name", "")),
                    "coder": str(meta.get("coder", meta.get("coder_name", ""))),
                    "cw_n": int(cw_n),
                    "cw_mean_bits": float(cw_mean_bits),
                    "cw_p25": meta.get("cw_p25", None),
                    "cw_p50": meta.get("cw_p50", None),
                    "cw_p75": meta.get("cw_p75", None),
                    "cw_whisker_low": meta.get("cw_whisker_low", None),
                    "cw_whisker_high": meta.get("cw_whisker_high", None),
                    # Optional tails / sanity (pass-through)
                    "cw_p90": meta.get("cw_p90", None),
                    "cw_p95": meta.get("cw_p95", None),
                    "cw_p99": meta.get("cw_p99", None),
                    "cw_min": meta.get("cw_min", None),
                    "cw_max": meta.get("cw_max", None),
                }

                uplink_codeword_rows_this_round.append(row)

                t1 = time.perf_counter()
                enc_s = t1 - t0
                uplink_encode_s_this_round.append(enc_s)

                uplink_rate = self.calculate_compression_rate(update_dict, payload)
                uplink_rates_this_round.append(uplink_rate)
                uplink_bytes_this_round.append(len(payload))

                uplink_compression_rates.append(uplink_rate)
                client_payloads.append(payload)

                # ---- NEW: update per-client observed encode cost history ----
                actual_bits = float(8 * len(payload))
                actual_enc_ms = float(enc_s * 1000.0)
                self._uplink_last_bits_per_client[i] = actual_bits
                self._uplink_last_encode_ms_per_client[i] = actual_enc_ms

                # ---- NEW: record constraint satisfaction (actual) ----
                budget_ok_bytes = True
                budget_ok_time = True
                if self.uplink_byte_budget > 0:
                    budget_ok_bytes = (len(payload) <= int(self.uplink_byte_budget))
                if self.max_uplink_encode_time_ms > 0:
                    budget_ok_time = (actual_enc_ms <= float(self.max_uplink_encode_time_ms))

                constraints_this_round.append(
                    {
                        "round": int(r + 1),
                        "client": int(i + 1),
                        "uplink_bytes": int(len(payload)),
                        "uplink_encode_time_ms": float(f"{actual_enc_ms:.6f}"),
                        "uplink_byte_budget": int(self.uplink_byte_budget),
                        "max_uplink_encode_time_ms": float(self.max_uplink_encode_time_ms),
                        "uplink_budget_ok_bytes": bool(budget_ok_bytes),
                        "uplink_budget_ok_time": bool(budget_ok_time),
                        # estimator-side info (if available)
                        "est_bits_selected": float(est_bits_selected) if est_bits_selected is not None else None,
                        "est_bytes_selected": int(est_bytes_selected) if est_bytes_selected is not None else None,
                        "est_pred_encode_time_ms_selected": (
                            float(f"{est_pred_encode_ms_selected:.6f}")
                            if est_pred_encode_ms_selected is not None
                            else None
                        ),
                        "cand_reject_bytes": int(cand_reject_bytes),
                        "cand_reject_time": int(cand_reject_time),
                    }
                )

                _print_codeword_debug(self.compression.name, meta)

            decoded_updates: List[Dict[str, torch.Tensor]] = []
            for p in client_payloads:
                t0 = time.perf_counter()
                d = self.compression.decompress(p)
                t1 = time.perf_counter()
                uplink_decode_s_this_round.append(t1 - t0)
                decoded_updates.append(d)
            decoded_updates = [_to_canonical_tensor_dict(d) for d in decoded_updates]

            # ---- NEW: write uplink per-client codeword stats for this round (if any) ----
            if "uplink_codeword_rows_this_round" in locals() and uplink_codeword_rows_this_round:
                cw_path = os.path.join(run_path, f"uplink_codeword_stats_round_{r + 1}.json")
                with open(cw_path, "w", encoding="utf-8") as f:
                    json.dump(uplink_codeword_rows_this_round, f, indent=2)

            # Sanity: params must be float tensors
            if self.update_type == "delta":
                bad = [k for k, v in decoded_updates[0].items() if not torch.is_floating_point(v)]
                if bad:
                    raise ValueError(f"Non-float tensors in PARAM delta update: {bad[:10]} ...")

            avg_update = self.federated_averaging(decoded_updates)

            # Update global params
            if self.update_type == "delta":
                new_global_params = _add_params(global_params, avg_update, param_keys)
            else:
                new_global_params = avg_update

            # Merge back into full state dict (buffers untouched)
            new_global_state = dict(global_state_cpu)
            new_global_state.update(new_global_params)

            global_model.load_state_dict(new_global_state)

            # Downlink: explicit protocol selection (params-only objects)
            if self.downlink_protocol_resolved == "delta":
                downlink_obj = _to_canonical_tensor_dict(avg_update)
            else:
                downlink_obj = _to_canonical_tensor_dict(new_global_params)

            t0 = time.perf_counter()
            down_payload = self.compression.compress(downlink_obj)
            t1 = time.perf_counter()
            downlink_encode_s = t1 - t0

            down_rate = self.calculate_compression_rate(downlink_obj, down_payload)
            downlink_compression_rates.append(down_rate)

            accuracy = self.training.evaluate(global_model, self.test_data)
            accuracy_per_round.append(accuracy)

            uplink_rate_avg = sum(uplink_rates_this_round) / len(uplink_rates_this_round)
            uplink_bytes_avg = sum(uplink_bytes_this_round) / len(uplink_bytes_this_round)
            downlink_bytes = len(down_payload)

            plot_title = (
                f"FL Accuracy | dataset={self.dataset} | method={run_meta['compression_method']} | "
                f"update={self.update_type} | model={run_meta['model']}"
            )

            round_total_s = time.perf_counter() - round_t0
            uplink_encode_s_avg = sum(uplink_encode_s_this_round) / max(1, len(uplink_encode_s_this_round))

            uplink_decode_s_avg = sum(uplink_decode_s_this_round) / max(1, len(uplink_decode_s_this_round))

            result_utils.save_round_result(
                r + 1,
                accuracy,
                accuracy_per_round,
                float(f"{down_rate:.4f}"),
                run_path,
                uplink_compression_rate_avg=float(f"{uplink_rate_avg:.4f}"),
                uplink_bytes_avg=float(f"{uplink_bytes_avg:.2f}"),
                downlink_bytes=downlink_bytes,
                plot_title=plot_title,
                round_total_s=float(f"{round_total_s:.6f}"),
                uplink_encode_s_avg=float(f"{uplink_encode_s_avg:.6f}"),
                uplink_decode_s_avg=float(f"{uplink_decode_s_avg:.6f}"),
                downlink_encode_s=float(f"{downlink_encode_s:.6f}"),
            )

            # ---- NEW: persist constraint satisfaction per round (lightweight JSON) ----
            if self.uplink_byte_budget > 0 or self.max_uplink_encode_time_ms > 0:
                out_path = f"{run_path}/uplink_constraints_round_{r+1}.json"
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(constraints_this_round, f, indent=2)
                # quick summary
                ok_b = [c["uplink_budget_ok_bytes"] for c in constraints_this_round]
                ok_t = [c["uplink_budget_ok_time"] for c in constraints_this_round]
                print(
                    f"[constraints] round {r+1}: "
                    f"bytes_ok={sum(bool(x) for x in ok_b)}/{len(ok_b)} "
                    f"time_ok={sum(bool(x) for x in ok_t)}/{len(ok_t)}"
                )

            print(f"Accuracy after round {r + 1}: {accuracy:.2f}%")
            print(f"Uplink compression avg (round): {uplink_rate_avg:.2f}% | avg bytes: {uplink_bytes_avg:.1f}")
            print(f"Downlink compression (round): {down_rate:.2f}% | bytes: {downlink_bytes}")

        # ---- dump collected artifacts into the run folder ----
        if self.delta_collector is not None:
            meta = {
                "dataset": self.dataset,
                "update_type": self.update_type,
                "compression_method": getattr(self.compression, "name", self.compression.__class__.__name__),
                "num_bits": int(self.run_config.get("num_bits", 8)),
                "delta_scale_used_last": float(self._current_delta_scale_for_collection()),
                "delta_scale": float(self._current_delta_scale_for_collection()),
                "num_rounds": int(self.num_rounds),
                "num_clients": int(self.num_clients),
            }
            out_dir = self.delta_collector.dump_to_run_dir(run_path=run_path, meta=meta)
            print(f"[delta collector] wrote samples to: {out_dir}")

        return accuracy_per_round, uplink_compression_rates, downlink_compression_rates

