from __future__ import annotations

import heapq
import json
import math
import os
import pickle
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

import result_utils
from delta_collect_utils import DeltaCollectConfig, DeltaCollector
from fl_compression.coders.varint import varint_codeword_bits
from fl_compression.mappings import zigzag_encode
from fl_compression.tensor_codec import pack_state_dict, should_skip_key
from flops_utils import calculate_client_flops, get_model_flops_with_fallback
from models.registry import (
    create_model,
    default_model_for_dataset,
    validate_model_for_dataset,
)


def _format_value(key: str, value: float) -> str:
    """Format a metric value appropriately based on its magnitude and name."""
    if value is None:
        return "N/A"
    if key in ("accuracy", "acc"):
        return f"{value:.2f}%"
    if 0.0 < value < 1.0 and key not in ("loss", "loss_fn"):
        return f"{value:.4f}"
    if value >= 100:
        return f"{value:.1f}"
    if value >= 10:
        return f"{value:.2f}"
    if value >= 1:
        return f"{value:.3f}"
    return f"{value:.4f}"


def format_metrics(metrics: dict) -> List[str]:
    """Format metrics dictionary into aligned string lines."""
    if not metrics:
        return ["  (no metrics)"]

    lines = []
    max_key_len = max(len(str(k)) for k in metrics.keys()) if metrics else 0

    for key, value in sorted(metrics.items()):
        if value is None:
            continue
        if isinstance(value, dict):
            continue
        try:
            formatted = _format_value(key, float(value))
        except (TypeError, ValueError):
            continue
        key_str = str(key).ljust(max_key_len)
        lines.append(f"  {key_str} = {formatted}")

    return lines


def _print_codeword_debug(method_name: str, meta: dict):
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

    if "k_current" in meta:
        extra.append(f"k={meta['k_current']}")
    elif "k" in meta:
        extra.append(f"k={meta['k']}")

    if "k_next" in meta:
        extra.append(f"k_next={meta['k_next']}")

    if "varint_payload_bits_current" in meta:
        extra.append(f"p={meta['varint_payload_bits_current']}")
    elif "varint_payload_bits" in meta:
        extra.append(f"p={meta['varint_payload_bits']}")

    if "varint_payload_bits_next" in meta:
        extra.append(f"p_next={meta['varint_payload_bits_next']}")

    extra_s = (" " + " ".join(extra)) if extra else ""

    print(
        f"  [{method_name}]"
        f"{extra_s} "
        f"mean={_fmt(mean)} "
        f"med={_fmt(med)} "
        f"max={_fmt(mx, is_int=True)}"
        + (f" n={int(n)}" if n is not None else "")
    )


def _resolve_model_id(dataset: str, run_config: Dict[str, Any]) -> str:
    model_id = str(run_config.get("model") or "").strip()
    if not model_id:
        model_id = default_model_for_dataset(dataset)

    validate_model_for_dataset(model_id, dataset)
    return model_id


def _param_keys(model: torch.nn.Module) -> List[str]:
    return [name for name, _ in model.named_parameters()]


def _to_canonical_tensor_dict(d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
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


def _apply_sparse_threshold(update: Dict[str, torch.Tensor], tau: float) -> Dict[str, torch.Tensor]:
    if tau <= 0:
        return update
    out: Dict[str, torch.Tensor] = {}
    for k, t in update.items():
        mask = t.abs() >= tau
        out[k] = torch.where(mask, t, torch.zeros_like(t))
    return out


def _apply_topk(update: Dict[str, torch.Tensor], k: int = 0, frac: float = 0.0) -> Dict[str, torch.Tensor]:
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


def _zero_frac_exact(update: Dict[str, torch.Tensor]) -> float:
    tot = 0
    z = 0
    for _, t in update.items():
        tot += int(t.numel())
        z += int((t == 0).sum().item())
    return float(z) / float(max(1, tot))


def _zero_frac_rounding_estimate(update: Dict[str, torch.Tensor], delta_scale: float) -> float:
    half = 0.5 * float(delta_scale)
    tot = 0
    z = 0
    for _, t in update.items():
        a = t.abs()
        tot += int(a.numel())
        z += int((a < half).sum().item())
    return float(z) / float(max(1, tot))


def _drift_rms(update: Dict[str, torch.Tensor]) -> float:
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
    if not hasattr(compression_obj, "delta_mode") or not getattr(compression_obj, "delta_mode", False):
        return None
    if not hasattr(compression_obj, "delta_scale"):
        return None

    scale = float(getattr(compression_obj, "delta_scale"))
    if scale <= 0:
        scale = 1e-6

    zero_frac = _zero_frac_rounding_estimate(update_dict, delta_scale=scale)
    err = float(target_zero_frac) - float(zero_frac)

    factor = math.exp(err)
    proposal = scale * factor

    new_scale = (1.0 - float(adapt_rate)) * scale + float(adapt_rate) * proposal
    new_scale = max(float(delta_scale_min), min(float(delta_scale_max), float(new_scale)))

    setattr(compression_obj, "delta_scale", float(new_scale))
    return float(new_scale)


def _quantized_values_u_from_update(
    update_dict: Dict[str, torch.Tensor],
    *,
    delta_scale: float,
    num_bits: int,
    sample_frac: float = 1.0,
    max_samples: int = 250_000,
) -> List[int]:
    num_bits = int(max(2, num_bits))
    delta_scale = float(delta_scale if delta_scale > 0 else 1e-6)

    max_q = (1 << (num_bits - 1)) - 1
    min_q = -max_q

    values_u: List[int] = []
    take_every = 1
    if sample_frac < 1.0:
        sample_frac = max(1e-6, float(sample_frac))
        take_every = int(max(1, round(1.0 / sample_frac)))

    count = 0
    for _, t in update_dict.items():
        q = torch.round(t.detach().cpu().float() / delta_scale).to(torch.int64)
        q = torch.clamp(q, min=min_q, max=max_q).view(-1)

        if take_every > 1:
            q = q[::take_every]

        for v in q.tolist():
            values_u.append(int(zigzag_encode(int(v), width_bits=num_bits)))
            count += 1
            if count >= max_samples:
                return values_u

    return values_u


def _quantized_values_u_for_compression(
    compression_obj: Any,
    update_dict: Dict[str, torch.Tensor],
    *,
    max_samples: int = 10**9,
) -> List[int]:
    """Return the exact unsigned integers that ``compression_obj`` will encode.

    This deliberately delegates quantization to the codec's shared
    ``_tensor_to_ints_and_scale`` implementation.  In particular, full updates
    use per-tensor symmetric quantization while delta updates use the configured
    fixed scale.  Adaptive parameter selection must see this same stream.
    """
    quantize = getattr(compression_obj, "_tensor_to_ints_and_scale", None)
    spec = getattr(compression_obj, "spec", None)
    if not callable(quantize) or spec is None:
        raise TypeError("Adaptive integer codec does not expose its quantization pipeline")

    width_bits = int(spec.num_bits)
    values_u: List[int] = []
    for key, tensor in pack_state_dict(update_dict).items():
        if should_skip_key(key):
            continue
        ints, _ = quantize(tensor)
        remaining = max_samples - len(values_u)
        if remaining <= 0:
            break
        values_u.extend(
            zigzag_encode(int(value), width_bits=width_bits)
            for value in ints[:remaining]
        )
    return values_u


def _select_adaptive_integer_parameter(
    compression_obj: Any,
    update_dict: Dict[str, torch.Tensor],
) -> Optional[int]:
    """Select and install the parameter for the exact payload being encoded."""
    method_name = str(getattr(compression_obj, "name", ""))
    if method_name not in {
        "adaptive_leb2k", "adaptive_golomb_rice", "adaptive_exp_golomb"
    }:
        return None

    values_u = _quantized_values_u_for_compression(compression_obj, update_dict)
    if method_name == "adaptive_leb2k":
        selected = int(compression_obj.choose_next_payload_bits(values_u))
        compression_obj.payload_bits_current = selected
        compression_obj.payload_bits_next = selected
    else:
        selected = int(compression_obj.choose_next_k(values_u))
        compression_obj.k_current = selected
        compression_obj.k_next = selected
    return selected


def _bits_elias_gamma_u(u: int) -> int:
    x = int(u) + 1
    b = x.bit_length()
    return 2 * b - 1


def _bits_elias_delta_u(u: int) -> int:
    x = int(u) + 1
    b = x.bit_length()
    return _bits_elias_gamma_u(b - 1) + (b - 1)


def _bits_rice_u(u: int, k: int) -> int:
    k = int(max(0, k))
    return (int(u) >> k) + 1 + k


def _bits_exp_golomb_u(u: int, k: int) -> int:
    k = int(max(0, k))
    q = int(u) >> k
    m = (q + 1).bit_length() - 1
    return 2 * m + 1 + k


def _estimate_bits_huffman(values_u: List[int]) -> float:
    if not values_u:
        return 0.0

    freq: Dict[int, int] = {}
    for u in values_u:
        freq[u] = freq.get(u, 0) + 1

    if len(freq) == 1:
        n = next(iter(freq.values()))
        return float(n)

    heap: List[Tuple[int, int, Any]] = []
    for sym, w in freq.items():
        heap.append((w, sym, sym))  # (weight, tie breaker, node)
    heapq.heapify(heap)

    tie_breaker = max(freq.values()) + 1 if freq else 0

    while len(heap) > 1:
        w1, _, n1 = heapq.heappop(heap)
        w2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, tie_breaker, (n1, n2)))
        tie_breaker += 1

    _, _, root = heap[0]
    total_bits = 0

    def walk(node: Any, depth: int) -> None:
        nonlocal total_bits
        if isinstance(node, tuple):
            walk(node[0], depth + 1)
            walk(node[1], depth + 1)
        else:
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
    name = str(getattr(compression_obj, "name", "")).strip()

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

    if name == "leb2k":
        p = int(getattr(compression_obj, "k", 7))
        byte_aligned = (p == 7)
        return float(sum(varint_codeword_bits(u, p, byte_aligned) for u in values_u))

    if name == "adaptive_leb2k":
        candidates = getattr(compression_obj, "payload_bits_candidates", [1, 2, 3, 4, 5, 6, 7])
        if isinstance(candidates, str):
            candidates = [int(x) for x in candidates.split(",")]
        best = None
        for p in candidates:
            byte_aligned = (p == 7)
            bits = float(sum(varint_codeword_bits(u, p, byte_aligned) for u in values_u))
            if best is None or bits < best:
                best = bits
        return float(best if best is not None else 0.0)

    if name == "exp_golomb":
        k = int(getattr(compression_obj, "k", getattr(compression_obj, "exp_golomb_k", 0)))
        return float(sum(_bits_exp_golomb_u(u, k) for u in values_u))

    if name == "adaptive_exp_golomb":
        k_max = int(getattr(compression_obj, "k_max", getattr(compression_obj, "exp_golomb_k_max", 6)))
        best_bits = None
        best_k = 0
        for k in range(k_max + 1):
            bits = float(sum(_bits_exp_golomb_u(u, k) for u in values_u))
            if best_bits is None or bits < best_bits:
                best_bits = bits
                best_k = k
        return float(best_bits if best_bits is not None else 0.0)

    if name == "golomb_rice":
        k = int(getattr(compression_obj, "k", getattr(compression_obj, "rice_k", 2)))
        return float(sum(_bits_rice_u(u, k) for u in values_u))

    if name == "adaptive_golomb_rice":
        k_max = int(getattr(compression_obj, "k_max", getattr(compression_obj, "rice_k_max", 6)))
        best_bits = None
        best_k = 2
        for k in range(k_max + 1):
            bits = float(sum(_bits_rice_u(u, k) for u in values_u))
            if best_bits is None or bits < best_bits:
                best_bits = bits
                best_k = k
        return float(best_bits if best_bits is not None else 0.0)

    if name == "elias_gamma":
        return float(sum(_bits_elias_gamma_u(u) for u in values_u))

    if name == "elias_delta":
        return float(sum(_bits_elias_delta_u(u) for u in values_u))

    if name == "huffman":
        return float(_estimate_bits_huffman(values_u))

    return None


def _ceil_div(a: float, b: float) -> int:
    return int(math.ceil(float(a) / float(b))) if b != 0 else 0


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
        downlink_protocol: str = "auto",
        resume_from: Optional[str] = None,
        client_ids: Optional[List[str]] = None,
        test_client_datasets: Optional[List] = None,
        client_hierarchies: Optional[Dict[str, str]] = None,
        client_pool_size: Optional[int] = None,
        debug_eval: bool = False,
        debug_adaptive: bool = False,
    ):
        self.num_rounds = num_rounds
        self.num_clients = num_clients
        self.client_data = client_data
        self.test_data = test_data
        self.compression = compression
        self.training = training
        self.dataset = dataset
        self.debug_eval = debug_eval
        self.debug_adaptive = debug_adaptive

        if self.dataset == "leaf:sent140":
            test_size = len(self.test_data) if self.test_data else 0
            if test_size < 100:
                raise ValueError(
                    f"Sent140 evaluation set is too small ({test_size} samples). "
                    f"Increase client pool size (--pool_size_frac or --client_pool_size) "
                    f"and/or use lower minimum sample thresholds (--min_train_samples_per_user, --min_test_samples_per_user)."
                )
        self.resume_from = resume_from
        self.test_client_datasets = test_client_datasets
        self.client_hierarchies = client_hierarchies or {}

        available_clients = len(client_data) if client_data else 0
        if client_pool_size is not None and client_pool_size > 0:
            self.client_pool_size = client_pool_size
        else:
            self.client_pool_size = available_clients

        self._enable_per_round_sampling = (self.client_pool_size > self.num_clients)

        if update_type not in ("full", "delta"):
            raise ValueError("update_type must be 'full' or 'delta'")
        self.update_type = update_type

        if downlink_protocol not in ("auto", "full", "delta"):
            raise ValueError("downlink_protocol must be one of: auto, full, delta")
        self.downlink_protocol = downlink_protocol

        if downlink_protocol == "auto":
            self.downlink_protocol_resolved = "delta" if update_type == "delta" else "full"
        else:
            self.downlink_protocol_resolved = downlink_protocol

        self.run_config = run_config or {}

        if client_ids is None:
            self.client_ids = [str(i) for i in range(self.client_pool_size)]
        else:
            if len(client_ids) != self.client_pool_size:
                raise ValueError(
                    f"len(client_ids) ({len(client_ids)}) must match "
                    f"client_pool_size ({self.client_pool_size})"
                )
            self.client_ids = [str(x) for x in client_ids]

        self.update_strategy = str(self.run_config.get("update_strategy", "dense"))
        self.sparse_threshold = float(self.run_config.get("sparse_threshold", 0.0))
        self.topk_k = int(self.run_config.get("topk_k", 0))
        self.topk_frac = float(self.run_config.get("topk_frac", 0.0))

        self.adaptive_compression = bool(self.run_config.get("adaptive_compression", False))
        self.adaptive_scale_mode = str(self.run_config.get("adaptive_scale_mode", "none"))

        self.target_zero_frac = float(self.run_config.get("target_zero_frac", 0.90))
        self.delta_scale_min = float(self.run_config.get("delta_scale_min", 1e-5))
        self.delta_scale_max = float(self.run_config.get("delta_scale_max", 1.0))
        self.adapt_rate = float(self.run_config.get("adapt_rate", 0.2))

        self.drift_alpha = float(self.run_config.get("drift_alpha", 1.0))
        self.drift_lambda = float(self.run_config.get("drift_lambda", 0.25))

        self.coder_aware_multipliers = str(self.run_config.get("coder_aware_multipliers", "0.7,0.85,1.0,1.15,1.3"))
        self.coder_aware_zero_margin = float(self.run_config.get("coder_aware_zero_margin", 0.05))
        self.coder_aware_sample_frac = float(self.run_config.get("coder_aware_sample_frac", 0.05))
        self.coder_aware_max_samples = int(self.run_config.get("coder_aware_max_samples", 250_000))

        self.uplink_byte_budget = int(self.run_config.get("uplink_byte_budget", 0) or 0)
        self.max_uplink_encode_time_ms = float(self.run_config.get("max_uplink_encode_time_ms", 0) or 0.0)

        init_scale = float(self.run_config.get("delta_scale", 0.01))
        self._delta_scale_per_client: List[float] = [init_scale for _ in range(self.client_pool_size)]

        self._uplink_last_bits_per_client: List[float] = [0.0 for _ in range(self.client_pool_size)]
        self._uplink_last_encode_ms_per_client: List[float] = [0.0 for _ in range(self.client_pool_size)]

        method_name = str(getattr(self.compression, "name", ""))
        if method_name == "adaptive_leb2k":
            init_p = int(getattr(self.compression, "payload_bits_current", 7))
            self._adaptive_varint_payload_bits_per_client: List[int] = [init_p for _ in range(self.client_pool_size)]
        else:
            self._adaptive_varint_payload_bits_per_client: List[int] = [7 for _ in range(self.client_pool_size)]

        if method_name == "adaptive_golomb_rice":
            init_k = int(getattr(self.compression, "k_current", getattr(self.compression, "k", 0)))
            self._adaptive_golomb_rice_k_per_client: List[int] = [init_k for _ in range(self.client_pool_size)]
        else:
            self._adaptive_golomb_rice_k_per_client: List[int] = [0 for _ in range(self.client_pool_size)]

        if method_name == "adaptive_exp_golomb":
            init_k = int(getattr(self.compression, "k_current", getattr(self.compression, "k", 0)))
            self._adaptive_exp_golomb_k_per_client: List[int] = [init_k for _ in range(self.client_pool_size)]
        else:
            self._adaptive_exp_golomb_k_per_client: List[int] = [0 for _ in range(self.client_pool_size)]

        self.checkpoint_every = int(self.run_config.get("checkpoint_every", 1))
        self.run_name = self.run_config.get("run_name")

        collect_enabled = bool(self.run_config.get("collect_deltas", False)) and (self.update_type == "delta")
        self.delta_collector: Optional[DeltaCollector] = None
        if collect_enabled:
            self.delta_collector = DeltaCollector(DeltaCollectConfig(enabled=True))

        self.run_dir: Optional[str] = None
        self._model_flops: Optional[float] = None

        self.leaf_root = self.run_config.get("leaf_root")
        self.leaf_num_users = self.run_config.get("leaf_num_users")
        self.leaf_client_frac = self.run_config.get("client_frac", 1.0)
        self.leaf_max_clients = self.run_config.get("max_clients")

        self.debug_eval = debug_eval
        self.debug_adaptive = debug_adaptive

    def federated_averaging(self, decoded_updates: List[Dict[str, torch.Tensor]], client_sample_counts: Optional[List[int]] = None) -> Dict[str, torch.Tensor]:
        avg: Dict[str, torch.Tensor] = {}
        keys = decoded_updates[0].keys()
        
        if client_sample_counts is not None and sum(client_sample_counts) > 0:
            total_samples = sum(client_sample_counts)
            for k in keys:
                weighted_sum = sum(d[k] * count for d, count in zip(decoded_updates, client_sample_counts))
                avg[k] = weighted_sum / total_samples
        else:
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
        if hasattr(self.compression, "delta_mode") and getattr(self.compression, "delta_mode", False):
            if hasattr(self.compression, "delta_scale"):
                try:
                    return float(getattr(self.compression, "delta_scale"))
                except Exception:
                    pass
        return float(self.run_config.get("delta_scale", 0.01))

    def _predict_encode_time_ms(self, client_idx: int, cand_bits: float) -> Optional[float]:
        last_bits = float(self._uplink_last_bits_per_client[client_idx])
        last_ms = float(self._uplink_last_encode_ms_per_client[client_idx])
        if last_bits <= 0.0 or last_ms <= 0.0:
            return None
        return float(last_ms) * (float(cand_bits) / float(last_bits))

    def _get_model_flops(self, model: torch.nn.Module) -> float:
        if self._model_flops is not None:
            return self._model_flops
        self._model_flops = get_model_flops_with_fallback(model, device="cpu")
        print(f"[flops] estimated model FLOPs: {self._model_flops:,.0f}")
        return self._model_flops

    def _calculate_round_flops(
        self,
        model_flops: float,
        num_samples_list: List[int],
        batch_size: int,
        epochs: int,
    ) -> float:
        total_flops = 0.0
        for num_samples in num_samples_list:
            total_flops += calculate_client_flops(model_flops, num_samples, batch_size, epochs)
        return total_flops

    def _build_checkpoint(
        self,
        *,
        completed_round: int,
        global_model: torch.nn.Module,
        accuracy_per_round: List[float],
        uplink_compression_rates: List[float],
        downlink_compression_rates: List[float],
        resolved_model_id: str,
    ) -> Dict[str, Any]:
        return {
            "completed_round": int(completed_round),
            "global_model_state": {k: v.detach().cpu() for k, v in global_model.state_dict().items()},
            "accuracy_per_round": list(accuracy_per_round),
            "uplink_compression_rates": list(uplink_compression_rates),
            "downlink_compression_rates": list(downlink_compression_rates),
            "delta_scale_per_client": list(self._delta_scale_per_client),
            "uplink_last_bits_per_client": list(self._uplink_last_bits_per_client),
            "uplink_last_encode_ms_per_client": list(self._uplink_last_encode_ms_per_client),
            "adaptive_varint_payload_bits_per_client": list(self._adaptive_varint_payload_bits_per_client),
            "adaptive_golomb_rice_k_per_client": list(self._adaptive_golomb_rice_k_per_client),
            "adaptive_exp_golomb_k_per_client": list(self._adaptive_exp_golomb_k_per_client),
            "client_ids": list(self.client_ids),
            "client_pool_size": int(self.client_pool_size),
            "clients_per_round": int(self.num_clients),
            "dataset": self.dataset,
            "update_type": self.update_type,
            "downlink_protocol": self.downlink_protocol,
            "downlink_protocol_resolved": self.downlink_protocol_resolved,
            "model": resolved_model_id,
            "run_config": dict(self.run_config),
        }

    def _restore_from_checkpoint(
        self,
        checkpoint: Dict[str, Any],
        global_model: torch.nn.Module,
    ) -> Tuple[int, List[float], List[float], List[float]]:
        global_model.load_state_dict(checkpoint["global_model_state"])

        self._delta_scale_per_client = list(
            checkpoint.get("delta_scale_per_client", self._delta_scale_per_client)
        )
        self._uplink_last_bits_per_client = list(
            checkpoint.get("uplink_last_bits_per_client", self._uplink_last_bits_per_client)
        )
        self._uplink_last_encode_ms_per_client = list(
            checkpoint.get("uplink_last_encode_ms_per_client", self._uplink_last_encode_ms_per_client)
        )
        self._adaptive_varint_payload_bits_per_client = list(
            checkpoint.get("adaptive_varint_payload_bits_per_client", self._adaptive_varint_payload_bits_per_client)
        )
        self._adaptive_golomb_rice_k_per_client = list(
            checkpoint.get("adaptive_golomb_rice_k_per_client", self._adaptive_golomb_rice_k_per_client)
        )
        self._adaptive_exp_golomb_k_per_client = list(
            checkpoint.get("adaptive_exp_golomb_k_per_client", self._adaptive_exp_golomb_k_per_client)
        )
        self.client_ids = list(checkpoint.get("client_ids", self.client_ids))

        start_round = int(checkpoint["completed_round"])
        accuracy_per_round = list(checkpoint.get("accuracy_per_round", []))
        uplink_compression_rates = list(checkpoint.get("uplink_compression_rates", []))
        downlink_compression_rates = list(checkpoint.get("downlink_compression_rates", []))

        return start_round, accuracy_per_round, uplink_compression_rates, downlink_compression_rates

    def run(self) -> Tuple[List[float], List[float], List[float]]:
        resolved_model_id = _resolve_model_id(self.dataset, self.run_config)

        global_model = create_model(resolved_model_id)
        param_keys = _param_keys(global_model)

        accuracy_per_round: List[float] = []
        uplink_compression_rates: List[float] = []
        downlink_compression_rates: List[float] = []
        start_round = 0

        run_path = result_utils.ensure_run_directory(
            run_name=self.run_name,
            resume_from=self.resume_from,
        )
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
                "client_ids": list(self.client_ids),
                "model": resolved_model_id,
            }
        )

        if self.leaf_root:
            run_meta["leaf_root"] = self.leaf_root
            if self.leaf_num_users:
                run_meta["leaf_num_users"] = self.leaf_num_users
            run_meta["leaf_client_frac"] = self.leaf_client_frac
            if self.leaf_max_clients:
                run_meta["leaf_max_clients"] = self.leaf_max_clients

        if self.resume_from:
            checkpoint = result_utils.load_latest_simulation_checkpoint(run_path)
            start_round, accuracy_per_round, uplink_compression_rates, downlink_compression_rates = (
                self._restore_from_checkpoint(checkpoint, global_model)
            )
            result_utils.append_resume_metadata(run_path, resumed_from_round=start_round, run_config=run_meta)
            result_utils.save_run_config(run_path, run_meta, filename="resume_run_config.json")
        else:
            result_utils.save_run_config(run_path, run_meta)

        leaf_stat_csv_path = None
        if self.test_client_datasets is not None:
            leaf_stat_csv_path = result_utils.init_leaf_stat_metrics(run_path)

        leaf_sys_csv_path = result_utils.init_leaf_sys_metrics(run_path)

        batch_size = int(self.run_config.get("batch_size", 32))
        pin_memory = str(self.run_config.get("device", "")).startswith("cuda")

        seed = int(self.run_config.get("seed", 0))

        client_models = [create_model(resolved_model_id) for _ in range(self.client_pool_size)]

        for r in range(start_round, self.num_rounds):
            print(f"Round {r + 1}/{self.num_rounds}")
            round_t0 = time.perf_counter()

            if self._enable_per_round_sampling:
                random.seed(seed + r)
                rng = random.Random(seed + r)
                sampled_indices = sorted(rng.sample(range(self.client_pool_size), self.num_clients))
                sampled_client_ids = [self.client_ids[i] for i in sampled_indices]
                print(f"  Sampled clients this round: {sampled_client_ids}")
            else:
                sampled_indices = list(range(min(self.num_clients, self.client_pool_size)))
                sampled_client_ids = self.client_ids[:len(sampled_indices)]

            client_sample_counts: List[int] = []
            uplink_codeword_rows_this_round: List[Dict[str, Any]] = []

            global_state_cpu = {k: v.detach().cpu() for k, v in global_model.state_dict().items()}
            global_params = _extract_params(global_state_cpu, param_keys)

            client_payloads: List[bytes] = []
            uplink_rates_this_round: List[float] = []
            uplink_bytes_this_round: List[int] = []

            uplink_encode_s_this_round: List[float] = []
            uplink_decode_s_this_round: List[float] = []

            constraints_this_round: List[Dict[str, Any]] = []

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

            for idx, i in enumerate(sampled_indices):
                client_id = self.client_ids[i]
                local_model = client_models[i]
                local_model.load_state_dict(global_model.state_dict())

                g = torch.Generator()
                g.manual_seed(seed + 100000 * r + i)
                loader = DataLoader(
                    self.client_data[i],
                    batch_size=batch_size,
                    shuffle=True,
                    pin_memory=pin_memory,
                    generator=g,
                )

                local_state = self.training.train(local_model, loader)
                client_sample_counts.append(len(self.client_data[i]))
                local_state_cpu = {k: v.detach().cpu() for k, v in local_state.items()}
                local_params = _extract_params(local_state_cpu, param_keys)

                if self.update_type == "delta":
                    update_dict = _sub_params(local_params, global_params, param_keys)
                else:
                    update_dict = local_params

                update_dict = _to_canonical_tensor_dict(update_dict)

                update_dict = apply_update_strategy(
                    update_dict,
                    strategy=self.update_strategy,
                    sparse_threshold=self.sparse_threshold,
                    topk_k=self.topk_k,
                    topk_frac=self.topk_frac,
                )

                if self.update_type == "delta" and self.update_strategy != "dense":
                    zf = _zero_frac_exact(update_dict)
                    print(f"  [client {client_id}] strategy_zero_frac={zf:.3f}")

                cand_reject_bytes = 0
                cand_reject_time = 0
                used_constraint_filter = False
                est_bits_selected: Optional[float] = None
                est_bytes_selected: Optional[int] = None
                est_pred_encode_ms_selected: Optional[float] = None

                if self.update_type == "delta" and self.adaptive_compression:
                    mode = str(self.adaptive_scale_mode)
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

                        d = _drift_rms(update_dict)
                        s_drift = float(self.drift_alpha) * float(d)
                        lam = float(self.drift_lambda)
                        s_i = (1.0 - lam) * float(s_i) + lam * float(s_drift)
                        s_i = max(float(self.delta_scale_min), min(float(self.delta_scale_max), float(s_i)))

                        if mode == "zero_frac_drift_coder":
                            multipliers = _parse_multipliers(self.coder_aware_multipliers)
                            z_limit = float(self.target_zero_frac) + float(self.coder_aware_zero_margin)
                            num_bits = int(self.run_config.get("num_bits", 8))

                            best_s = float(s_i)
                            best_bits = None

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
                                    continue

                                bits_f = float(bits)
                                if smallest_bits is None or bits_f < float(smallest_bits):
                                    smallest_bits = bits_f
                                    smallest_s = float(cand)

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
                    print(f"  [client {client_id}] scale={float(s_i):.6g} z_est={z_est_final:.3f} mode={mode}{extra}")

                if self.delta_collector is not None:
                    num_bits = int(self.run_config.get("num_bits", 8))
                    delta_scale_used = self._current_delta_scale_for_collection()
                    self.delta_collector.maybe_collect(
                        round_idx=r,
                        update_dict=update_dict,
                        delta_scale=delta_scale_used,
                        num_bits=num_bits,
                    )

                method_name = str(getattr(self.compression, "name", ""))

                delta_scale_for_values = self._current_delta_scale_for_collection()
                selected_parameter = _select_adaptive_integer_parameter(
                    self.compression, update_dict
                )
                if method_name == "adaptive_leb2k" and selected_parameter is not None:
                    self._adaptive_varint_payload_bits_per_client[i] = selected_parameter
                elif method_name == "adaptive_golomb_rice" and selected_parameter is not None:
                    self._adaptive_golomb_rice_k_per_client[i] = selected_parameter
                elif method_name == "adaptive_exp_golomb" and selected_parameter is not None:
                    self._adaptive_exp_golomb_k_per_client[i] = selected_parameter

                t0 = time.perf_counter()
                payload = self.compression.compress(update_dict)

                try:
                    obj = pickle.loads(payload)
                    meta = obj.get("meta", {}) if isinstance(obj, dict) else {}
                except Exception:
                    meta = {}

                cw_n = meta.get("cw_n", None)
                cw_mean_bits = meta.get("cw_mean_bits", None)

                row: Dict[str, Any] = {
                    "round": int(r + 1),
                    "client": int(idx + 1),
                    "client_id": client_id,
                    "method": str(getattr(self.compression, "name", "")),
                    "coder": str(meta.get("coder", meta.get("coder_name", ""))),
                    "delta_scale": float(delta_scale_for_values),
                    "cw_n": int(cw_n) if cw_n is not None else None,
                    "cw_mean_bits": float(cw_mean_bits) if cw_mean_bits is not None else None,
                    "cw_p25": meta.get("cw_p25", None),
                    "cw_p50": meta.get("cw_p50", None),
                    "cw_p75": meta.get("cw_p75", None),
                    "cw_whisker_low": meta.get("cw_whisker_low", None),
                    "cw_whisker_high": meta.get("cw_whisker_high", None),
                    "cw_p90": meta.get("cw_p90", None),
                    "cw_p95": meta.get("cw_p95", None),
                    "cw_p99": meta.get("cw_p99", None),
                    "cw_min": meta.get("cw_min", None),
                    "cw_max": meta.get("cw_max", None),
                }

                if method_name == "adaptive_leb2k":
                    row["varint_payload_bits"] = meta.get("varint_payload_bits_current")
                elif method_name == "adaptive_golomb_rice":
                    row["k"] = meta.get("k_current")
                elif method_name == "adaptive_exp_golomb":
                    row["k"] = meta.get("k_current")
                uplink_codeword_rows_this_round.append(row)

                t1 = time.perf_counter()
                enc_s = t1 - t0
                uplink_encode_s_this_round.append(enc_s)

                uplink_rate = self.calculate_compression_rate(update_dict, payload)
                uplink_rates_this_round.append(uplink_rate)
                uplink_bytes_this_round.append(len(payload))

                uplink_compression_rates.append(uplink_rate)
                client_payloads.append(payload)

                actual_bits = float(8 * len(payload))
                actual_enc_ms = float(enc_s * 1000.0)
                self._uplink_last_bits_per_client[i] = actual_bits
                self._uplink_last_encode_ms_per_client[i] = actual_enc_ms

                if self.debug_adaptive:
                    zf = _zero_frac_rounding_estimate(update_dict, delta_scale=delta_scale_for_values)
                    print(
                        f"[DEBUG] round={r + 1} client={idx + 1} "
                        f"scale={delta_scale_for_values:.6f} "
                        f"zero_frac={zf:.4f} "
                        f"k={getattr(self.compression, 'k_current', 'N/A')} "
                        f"p={getattr(self.compression, 'payload_bits_current', 'N/A')} "
                        f"est_bits={float(est_bits_selected) if est_bits_selected is not None else 'N/A'} "
                        f"actual_bits={actual_bits:.1f}"
                    )

                budget_ok_bytes = True
                budget_ok_time = True
                if self.uplink_byte_budget > 0:
                    budget_ok_bytes = (len(payload) <= int(self.uplink_byte_budget))
                if self.max_uplink_encode_time_ms > 0:
                    budget_ok_time = (actual_enc_ms <= float(self.max_uplink_encode_time_ms))

                constraints_this_round.append(
                    {
                        "round": int(r + 1),
                        "client": int(idx + 1),
                        "client_id": client_id,
                        "uplink_bytes": int(len(payload)),
                        "uplink_encode_time_ms": float(f"{actual_enc_ms:.6f}"),
                        "uplink_byte_budget": int(self.uplink_byte_budget),
                        "max_uplink_encode_time_ms": float(self.max_uplink_encode_time_ms),
                        "uplink_budget_ok_bytes": bool(budget_ok_bytes),
                        "uplink_budget_ok_time": bool(budget_ok_time),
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

            if uplink_codeword_rows_this_round:
                cw_path = os.path.join(run_path, f"uplink_codeword_stats_round_{r + 1}.json")
                with open(cw_path, "w", encoding="utf-8") as f:
                    json.dump(uplink_codeword_rows_this_round, f, indent=2)

            if self.update_type == "delta":
                bad = [k for k, v in decoded_updates[0].items() if not torch.is_floating_point(v)]
                if bad:
                    raise ValueError(f"Non-float tensors in PARAM delta update: {bad[:10]} ...")

            avg_update = self.federated_averaging(decoded_updates, client_sample_counts)

            if self.update_type == "delta":
                new_global_params = _add_params(global_params, avg_update, param_keys)
            else:
                new_global_params = avg_update

            new_global_state = dict(global_state_cpu)
            new_global_state.update(new_global_params)
            global_model.load_state_dict(new_global_state)

            if self.downlink_protocol_resolved == "delta":
                downlink_obj = _to_canonical_tensor_dict(avg_update)
            else:
                downlink_obj = _to_canonical_tensor_dict(new_global_params)

            _select_adaptive_integer_parameter(self.compression, downlink_obj)
            t0 = time.perf_counter()
            down_payload = self.compression.compress(downlink_obj)
            t1 = time.perf_counter()
            downlink_encode_s = t1 - t0

            down_rate = self.calculate_compression_rate(downlink_obj, down_payload)
            downlink_compression_rates.append(down_rate)

            metrics = self.training.evaluate_detailed(global_model, self.test_data, return_diagnostics=self.debug_eval)
            accuracy = metrics.get("accuracy", 0.0)
            accuracy_per_round.append(accuracy)

            if self.debug_eval:
                total_samples = metrics.get("total_samples", 0)
                print(f"\n[Eval diagnostics]")

                print(f"\nTotal samples: {total_samples}")

                print(f"\nTarget distribution:")
                for cls in sorted(metrics.get("target_class_counts", {}).keys()):
                    count = metrics["target_class_counts"][cls]
                    pct = 100.0 * count / total_samples if total_samples > 0 else 0.0
                    print(f"  class {cls}: {count} ({pct:.1f}%)")

                print(f"\nPrediction distribution:")
                for cls in sorted(metrics.get("pred_class_counts", {}).keys()):
                    count = metrics["pred_class_counts"][cls]
                    pct = 100.0 * count / total_samples if total_samples > 0 else 0.0
                    print(f"  class {cls}: {count} ({pct:.1f}%)")

                unique_targets = metrics.get("unique_labels", [])
                unique_preds = sorted(metrics.get("pred_class_counts", {}).keys())
                print(f"\nUnique labels in targets: {unique_targets}")
                print(f"Unique labels in predictions: {unique_preds}")

                confusion = metrics.get("confusion", {})
                if confusion:
                    print(f"\nConfusion matrix:")
                    all_classes = sorted(set(k[0] for k in confusion.keys()) | set(k[1] for k in confusion.keys()))
                    header = "         " + " ".join(f"pred={c:>5}" for c in all_classes)
                    print(header)
                    for true_cls in all_classes:
                        row = f"true={true_cls} "
                        for pred_cls in all_classes:
                            count = confusion.get((true_cls, pred_cls), 0)
                            row += f" {count:>6}  "
                        print(row)
                    print(f"\nPer-class metrics:")
                    all_classes = sorted(set(k[0] for k in confusion.keys()) | set(k[1] for k in confusion.keys()))
                    for cls in all_classes:
                        tp = confusion.get((cls, cls), 0)
                        fp = sum(confusion.get((other, cls), 0) for other in all_classes if other != cls)
                        fn = sum(confusion.get((cls, other), 0) for other in all_classes if other != cls)
                        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                        print(f"  class {cls}: precision={precision:.3f}, recall={recall:.3f}, F1={f1:.3f}")
                print()

            uplink_rate_avg = sum(uplink_rates_this_round) / len(uplink_rates_this_round)
            uplink_bytes_avg = sum(uplink_bytes_this_round) / len(uplink_bytes_this_round)
            downlink_bytes = len(down_payload)

            plot_title = (
                f"FL Metrics | dataset={self.dataset} | method={run_meta['compression_method']} | "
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
                extra_metrics=metrics,
            )

            if leaf_stat_csv_path is not None and self.test_client_datasets is not None:
                model_flops = self._get_model_flops(global_model)
                batch_size = int(self.run_config.get("batch_size", 32))
                epochs = int(self.run_config.get("epochs", 5))

                for i in sampled_indices:
                    client_id = self.client_ids[i]
                    client_test_data = self.test_client_datasets[i]
                    num_samples = len(client_test_data)
                    client_metrics = self.training.evaluate_detailed(global_model, client_test_data)
                    hierarchy = self.client_hierarchies.get(client_id, "")

                    train_num_samples = len(self.client_data[i])
                    client_flops = calculate_client_flops(
                        model_flops, train_num_samples, batch_size, epochs
                    )

                    result_utils.save_leaf_stat_metrics_row(
                        leaf_stat_csv_path,
                        {
                            "client_id": client_id,
                            "round_number": r + 1,
                            "hierarchy": hierarchy,
                            "num_samples": num_samples,
                            "accuracy": client_metrics["accuracy"],
                            "loss": client_metrics["loss"],
                            "perplexity": client_metrics["perplexity"],
                            "flops_estimate": client_flops,
                        },
                    )

            client_bytes_written = sum(uplink_bytes_this_round)
            client_bytes_read = client_bytes_written
            server_bytes_written = downlink_bytes
            server_bytes_read = client_bytes_written

            model_flops = self._get_model_flops(global_model)
            batch_size = int(self.run_config.get("batch_size", 32))
            epochs = int(self.run_config.get("epochs", 5))
            train_sizes = [len(self.client_data[i]) for i in sampled_indices]
            round_flops = self._calculate_round_flops(model_flops, train_sizes, batch_size, epochs)

            result_utils.save_leaf_sys_metrics_row(
                leaf_sys_csv_path,
                {
                    "round_number": r + 1,
                    "server_bytes_written": server_bytes_written,
                    "server_bytes_read": server_bytes_read,
                    "client_bytes_written": client_bytes_written,
                    "client_bytes_read": client_bytes_read,
                    "compute_seconds": round_total_s,
                    "flops_estimate": round_flops,
                },
            )

            if self.uplink_byte_budget > 0 or self.max_uplink_encode_time_ms > 0:
                out_path = f"{run_path}/uplink_constraints_round_{r + 1}.json"
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(constraints_this_round, f, indent=2)
                ok_b = [c["uplink_budget_ok_bytes"] for c in constraints_this_round]
                ok_t = [c["uplink_budget_ok_time"] for c in constraints_this_round]
                print(
                    f"[constraints] round {r + 1}: "
                    f"bytes_ok={sum(bool(x) for x in ok_b)}/{len(ok_b)} "
                    f"time_ok={sum(bool(x) for x in ok_t)}/{len(ok_t)}"
                )

            if self.checkpoint_every > 0 and ((r + 1) % self.checkpoint_every == 0):
                checkpoint = self._build_checkpoint(
                    completed_round=r + 1,
                    global_model=global_model,
                    accuracy_per_round=accuracy_per_round,
                    uplink_compression_rates=uplink_compression_rates,
                    downlink_compression_rates=downlink_compression_rates,
                    resolved_model_id=resolved_model_id,
                )
                result_utils.save_simulation_checkpoint(run_path, checkpoint)

            print(f"{'─' * 40}")
            print(f"Round {r + 1}/{self.num_rounds}")
            print(f"{'─' * 40}")
            print()
            print("Metrics:")
            for line in format_metrics(metrics):
                print(line)
            print()
            print("Communication:")
            print(f"  uplink   = {uplink_rate_avg:.2f}% compression | avg {uplink_bytes_avg:.1f} bytes")
            print(f"  downlink = {down_rate:.2f}% compression | {downlink_bytes} bytes")
            print()
            print("Timing:")
            print(f"  total_round      = {round_total_s:.2f}s")
            print(f"  uplink_encode    = {uplink_encode_s_avg:.3f}s (avg/client)")
            print(f"  uplink_decode    = {uplink_decode_s_avg:.3f}s (avg/client)")
            print(f"  downlink_encode  = {downlink_encode_s:.3f}s")

            # Machine-parseable progress marker for run_sweep.py
            print(f"[PROGRESS] {r + 1} {self.num_rounds} {accuracy:.2f} {uplink_rate_avg:.1f}", flush=True)

            verbose_clients = self.run_config.get("verbose_clients", False)
            if verbose_clients:
                print()
                print("Clients:")
                for idx, i in enumerate(sampled_indices):
                    client_id = self.client_ids[i]
                    scale = self._delta_scale_per_client[i] if self.update_type == "delta" else 0.0
                    print(f"  [client {client_id}]")
                    print(f"    scale        = {scale:.6g}")
                    print(f"    uplink_bytes = {uplink_bytes_this_round[idx]}")
                    print(f"    encode_time  = {uplink_encode_s_this_round[idx]:.3f}s")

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
                "client_pool_size": int(self.client_pool_size),
                "client_ids": list(self.client_ids),
            }
            out_dir = self.delta_collector.dump_to_run_dir(run_path=run_path, meta=meta)
            print(f"[delta collector] wrote samples to: {out_dir}")

        return accuracy_per_round, uplink_compression_rates, downlink_compression_rates
