# tools/bench_codec_cost.py
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Subset

# Ensure repo root is on PYTHONPATH (before importing local packages)
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Standardized output location:
#   <repo-root>/results/bench_codec_cost/YYYY-MM-DD_HH-MM-SS/
RESULTS_ROOT = REPO_ROOT / "results" / "bench_codec_cost"

from fl_compression.registry import get_compression_method, list_methods

import data_utils
import federated_utils
from train_utils import BasicTraining, TrainingConfig

# Post-refactor model construction via registry
from models.registry import create_model, default_model_for_dataset


# -----------------------------
# Helpers
# -----------------------------

def _utc_stamp() -> str:
    # Avoid deprecated utcnow()
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _baseline_bytes(obj: Dict[str, torch.Tensor]) -> int:
    # Must match "baseline" definition used in FL results (pickle of tensor dict).
    return len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def _percentile(xs: List[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    if len(xs) == 1:
        return float(xs[0])
    k = (len(xs) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(xs[int(k)])
    return float(xs[f] * (c - k) + xs[c] * (k - f))


def _stats(xs: List[float]) -> Tuple[float, float, float]:
    if not xs:
        return float("nan"), float("nan"), float("nan")
    return (
        float(statistics.mean(xs)),
        float(statistics.median(xs)),
        float(_percentile(xs, 95.0)),
    )


def _iter_methods(methods: List[str], include_all: bool) -> List[str]:
    if include_all:
        return list_methods()
    return methods


def _load_dataset(dataset: str):
    if dataset == "cifar10":
        return data_utils.load_cifar_data()
    return data_utils.load_mnist_data()


def _to_canonical_tensor_dict(d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    # stable codec input: CPU + float32 + contiguous
    out: Dict[str, torch.Tensor] = {}
    for k, v in d.items():
        out[k] = v.detach().cpu().float().contiguous()
    return out


def _make_update_payload(
    *,
    dataset: str,
    update_type: str,
    device: str,
    batch_size: int,
    epochs: int,
    lr: float,
    train_subset: int,
    seed: int,
) -> Dict[str, torch.Tensor]:
    """
    Generate a single realistic payload:
      - create a global model
      - train a local copy on a small subset
      - return full params or delta params (params-only)
    """
    if update_type not in ("full", "delta"):
        raise ValueError("update_type must be 'full' or 'delta'")

    torch.manual_seed(int(seed))

    train_data, _test_data = _load_dataset(dataset)
    if train_subset > 0:
        idx = list(range(min(int(train_subset), len(train_data))))
        train_data = Subset(train_data, idx)

    # IMPORTANT: use model registry (federated_utils._model_for_dataset may return a string id now)
    model_id = default_model_for_dataset(dataset)

    global_model = create_model(model_id)
    param_keys = federated_utils._param_keys(global_model)

    global_state_cpu = {k: v.detach().cpu() for k, v in global_model.state_dict().items()}
    global_params = federated_utils._extract_params(global_state_cpu, param_keys)

    local_model = create_model(model_id)
    local_model.load_state_dict(global_model.state_dict())

    train_cfg = TrainingConfig(
        epochs=int(epochs),
        lr=float(lr),
        batch_size_eval=1000,
        optimizer="sgd",
        momentum=0.0,
        weight_decay=0.0,
        device=device,
    )
    trainer = BasicTraining(train_cfg)
    loader = DataLoader(train_data, batch_size=int(batch_size), shuffle=True)

    local_state = trainer.train(local_model, loader)
    local_state_cpu = {k: v.detach().cpu() for k, v in local_state.items()}
    local_params = federated_utils._extract_params(local_state_cpu, param_keys)

    if update_type == "delta":
        update = federated_utils._sub_params(local_params, global_params, param_keys)
    else:
        update = local_params

    return _to_canonical_tensor_dict(update)


@dataclass
class BenchRow:
    dataset: str
    update_type: str
    method: str
    level: str          # "aggregate" | "per_tensor"
    tensor_name: str    # "__all__" or param name
    op: str             # "compress" | "decompress"
    repeats: int
    warmup: int
    mean_s: float
    median_s: float
    p95_s: float
    payload_bytes: int
    baseline_bytes: int
    compression_rate_pct: float


def _write_csv(path: Path, rows: List[BenchRow]) -> None:
    _ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset",
            "update_type",
            "method",
            "level",
            "tensor_name",
            "op",
            "repeats",
            "warmup",
            "mean_s",
            "median_s",
            "p95_s",
            "payload_bytes",
            "baseline_bytes",
            "compression_rate_pct",
        ])
        for r in rows:
            w.writerow([
                r.dataset,
                r.update_type,
                r.method,
                r.level,
                r.tensor_name,
                r.op,
                r.repeats,
                r.warmup,
                f"{r.mean_s:.9g}",
                f"{r.median_s:.9g}",
                f"{r.p95_s:.9g}",
                r.payload_bytes,
                r.baseline_bytes,
                f"{r.compression_rate_pct:.6g}",
            ])


def _write_run_config(path: Path, cfg: Dict[str, Any]) -> None:
    _ensure_dir(path.parent)
    path.write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")


def _bench_one(
    method_obj,
    update: Dict[str, torch.Tensor],
    *,
    repeats: int,
    warmup: int,
    level: str,
    tensor_name: str,
    dataset: str,
    update_type: str,
    method_name: str,
) -> List[BenchRow]:
    rows: List[BenchRow] = []

    baseline = _baseline_bytes(update)

    # compress timing
    for _ in range(int(warmup)):
        _ = method_obj.compress(update)

    comp_times: List[float] = []
    payload: Optional[bytes] = None
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        payload = method_obj.compress(update)
        t1 = time.perf_counter()
        comp_times.append(t1 - t0)

    payload = payload if payload is not None else method_obj.compress(update)
    payload_bytes = len(payload)

    # decompress timing
    for _ in range(int(warmup)):
        _ = method_obj.decompress(payload)

    decomp_times: List[float] = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        _ = method_obj.decompress(payload)
        t1 = time.perf_counter()
        decomp_times.append(t1 - t0)

    c_mean, c_med, c_p95 = _stats(comp_times)
    d_mean, d_med, d_p95 = _stats(decomp_times)

    rate = 0.0 if baseline == 0 else (100.0 * (baseline - payload_bytes) / baseline)

    rows.append(BenchRow(
        dataset=dataset,
        update_type=update_type,
        method=method_name,
        level=level,
        tensor_name=tensor_name,
        op="compress",
        repeats=repeats,
        warmup=warmup,
        mean_s=c_mean,
        median_s=c_med,
        p95_s=c_p95,
        payload_bytes=payload_bytes,
        baseline_bytes=baseline,
        compression_rate_pct=rate,
    ))
    rows.append(BenchRow(
        dataset=dataset,
        update_type=update_type,
        method=method_name,
        level=level,
        tensor_name=tensor_name,
        op="decompress",
        repeats=repeats,
        warmup=warmup,
        mean_s=d_mean,
        median_s=d_med,
        p95_s=d_p95,
        payload_bytes=payload_bytes,
        baseline_bytes=baseline,
        compression_rate_pct=rate,
    ))
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Microbenchmark codec compress/decompress cost.")
    p.add_argument("--datasets", nargs="+", default=["mnist", "cifar10"], choices=["mnist", "cifar10"])
    p.add_argument("--update_types", nargs="+", default=["full", "delta"], choices=["full", "delta"])

    p.add_argument("--all_methods", action="store_true", help="Benchmark all registered fl_compression methods.")
    p.add_argument("--methods", nargs="*", default=[], help="Methods to benchmark (if not --all_methods).")

    # payload generation
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--train_subset", type=int, default=512, help="Limit train examples for quick payload.")
    p.add_argument("--seed", type=int, default=0)

    # codec params used by some methods
    p.add_argument("--num_bits", type=int, default=8)
    p.add_argument("--delta_scale", type=float, default=0.02)
    p.add_argument("--rice_k", type=int, default=2)
    p.add_argument("--exp_golomb_k", type=int, default=1)
    p.add_argument("--varint_payload_bits", type=int, default=7, help="Payload bits for LEB128/varint-style coders (e.g., 5/6/7).")

    # timing
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)

    # granularity
    p.add_argument("--per_tensor", action="store_true", help="Also benchmark each tensor individually.")
    return p


def _try_construct(method: str, candidates: List[Dict[str, Any]]):
    """
    Try constructing a method with multiple kwarg sets (from most specific to least).
    This keeps the benchmark resilient to method-specific __init__ signatures.
    """
    last_err: Optional[Exception] = None
    for kw in candidates:
        try:
            return get_compression_method(method, **kw)
        except TypeError as e:
            last_err = e
            continue
        except Exception as e:
            last_err = e
            break
    if last_err is None:
        raise RuntimeError("Unknown construction error (no candidates tried).")
    raise last_err


def _make_method(method: str, args: argparse.Namespace, update_type: str):
    """
    Construct compression method in a robust way.
    We generate candidate kwargs and try them in decreasing order of specificity.
    """
    delta_mode = (update_type == "delta")

    kw_common = {
        "delta_mode": bool(delta_mode),
        "delta_scale": float(args.delta_scale),
    }
    kw_quant = {"num_bits": int(args.num_bits)}
    kw_rice = {"k": int(args.rice_k)}
    kw_exp_golomb = {"k": int(args.exp_golomb_k)}

    # FEDCODE convention: leb128/adaptive_leb128 use k == payload bits (5/6/7)
    kw_leb128 = {"k": int(args.varint_payload_bits)}
    # Some variants might still accept varint_payload_bits
    kw_varint = {"varint_payload_bits": int(args.varint_payload_bits)}

    candidates: List[Dict[str, Any]] = []
    m = method.lower()

    if m in ("golomb_rice", "adaptive_golomb_rice"):
        candidates.append({**kw_common, **kw_rice})
        candidates.append({**kw_rice})
        candidates.append({**kw_common})
    elif m in ("exp_golomb", "adaptive_exp_golomb"):
        candidates.append({**kw_common, **kw_exp_golomb})
        candidates.append({**kw_exp_golomb})
        candidates.append({**kw_common})
    elif m in ("leb128", "adaptive_leb128"):
        candidates.append({**kw_common, **kw_leb128})
        candidates.append({**kw_leb128})
        candidates.append({**kw_common})
        candidates.append({**kw_common, **kw_varint})
        candidates.append({**kw_varint})
    elif m in ("varint", "leb128_varint"):
        candidates.append({**kw_common, **kw_varint})
        candidates.append({**kw_varint})
        candidates.append({**kw_common})
    elif m in ("quantization",):
        candidates.append({**kw_common, **kw_quant})
        candidates.append({**kw_quant})
        candidates.append({**kw_common})
    else:
        candidates.append({**kw_common})
        candidates.append({})

    candidates.append({})
    return _try_construct(method, candidates)


def main() -> None:
    args = build_parser().parse_args()

    stamp = _utc_stamp()
    out_root = RESULTS_ROOT / stamp
    _ensure_dir(out_root)

    methods = _iter_methods(args.methods, include_all=bool(args.all_methods))
    if not methods:
        raise SystemExit("No methods selected. Use --all_methods or pass --methods ...")

    run_cfg: Dict[str, Any] = {
        "timestamp_utc": stamp,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": args.device,
        "datasets": args.datasets,
        "update_types": args.update_types,
        "methods": methods,
        "payload_generation": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "train_subset": args.train_subset,
            "seed": args.seed,
        },
        "timing": {"repeats": args.repeats, "warmup": args.warmup},
        "per_tensor": bool(args.per_tensor),
        "codec_params": {
            "num_bits": args.num_bits,
            "delta_scale": args.delta_scale,
            "rice_k": args.rice_k,
            "exp_golomb_k": args.exp_golomb_k,
            "varint_payload_bits": args.varint_payload_bits,
        },
    }
    _write_run_config(out_root / "run_config.json", run_cfg)

    rows: List[BenchRow] = []

    for dataset in args.datasets:
        for update_type in args.update_types:
            update_payload = _make_update_payload(
                dataset=dataset,
                update_type=update_type,
                device=args.device,
                batch_size=args.batch_size,
                epochs=args.epochs,
                lr=args.lr,
                train_subset=args.train_subset,
                seed=args.seed,
            )

            for method_name in methods:
                try:
                    method_obj = _make_method(method_name, args, update_type)
                except Exception as e:
                    print(f"[skip] method={method_name} could not be constructed: {e}")
                    continue

                # aggregate benchmark
                rows.extend(_bench_one(
                    method_obj,
                    update_payload,
                    repeats=args.repeats,
                    warmup=args.warmup,
                    level="aggregate",
                    tensor_name="__all__",
                    dataset=dataset,
                    update_type=update_type,
                    method_name=method_name,
                ))

                # per-tensor benchmark
                if args.per_tensor:
                    for k, t in update_payload.items():
                        one = {k: t}
                        rows.extend(_bench_one(
                            method_obj,
                            one,
                            repeats=args.repeats,
                            warmup=args.warmup,
                            level="per_tensor",
                            tensor_name=k,
                            dataset=dataset,
                            update_type=update_type,
                            method_name=method_name,
                        ))

                print(f"[ok] dataset={dataset} update={update_type} method={method_name}")

    _write_csv(out_root / "codec_cost.csv", rows)
    print(f"\nWrote:\n  {out_root / 'codec_cost.csv'}\n  {out_root / 'run_config.json'}")


if __name__ == "__main__":
    main()
