# tools/run_sweep.py
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import math
import time
from collections import defaultdict

import matplotlib.pyplot as plt

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.live import Live
from rich.console import Group

# Ensure repo root is on PYTHONPATH (before importing local packages)
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Standardized output location:
#   <repo-root>/results/run_sweep/YYYY-MM-DD_HH-MM-SS/
RESULTS_ROOT = REPO_ROOT / "results" / "run_sweep"

# This expects main.py to print a line starting with "runs/..." or "runs\..."
RUN_PATH_RE = re.compile(r"^(runs[\\/].+)$", re.MULTILINE)


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class RunSeries:
    """Holds results from one run (one method/k on one dataset)."""
    dataset: str
    model: str
    method: str
    update_type: str
    run_dir: Path
    rounds: List[int]
    accuracy: List[float]
    uplink_rate: List[Optional[float]]
    downlink_rate: List[Optional[float]]
    uplink_bytes: List[Optional[float]]
    downlink_bytes: List[Optional[float]]
    round_total_s: List[Optional[float]]
    uplink_encode_s: List[Optional[float]]
    uplink_decode_s: List[Optional[float]]
    downlink_encode_s: List[Optional[float]]
    uplink_codeword_rows: List[Dict[str, Any]]
    cmd: List[str]
    k: Optional[int] = None
    num_bits: Optional[int] = None
    delta_scale: Optional[float] = None
    seed: Optional[int] = None
    adaptive_scale_mode: Optional[str] = None
    target_zero_frac: Optional[float] = None
    adapt_rate: Optional[float] = None
    drift_lambda: Optional[float] = None


# -----------------------------
# Helpers
# -----------------------------
def _codeword_rows_mean_std(rows):
    """
    Compute mean/std of codeword bits from per-client dict rows.

    Prefer cw_mean_bits (new), fall back to codeword_bits_mean (legacy).
    If cw_n exists, compute weighted mean/std with weights=cw_n.
    """
    if not rows:
        return float("nan"), float("nan")

    vals = []
    wts = []
    for r in rows:
        if not isinstance(r, dict):
            continue

        v = r.get("cw_mean_bits")
        if v is None:
            v = r.get("codeword_bits_mean")
        if v is None:
            continue

        w = r.get("cw_n", 1)

        try:
            vals.append(float(v))
            wts.append(float(w) if w is not None else 1.0)
        except Exception:
            continue

    if not vals:
        return float("nan"), float("nan")

    total_w = sum(wts)
    if total_w <= 0:
        mu = sum(vals) / len(vals)
        var = sum((x - mu) ** 2 for x in vals) / max(1, len(vals))
        return mu, var ** 0.5

    mu = sum(v * w for v, w in zip(vals, wts)) / total_w
    var = sum(w * (v - mu) ** 2 for v, w in zip(vals, wts)) / total_w
    return mu, var ** 0.5

def _std(vals: List[float]) -> float:
    if not vals:
        return 0.0
    m = sum(vals) / len(vals)
    return (sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5


def _is_adaptive_method(method: str) -> bool:
    return method.startswith("adaptive_")


def _generate_run_name(
    dataset: str,
    methods: List[str],
    num_rounds: int,
    epochs: int,
    k: Optional[int],
    delta_scale: float,
) -> str:
    methods_set = set(methods)
    all_adaptive = all(_is_adaptive_method(m) for m in methods_set)
    all_static = not any(_is_adaptive_method(m) for m in methods_set)

    if all_adaptive:
        group = "adaptive_all"
    elif all_static:
        group = "static_all"
    else:
        group = "_".join(sorted(methods_set))

    if len(methods) > 3:
        first = methods[0]
        remaining = len(methods) - 1
        group = f"{first}_and_{remaining}more"

    k_str = f"_k{k}" if k is not None else ""
    ds_str = f"_ds{delta_scale}" if delta_scale != 0.01 else ""

    return f"{dataset.replace(':', '_')}_{group}_{num_rounds}r_{epochs}e{k_str}{ds_str}"


def _weighted_quantile(sorted_vals: List[float], sorted_weights: List[float], q: float) -> float:
    """Compute weighted quantile for q in [0,1]. Inputs must be sorted by vals."""
    if not sorted_vals:
        return 0.0
    total_w = float(sum(sorted_weights))
    if total_w <= 0:
        # Fallback to unweighted index
        idx = int(q * (len(sorted_vals) - 1))
        return float(sorted_vals[max(0, min(idx, len(sorted_vals) - 1))])

    target = q * total_w
    acc = 0.0
    for v, w in zip(sorted_vals, sorted_weights):
        acc += float(w)
        if acc >= target:
            return float(v)
    return float(sorted_vals[-1])


def _bxp_stats_from_samples(samples: List[float], weights: Optional[List[float]] = None) -> Dict[str, float]:
    """Compute bxp-compatible stats using Tukey whiskers (1.5 * IQR)."""
    if not samples:
        return {"med": 0.0, "q1": 0.0, "q3": 0.0, "whislo": 0.0, "whishi": 0.0, "mean": 0.0}

    if weights is None:
        weights = [1.0] * len(samples)

    pairs = sorted(zip(samples, weights), key=lambda x: x[0])
    vals = [float(v) for v, _ in pairs]
    wts = [float(w) for _, w in pairs]

    mean = sum(v * w for v, w in zip(vals, wts)) / max(1e-12, sum(wts))
    q1 = _weighted_quantile(vals, wts, 0.25)
    med = _weighted_quantile(vals, wts, 0.50)
    q3 = _weighted_quantile(vals, wts, 0.75)
    iqr = q3 - q1
    whislo = max(vals[0], q1 - 1.5 * iqr)
    whishi = min(vals[-1], q3 + 1.5 * iqr)

    return {"med": med, "q1": q1, "q3": q3, "whislo": whislo, "whishi": whishi, "mean": mean}
def _utc_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _format_elapsed(seconds: float) -> str:
    """Format seconds as h:m:s."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours}h {minutes}m {secs}s"


def _format_timestamp(ts: float) -> str:
    """Format timestamp as YYYY-MM-DD HH:MM:SS."""
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _build_live_display(
    *,
    start_time: float,
    total_runs: int,
    total_rounds: int,
    completed_rounds: int,
    current_run_index: int,
    current_run_name: str,
    current_command: str,
    current_round: int,
    current_total_rounds: int,
    current_accuracy: float,
    current_uplink_rate: float,
    run_start_time: float,
):
    elapsed = time.time() - start_time
    current_run_elapsed = time.time() - run_start_time if run_start_time > 0 else 0.0
    pct = (completed_rounds / total_rounds * 100) if total_rounds else 0.0

    bar_len = 20
    filled = int((completed_rounds / total_rounds) * bar_len) if total_rounds else 0
    bar = "#" * filled + "-" * (bar_len - filled)

    progress_block = "\n".join([
        f"Started: {_format_timestamp(start_time)}",
        f"Elapsed: {_format_elapsed(elapsed)}",
        "Total progress:",
        f"{bar} {pct:.0f}% [{completed_rounds} of {total_rounds} rounds] "
        f"[{current_run_index} of {total_runs} runs completed]",
    ])

    if current_run_name:
        current_block = "\n".join([
            f">> Running: {current_run_name}",
            f"   Command: {current_command}",
            (
                f"   Progress: R{current_round}/{current_total_rounds} | "
                f"acc: {current_accuracy:.1f}% | "
                f"uplink: {current_uplink_rate:.1f}% | "
                f"{_format_elapsed(current_run_elapsed)}"
            ),
        ])
    else:
        current_block = ">> Waiting for first run..."

    return Group(
        Panel(progress_block, title="Sweep Progress", border_style="cyan"),
        Panel(current_block, title="Current Run", border_style="magenta"),
    )


def _safe_float(x: str) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def _safe_int(x: str) -> Optional[int]:
    try:
        return int(float(x))
    except Exception:
        return None


def _find_run_dir(stdout: str) -> Optional[str]:
    m = RUN_PATH_RE.search(stdout or "")
    return m.group(1).strip() if m else None


def _looks_like_round_results(header: List[str], first_row: List[str]) -> bool:
    if not header or not first_row:
        return False
    h = [c.strip().lower() for c in header]
    if not any(c == "round" or c.startswith("round") for c in h):
        return False
    if not any("acc" in c for c in h):
        return False
    try:
        int(first_row[0])
        return True
    except Exception:
        return False


def _load_round_csv(
    run_dir: Path,
) -> Tuple[
    List[int],
    List[float],
    List[Optional[float]],
    List[Optional[float]],
    List[Optional[float]],
    List[Optional[float]],
    List[Optional[float]],
    List[Optional[float]],
    List[Optional[float]],
    List[Optional[float]],
]:
    """
    Returns:
      rounds, acc,
      uplink_rate, downlink_rate, uplink_bytes, downlink_bytes,
      round_total_s, uplink_encode_s_avg, uplink_decode_s_avg, downlink_encode_s
    """
    csv_files = sorted(run_dir.glob("*.csv")) or sorted(run_dir.rglob("*.csv"))

    candidate: Optional[Path] = None
    for f in csv_files:
        try:
            with f.open("r", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                header = next(reader, None)
                first_row = next(reader, None)
                if header and first_row and _looks_like_round_results(header, first_row):
                    candidate = f
                    break
        except Exception:
            continue

    if candidate is None:
        raise FileNotFoundError(f"No per-round CSV found in {run_dir}")

    with candidate.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        cols = [c.strip().lower() for c in header]

        def idx(pred) -> Optional[int]:
            for i, c in enumerate(cols):
                if pred(c):
                    return i
            return None

        i_round = idx(lambda c: c == "round" or c.startswith("round"))
        i_acc = idx(lambda c: "acc" in c)

        i_ur = idx(lambda c: "uplink" in c and ("rate" in c or "compression" in c))
        i_dr = idx(lambda c: "downlink" in c and ("rate" in c or "compression" in c))
        i_ub = idx(lambda c: "uplink" in c and "bytes" in c)
        i_db = idx(lambda c: "downlink" in c and "bytes" in c)

        # Timing columns (best-effort)
        i_round_total_s = idx(lambda c: "roundtotalseconds" in c)
        i_u_enc = idx(lambda c: "uplink" in c and "encode" in c and (c.endswith("_s") or "sec" in c or "time" in c))
        i_u_dec = idx(lambda c: "uplink" in c and "decode" in c and (c.endswith("_s") or "sec" in c or "time" in c))
        i_d_enc = idx(lambda c: "downlink" in c and "encode" in c and (c.endswith("_s") or "sec" in c or "time" in c))

        if i_round is None or i_acc is None:
            raise ValueError(f"Round/Accuracy columns not found in {candidate} header={header}")

        rounds: List[int] = []
        acc: List[float] = []
        ur: List[Optional[float]] = []
        dr: List[Optional[float]] = []
        ub: List[Optional[float]] = []
        db: List[Optional[float]] = []

        round_total_s: List[Optional[float]] = []
        uplink_encode_s: List[Optional[float]] = []
        uplink_decode_s: List[Optional[float]] = []
        downlink_encode_s: List[Optional[float]] = []

        for row in reader:
            if not row:
                continue

            rounds.append(int(row[i_round]))
            acc.append(float(row[i_acc]))

            ur.append(_safe_float(row[i_ur]) if i_ur is not None and i_ur < len(row) else None)
            dr.append(_safe_float(row[i_dr]) if i_dr is not None and i_dr < len(row) else None)
            ub.append(_safe_float(row[i_ub]) if i_ub is not None and i_ub < len(row) else None)
            db.append(_safe_float(row[i_db]) if i_db is not None and i_db < len(row) else None)

            round_total_s.append(_safe_float(row[i_round_total_s]) if i_round_total_s is not None and i_round_total_s < len(row) else None)
            uplink_encode_s.append(_safe_float(row[i_u_enc]) if i_u_enc is not None and i_u_enc < len(row) else None)
            uplink_decode_s.append(_safe_float(row[i_u_dec]) if i_u_dec is not None and i_u_dec < len(row) else None)
            downlink_encode_s.append(_safe_float(row[i_d_enc]) if i_d_enc is not None and i_d_enc < len(row) else None)

    return rounds, acc, ur, dr, ub, db, round_total_s, uplink_encode_s, uplink_decode_s, downlink_encode_s


def _resolve_run_dir(repo_root: Path, stdout: str) -> Path:
    """
    Old behavior:
      1) try parse from stdout as "runs/...."
      2) fallback to newest folder under repo_root/results/runs
    """
    p = _find_run_dir(stdout)
    if p:
        return (repo_root / p).resolve()

    runs_root = repo_root / "results" / "runs"
    runs = sorted([d for d in runs_root.glob("*") if d.is_dir()], key=lambda x: x.stat().st_mtime, reverse=True)
    if not runs:
        raise RuntimeError("Could not resolve run directory")
    return runs[0]


def _mean_non_none(xs: List[Optional[float]]) -> Optional[float]:
    vals = [v for v in xs if v is not None]
    if not vals:
        return None
    return sum(vals) / float(len(vals))


def _finite_vals(xs: List[Optional[float]]) -> List[float]:
    out: List[float] = []
    for x in xs:
        if x is None:
            continue
        xf = float(x)
        if math.isnan(xf) or math.isinf(xf):
            continue
        out.append(xf)
    return out


def _mean_std(xs: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not xs:
        return None, None
    if len(xs) == 1:
        return float(xs[0]), 0.0
    mu = sum(xs) / len(xs)
    var = sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)
    return float(mu), float(math.sqrt(var))


def _load_uplink_codeword_rows(run_dir: Path) -> List[Dict[str, Any]]:
    """Load per-client/per-round uplink codeword stats rows.

    Reads files produced by federated_utils.py:
        uplink_codeword_stats_round_{r}.json

    Each file contains a list of dict rows. We keep rows as-is (disk-light)
    and aggregate them later into method-level boxplot stats.

    Backward compatibility:
      - legacy rows may contain only: codeword_bits_mean
      - new rows contain cw_* fields (cw_mean_bits, cw_n, cw_p25/p50/p75, whiskers, ...)
    """
    rows_out: List[Dict[str, Any]] = []
    files = sorted(run_dir.glob("uplink_codeword_stats_round_*.json"))
    for p in files:
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict):
                    rows_out.append(row)
        except Exception:
            continue
    return rows_out


# -----------------------------
# Runner
# -----------------------------
def run_one(
    python: str,
    main_py: Path,
    dataset: str,
    method: str,
    update_type: str,
    model: Optional[str],
    extra_args: List[str],
    cwd: Path,
    k: Optional[int] = None,
    num_bits: Optional[int] = None,
    delta_scale: Optional[float] = None,
    seed: Optional[int] = None,
    *,
    verbose: bool = False,
    auto_plot: bool = False,
    verbose_main: bool = False,
    run_name: Optional[str] = None,
    show_main_output: bool = False,
    on_progress=None,
) -> RunSeries:
    cmd = [
        python,
        "-u",
        str(main_py),
        "--dataset", dataset,
        "--compression_method", method,
        "--update_type", update_type,
    ]
    if model:
        cmd += ["--model", model]
    if auto_plot:
        cmd.append("--auto_plot")
    if verbose_main:
        cmd.append("--verbose")
    if run_name:
        cmd += ["--run_name", run_name]
    cmd += extra_args

    # Stream subprocess output to parse [PROGRESS] markers
    proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

    stdout_lines = []
    stderr_output = []

    # Track latest progress for live display
    latest_progress = {"round": 0, "total_rounds": 0, "accuracy": 0.0, "uplink_rate": 0.0, "elapsed": 0.0}
    run_start_time = time.time()

    while True:
        line = proc.stdout.readline()
        if not line and proc.poll() is not None:
            break
        if line:
            line = line.rstrip()
            stdout_lines.append(line)
            if line.startswith("[PROGRESS]"):
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        latest_progress["round"] = int(parts[1])
                        latest_progress["total_rounds"] = int(parts[2])
                        latest_progress["accuracy"] = float(parts[3])
                        latest_progress["uplink_rate"] = float(parts[4])
                        latest_progress["elapsed"] = time.time() - run_start_time

                        if on_progress:
                            on_progress(latest_progress.copy())
                    except (ValueError, IndexError):
                        pass

    # Read any remaining stderr
    stderr_output = proc.stderr.read()

    if verbose:
        # Print stdout/stderr from main.py even on success (useful for debugging).
        for l in stdout_lines:
            print(l.rstrip())
        if stderr_output:
            print(stderr_output.rstrip(), file=sys.stderr)

    returncode = proc.returncode

    if returncode != 0:
        for l in stdout_lines:
            print(l.rstrip())
        print(stderr_output.rstrip(), file=sys.stderr)
        raise RuntimeError(f"Run failed: dataset={dataset} method={method} update_type={update_type}")

    if show_main_output:
        for l in stdout_lines:
            print(l.rstrip())

    # Find run_dir from stdout lines
    stdout_str = "\n".join(stdout_lines)
    run_dir = _resolve_run_dir(cwd, stdout_str)

    # Load run_config.json to extract k, num_bits, delta_scale
    k_value: Optional[int] = None
    num_bits_value: Optional[int] = None
    delta_scale_value: Optional[float] = None
    adaptive_scale_mode_value: Optional[str] = None
    target_zero_frac_value: Optional[float] = None
    adapt_rate_value: Optional[float] = None
    drift_lambda_value: Optional[float] = None
    try:
        config_path = run_dir / "run_config.json"
        if config_path.exists():
            import json
            config = json.load(config_path.open())
            k_value = config.get("k")
            num_bits_value = config.get("num_bits")
            delta_scale_value = config.get("delta_scale")
            adaptive_scale_mode_value = config.get("adaptive_scale_mode")
            target_zero_frac_value = config.get("target_zero_frac")
            adapt_rate_value = config.get("adapt_rate")
            drift_lambda_value = config.get("drift_lambda")
    except Exception:
        pass  # Ignore if we can't read config

    (
        rounds, acc, ur, dr, ub, db,
        round_total_s, uplink_encode_s, uplink_decode_s, downlink_encode_s
    ) = _load_round_csv(run_dir)

    cw_rows = _load_uplink_codeword_rows(run_dir)

    return RunSeries(
        dataset=dataset,
        model=model or "",
        method=method,
        k=k_value if k_value is not None else k,
        num_bits=num_bits_value if num_bits_value is not None else num_bits,
        delta_scale=delta_scale_value if delta_scale_value is not None else delta_scale,
        seed=seed,
        update_type=update_type,
        adaptive_scale_mode=adaptive_scale_mode_value,
        target_zero_frac=target_zero_frac_value,
        adapt_rate=adapt_rate_value,
        drift_lambda=drift_lambda_value,
        run_dir=run_dir,
        rounds=rounds,
        accuracy=acc,
        uplink_rate=ur,
        downlink_rate=dr,
        uplink_bytes=ub,
        downlink_bytes=db,
        round_total_s=round_total_s,
        uplink_encode_s=uplink_encode_s,
        uplink_decode_s=uplink_decode_s,
        downlink_encode_s=downlink_encode_s,
        uplink_codeword_rows=cw_rows,
        cmd=cmd,
    )


# -----------------------------
# Output helpers
# -----------------------------
def write_summary_csv(all_runs: List[RunSeries], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def last(xs):
        for v in reversed(xs):
            if v is not None:
                return v
        return None

    from collections import defaultdict
    
    grouped: Dict[Tuple, List[RunSeries]] = defaultdict(list)
    for r in all_runs:
        key = (r.dataset, r.model or "default", r.method, r.k, r.num_bits, r.delta_scale, r.update_type, r.target_zero_frac)
        grouped[key].append(r)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset", "model", "method", "k", "num_bits", "delta_scale", "update_type", "target_zero_frac",
            "num_seeds",
            "final_acc_mean", "final_acc_std",
            "best_acc_mean", "best_acc_std",
            "final_uplink_rate_mean", "final_uplink_rate_std",
            "final_downlink_rate_mean", "final_downlink_rate_std",
            "final_uplink_bytes_mean", "final_uplink_bytes_std",
            "final_downlink_bytes_mean", "final_downlink_bytes_std",
            "mean_round_total_s_mean", "mean_round_total_s_std",
            "mean_uplink_codeword_rows_mean", "mean_uplink_codeword_rows_std",
            "run_dirs",
        ])

        for key, runs in grouped.items():
            ds, model, method, k, num_bits, delta_scale, ut, tz = key
            
            final_accs = [r.accuracy[-1] if r.accuracy else None for r in runs]
            best_accs = [max(r.accuracy) if r.accuracy else None for r in runs]
            final_urs = [last(r.uplink_rate) for r in runs]
            final_drs = [last(r.downlink_rate) for r in runs]
            final_ubs = [last(r.uplink_bytes) for r in runs]
            final_dbs = [last(r.downlink_bytes) for r in runs]
            round_totals = [_mean_non_none(r.round_total_s) for r in runs]
            cw_mus = [_codeword_rows_mean_std(r.uplink_codeword_rows)[0] for r in runs]
            
            run_dirs = "; ".join(str(r.run_dir) for r in runs)
            
            def stats(vals):
                finite = [v for v in vals if v is not None and not (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))]
                if not finite:
                    return None, None
                mu = sum(finite) / len(finite)
                if len(finite) > 1:
                    var = sum((x - mu) ** 2 for x in finite) / (len(finite) - 1)
                    std = math.sqrt(var)
                else:
                    std = 0.0
                return mu, std
            
            final_acc_mu, final_acc_std = stats(final_accs)
            best_acc_mu, best_acc_std = stats(best_accs)
            final_ur_mu, final_ur_std = stats(final_urs)
            final_dr_mu, final_dr_std = stats(final_drs)
            final_ub_mu, final_ub_std = stats(final_ubs)
            final_db_mu, final_db_std = stats(final_dbs)
            round_total_mu, round_total_std = stats(round_totals)
            cw_mu_val, cw_std = stats(cw_mus)
            
            w.writerow([
                ds, model, method, k, num_bits, delta_scale, ut, tz,
                len(runs),
                final_acc_mu, final_acc_std,
                best_acc_mu, best_acc_std,
                final_ur_mu, final_ur_std,
                final_dr_mu, final_dr_std,
                final_ub_mu, final_ub_std,
                final_db_mu, final_db_std,
                round_total_mu, round_total_std,
                cw_mu_val, cw_std,
                run_dirs,
            ])

    print(f"[saved] {out_path}")


def write_sweep_config(out_path: Path, args: argparse.Namespace, grid: Dict[str, Any], runs: List[RunSeries]) -> None:
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "grid": grid,
        "args": vars(args),
        "runs": [
            {
                "dataset": r.dataset,
                "model": r.model or "default",
                "method": r.method,
                "k": r.k,
                "num_bits": r.num_bits,
                "delta_scale": r.delta_scale,
                "update_type": r.update_type,
                "run_dir": str(r.run_dir),
                "cmd": r.cmd,
            }
            for r in runs
        ],
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[saved] {out_path}")


def _bar_by_method_from_round_series(
    runs: List[RunSeries],
    *,
    dataset: str,
    legend_fields: List[str],
    values_getter,  # returns per-round series (List[Optional[float]])
) -> Tuple[List[str], List[float], List[float]]:
    """
    Aggregates all per-round values by method across runs, returns:
      labels, means, stds

    Uses configurable legend_fields for grouping.
    """
    groups: Dict[str, List[float]] = defaultdict(list)

    for r in runs:
        if r.dataset != dataset:
            continue
        vals = _finite_vals(values_getter(r))
        if vals:
            label = _run_label(r, legend_fields)
            groups[label].extend(vals)

    labels = list(groups.keys())
    means: List[float] = []
    stds: List[float] = []
    for m in labels:
        mu, sd = _mean_std(groups[m])
        means.append(mu if mu is not None else float("nan"))
        stds.append(sd if sd is not None else 0.0)

    return labels, means, stds


def _method_k_label(method: str, k: Optional[int]) -> str:
    """Create label including k value if available."""
    if k is not None:
        return f"{method} (k={k})"
    return method


def _parse_int_list_csv(s: str, default_single: int) -> List[int]:
    """Parse comma-separated int string into list, returning [default_single] if empty/None."""
    if not s:
        return [default_single]
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list_csv(s: str, default_single: float) -> List[float]:
    """Parse comma-separated float string into list, returning [default_single] if empty/None."""
    if not s:
        return [default_single]
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _method_uses_k(method: str) -> bool:
    """Return True if method uses k parameter."""
    return method in {
        "golomb_rice", "adaptive_golomb_rice",
        "exp_golomb", "adaptive_exp_golomb",
        "leb2k", "adaptive_leb2k",
    }


def _method_uses_quant_config(method: str) -> bool:
    """Return True if method uses quantization config (num_bits/delta_scale)."""
    return method in {
        "quantization",
        "elias_gamma", "elias_delta",
        "golomb_rice", "adaptive_golomb_rice",
        "exp_golomb", "adaptive_exp_golomb",
        "leb2k", "adaptive_leb2k",
        "huffman",
    }


def _format_delta_scale(x: Optional[float]) -> str:
    """Format delta_scale for display."""
    if x is None:
        return "None"
    return f"{x:g}"


def _run_label(r: RunSeries, legend_fields: List[str]) -> str:
    """Build label from RunSeries using configurable fields."""
    parts = []
    for field in legend_fields:
        if field == "method":
            parts.append(r.method)
        elif field == "k" and r.k is not None:
            parts.append(f"k={r.k}")
        elif field == "num_bits" and r.num_bits is not None:
            parts.append(f"bits={r.num_bits}")
        elif field == "delta_scale" and r.delta_scale is not None:
            parts.append(f"ds={_format_delta_scale(r.delta_scale)}")
        elif field == "update_type":
            parts.append(r.update_type)
        elif field == "model":
            parts.append(r.model if r.model else "default")
        elif field == "seed" and r.seed is not None:
            parts.append(f"seed={r.seed}")
        elif field == "adaptive_scale_mode" and r.adaptive_scale_mode is not None:
            parts.append(r.adaptive_scale_mode)
        elif field == "target_zero_frac" and r.target_zero_frac is not None:
            parts.append(f"tz={r.target_zero_frac:.2f}")
    return " | ".join(parts)


def _save_bar_plot(
    *,
    labels: List[str],
    means: List[float],
    stds: List[float],
    title: str,
    ylabel: str,
    out_path: Path,
    show: bool,
) -> None:
    if not labels:
        print(f"[skip] {out_path.name} (no data)")
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(labels, means, yerr=stds)
    ax.set_title(title)
    ax.set_xlabel("Method")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    print(f"[saved] {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def _codeword_boxplot_by_method(
    runs: List[RunSeries],
    *,
    dataset: str,
    legend_fields: List[str],
) -> Tuple[List[str], List[List[float]]]:
    """Return (labels, samples) for a boxplot of uplink codeword mean bits by method.

    Each sample is the *payload-level* mean bits-per-symbol measured for one client in
    one round (cw_mean_bits). This is what you want if the plot title is
    "mean bits per symbol".

    NOTE: We intentionally return raw samples here (not bxp dicts). This avoids the
    common Matplotlib footgun where a single bxp dict's keys (med/q1/q3/...) become
    x-axis tick labels.
    """
    per_method_samples: Dict[str, List[float]] = defaultdict(list)

    for r in runs:
        if r.dataset != dataset:
            continue
        for row in r.uplink_codeword_rows:
            if not isinstance(row, dict):
                continue

            v = row.get("cw_mean_bits")
            if v is None:
                v = row.get("codeword_bits_mean")  # legacy
            if v is None:
                continue

            try:
                vf = float(v)
            except Exception:
                continue
            if math.isnan(vf) or math.isinf(vf):
                continue

            per_method_samples[_run_label(r, legend_fields)].append(vf)

    labels = sorted(per_method_samples.keys())
    data = [per_method_samples[m] for m in labels]
    return labels, data


def _save_box_plot(
    data,
    *,
    labels=None,
    title: str,
    ylabel: str,
    out_path: Path,
    show: bool,
):
    """
    Save a standard boxplot figure.

    `data` must be a list of numeric sequences (one per method).
    This helper sanitizes inputs by coercing values to float and dropping non-numerics.
    """
    def _to_float_list(seq):
        out = []
        if seq is None:
            return out
        for x in seq:
            if x is None:
                continue
            try:
                fx = float(x)
            except Exception:
                continue
            # drop NaNs
            if fx != fx:
                continue
            out.append(fx)
        return out

    clean = [_to_float_list(series) for series in data]
    # If a method has no valid samples, give it [nan] so matplotlib keeps alignment
    clean = [s if len(s) > 0 else [float("nan")] for s in clean]

    fig, ax = plt.subplots(figsize=(max(8, 0.8 * len(clean)), 5))
    ax.boxplot(clean, showmeans=True)

    if labels is not None:
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=30, ha="right")

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)

    if show:
        plt.show()
    plt.close(fig)


def plot_dataset_series(runs: List[RunSeries], out_dir: Path, dataset: str, legend_fields: List[str], show: bool = False) -> None:
    """
    Produces:

      A) One combined figure with 3 panels (stacked):
         1) accuracy per round (line) - averaged across seeds
         2) mean uplink compression rate by method (bar)
         3) mean downlink compression rate by method (bar)

      B) Separate files:
         - accuracy line (averaged across seeds)
         - uplink bar
         - downlink bar
         - codeword-length boxplot (uplink) by method

      C) Time complexity bar plot (mean round_total_s) per method (separate file)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_runs = [r for r in runs if r.dataset == dataset]
    ds_clean = dataset.replace(":", "_")

    # Group runs by (method, k, num_bits, delta_scale, update_type, model) for averaging
    from collections import defaultdict
    acc_groups: Dict[Tuple, List[RunSeries]] = defaultdict(list)
    for r in ds_runs:
        key = (r.method, r.k, r.num_bits, r.delta_scale, r.update_type, r.model or "")
        acc_groups[key].append(r)

    # ----------------------------
    # Separate accuracy plot (line) - averaged across seeds
    # ----------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    for key, group_runs in acc_groups.items():
        method, k, num_bits, delta_scale, ut, model = key
        label = _run_label(group_runs[0], legend_fields)
        
        max_rounds = max(len(r.rounds) for r in group_runs)
        all_accs = []
        for r in group_runs:
            padded = list(r.accuracy) + [r.accuracy[-1]] * (max_rounds - len(r.accuracy))
            all_accs.append(padded)
        
        avg_acc = [sum(all_accs[r][i] for r in range(len(all_accs))) / len(all_accs) for i in range(max_rounds)]
        ax.plot(range(max_rounds), avg_acc, label=label, linewidth=2)
        
        if len(group_runs) > 1:
            std_acc = [math.sqrt(sum((all_accs[r][i] - avg_acc[i]) ** 2 for r in range(len(all_accs))) / (len(all_accs) - 1)) for i in range(max_rounds)]
            ax.fill_between(range(max_rounds), 
                            [avg_acc[i] - std_acc[i] for i in range(max_rounds)],
                            [avg_acc[i] + std_acc[i] for i in range(max_rounds)],
                            alpha=0.2)
    
    ax.set_title(f"{dataset}: Accuracy (averaged across seeds)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize="small", loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    p_acc = out_dir / f"{ds_clean}_accuracy.svg"
    plt.savefig(p_acc, format="svg", bbox_inches="tight")
    print(f"[saved] {p_acc}")
    if show:
        plt.show()
    plt.close(fig)

    # ----------------------------
    # Uplink compression (bar over methods)
    # ----------------------------
    up_labels, up_means, up_stds = _bar_by_method_from_round_series(
        ds_runs,
        dataset=dataset,
        legend_fields=legend_fields,
        values_getter=lambda r: r.uplink_rate,
    )
    _save_bar_plot(
        labels=up_labels,
        means=up_means,
        stds=up_stds,
        title=f"{dataset}: Mean uplink compression rate over rounds",
        ylabel="Uplink compression (%)",
        out_path=out_dir / f"{ds_clean}_uplink_rate_bar.svg",
        show=show,
    )

    # ----------------------------
    # Downlink compression (bar over methods)
    # ----------------------------
    dn_labels, dn_means, dn_stds = _bar_by_method_from_round_series(
        ds_runs,
        dataset=dataset,
        legend_fields=legend_fields,
        values_getter=lambda r: r.downlink_rate,
    )
    _save_bar_plot(
        labels=dn_labels,
        means=dn_means,
        stds=dn_stds,
        title=f"{dataset}: Mean downlink compression rate over rounds",
        ylabel="Downlink compression (%)",
        out_path=out_dir / f"{ds_clean}_downlink_rate_bar.svg",
        show=show,
    )

    # ----------------------------
    # Codeword length (boxplot over methods)
    # ----------------------------
    cw_labels, cw_data = _codeword_boxplot_by_method(ds_runs, dataset=dataset, legend_fields=legend_fields)
    _save_box_plot(
        labels=cw_labels,
        data=cw_data,
        title=f"{dataset}: Uplink codeword length distribution (mean bits per symbol)",
        ylabel="Mean codeword length (bits)",
        out_path=out_dir / f"{ds_clean}_uplink_codeword_bits_box.svg",
        show=show,
    )

    # ----------------------------
    # Combined 3-panel figure:
    #   1) accuracy line (averaged across seeds)
    #   2) uplink bar
    #   3) downlink bar
    # ----------------------------
    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(12, 14))

    # Panel 1: accuracy line (averaged across seeds)
    ax1 = axes[0]
    for key, group_runs in acc_groups.items():
        method, k, num_bits, delta_scale, ut, model = key
        label = _run_label(group_runs[0], legend_fields)
        
        max_rounds = max(len(r.rounds) for r in group_runs)
        all_accs = []
        for r in group_runs:
            padded = list(r.accuracy) + [r.accuracy[-1]] * (max_rounds - len(r.accuracy))
            all_accs.append(padded)
        
        avg_acc = [sum(all_accs[r][i] for r in range(len(all_accs))) / len(all_accs) for i in range(max_rounds)]
        ax1.plot(range(max_rounds), avg_acc, label=label, linewidth=2)
        
        if len(group_runs) > 1:
            std_acc = [math.sqrt(sum((all_accs[r][i] - avg_acc[i]) ** 2 for r in range(len(all_accs))) / (len(all_accs) - 1)) for i in range(max_rounds)]
            ax1.fill_between(range(max_rounds), 
                            [avg_acc[i] - std_acc[i] for i in range(max_rounds)],
                            [avg_acc[i] + std_acc[i] for i in range(max_rounds)],
                            alpha=0.2)
    
    ax1.set_title(f"{dataset}: Accuracy over rounds (averaged across seeds)")
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize="small", loc="center left", bbox_to_anchor=(1.02, 0.5))

    # Panel 2: uplink bar
    ax2 = axes[1]
    if up_labels:
        ax2.bar(up_labels, up_means, yerr=up_stds)
        ax2.set_title(f"{dataset}: Mean uplink compression rate")
        ax2.set_xlabel("Method")
        ax2.set_ylabel("Uplink compression (%)")
        ax2.grid(True, axis="y", alpha=0.3)
        for tick in ax2.get_xticklabels():
            tick.set_rotation(45)
            tick.set_ha("right")
    else:
        ax2.text(0.5, 0.5, "No uplink compression data", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_axis_off()

    # Panel 3: downlink bar
    ax3 = axes[2]
    if dn_labels:
        ax3.bar(dn_labels, dn_means, yerr=dn_stds)
        ax3.set_title(f"{dataset}: Mean downlink compression rate")
        ax3.set_xlabel("Method")
        ax3.set_ylabel("Downlink compression (%)")
        ax3.grid(True, axis="y", alpha=0.3)
        for tick in ax3.get_xticklabels():
            tick.set_rotation(45)
            tick.set_ha("right")
    else:
        ax3.text(0.5, 0.5, "No downlink compression data", ha="center", va="center", transform=ax3.transAxes)
        ax3.set_axis_off()

    fig.tight_layout()
    p_combo = out_dir / f"{ds_clean}_summary_3panel.svg"
    plt.savefig(p_combo, format="svg", bbox_inches="tight")
    print(f"[saved] {p_combo}")
    if show:
        plt.show()
    plt.close(fig)

    # ----------------------------
    # Time complexity per method (bar)
    # ----------------------------
    groups_time: Dict[str, List[float]] = defaultdict(list)
    for r in ds_runs:
        vals = _finite_vals(r.round_total_s)
        if vals:
            label = _run_label(r, legend_fields)
            groups_time[label].extend(vals)

    if groups_time:
        labels = list(groups_time.keys())
        means: List[float] = []
        stds: List[float] = []
        for m in labels:
            mu, sd = _mean_std(groups_time[m])
            means.append(mu if mu is not None else float("nan"))
            stds.append(sd if sd is not None else 0.0)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(labels, means, yerr=stds)
        ax.set_title(f"{dataset}: Time per round (mean round_total_s)")
        ax.set_ylabel("Seconds")
        ax.set_xlabel("Method")
        ax.grid(True, axis="y", alpha=0.3)
        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()
        p = out_dir / f"{ds_clean}_time_complexity.svg"
        plt.savefig(p, format="svg", bbox_inches="tight")
        print(f"[saved] {p}")
        if show:
            plt.show()
        plt.close(fig)
    else:
        print(f"[skip] {ds_clean}_time_complexity.svg (no round_total_s data found)")


def plot_all(all_runs: List[RunSeries], out_dir: Path, show: bool = False, legend_fields: List[str] = None) -> None:
    if legend_fields is None:
        legend_fields = ["method", "k", "update_type"]
    by_ds: Dict[str, List[RunSeries]] = {}
    for r in all_runs:
        by_ds.setdefault(r.dataset, []).append(r)

    for ds, runs in by_ds.items():
        plot_dataset_series(runs, out_dir=out_dir, dataset=ds, legend_fields=legend_fields, show=show)


# -----------------------------
# Resume helpers
# -----------------------------
def _predict_run_name_suffix(
    run_name_base: str,
    method: str,
    k_val: Optional[int],
    num_bits_val: Optional[int],
    delta_scale_val: Optional[float],
    tz_val: Optional[float],
    seed_val: Optional[int],
    adaptive_scale_mode: str,
) -> str:
    parts = [run_name_base, method]
    if k_val is not None:
        parts.append(f"k{k_val}")
    if num_bits_val is not None:
        parts.append(f"b{num_bits_val}")
    if delta_scale_val is not None:
        parts.append(f"ds{delta_scale_val:g}")
    if adaptive_scale_mode != "none":
        parts.append(adaptive_scale_mode)
        if tz_val is not None:
            parts.append(f"tz{tz_val:g}")
    if seed_val is not None:
        parts.append(f"seed{seed_val}")
    return "_".join(parts)


def _find_existing_run_dir(repo_root: Path, suffix: str) -> Optional[Path]:
    runs_root = repo_root / "results" / "runs"
    if not runs_root.is_dir():
        return None
    candidates = []
    for d in runs_root.iterdir():
        if d.is_dir() and d.name.endswith(suffix):
            candidates.append(d)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _run_dir_has_valid_results(run_dir: Path, num_rounds: int) -> bool:
    try:
        rounds, _, _, _, _, _, _, _, _, _ = _load_round_csv(run_dir)
        return len(rounds) >= num_rounds
    except Exception:
        return False


def _make_runseries_from_existing(
    run_dir: Path,
    dataset: str,
    model: Optional[str],
    method: str,
    update_type: str,
    k_val: Optional[int],
    num_bits_val: Optional[int],
    delta_scale_val: Optional[float],
    seed_val: Optional[int],
    cmd: List[str],
) -> RunSeries:
    rounds, acc, ur, dr, ub, db, round_total_s, uplink_encode_s, uplink_decode_s, downlink_encode_s = _load_round_csv(run_dir)
    cw_rows = _load_uplink_codeword_rows(run_dir)

    k_value: Optional[int] = k_val
    num_bits_value: Optional[int] = num_bits_val
    delta_scale_value: Optional[float] = delta_scale_val
    adaptive_scale_mode_value: Optional[str] = None
    target_zero_frac_value: Optional[float] = None
    adapt_rate_value: Optional[float] = None
    drift_lambda_value: Optional[float] = None

    config_path = run_dir / "run_config.json"
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            k_value = config.get("k", k_val)
            num_bits_value = config.get("num_bits", num_bits_val)
            delta_scale_value = config.get("delta_scale", delta_scale_val)
            adaptive_scale_mode_value = config.get("adaptive_scale_mode")
            target_zero_frac_value = config.get("target_zero_frac")
            adapt_rate_value = config.get("adapt_rate")
            drift_lambda_value = config.get("drift_lambda")
        except Exception:
            pass

    return RunSeries(
        dataset=dataset,
        model=model or "",
        method=method,
        k=k_value,
        num_bits=num_bits_value,
        delta_scale=delta_scale_value,
        seed=seed_val,
        update_type=update_type,
        adaptive_scale_mode=adaptive_scale_mode_value,
        target_zero_frac=target_zero_frac_value,
        adapt_rate=adapt_rate_value,
        drift_lambda=drift_lambda_value,
        run_dir=run_dir,
        rounds=rounds,
        accuracy=acc,
        uplink_rate=ur,
        downlink_rate=dr,
        uplink_bytes=ub,
        downlink_bytes=db,
        round_total_s=round_total_s,
        uplink_encode_s=uplink_encode_s,
        uplink_decode_s=uplink_decode_s,
        downlink_encode_s=downlink_encode_s,
        uplink_codeword_rows=cw_rows,
        cmd=cmd,
    )


def _save_sweep_checkpoint(out_dir: Path, completed_indices: List[int], all_runs: List[RunSeries]) -> None:
    state = {
        "completed_indices": sorted(completed_indices),
        "runs": [
            {
                "dataset": r.dataset,
                "method": r.method,
                "k": r.k,
                "num_bits": r.num_bits,
                "delta_scale": r.delta_scale,
                "update_type": r.update_type,
                "seed": r.seed,
                "run_dir": str(r.run_dir),
            }
            for r in all_runs
        ],
    }
    state_path = out_dir / "sweep_state.json"
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Federated learning sweep runner")

    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--main", default="main.py")
    ap.add_argument("--repo_root", default=str(REPO_ROOT))
    ap.add_argument("--verbose", action="store_true", help="Print stdout/stderr from each main.py run.")

    ap.add_argument("--datasets", nargs="+", default=["mnist", "cifar10"])
    ap.add_argument("--models", nargs="*", default=None)

    ap.add_argument("--methods", nargs="+", default=[
        "baseline",
        "quantization",
        "elias_gamma",
        "elias_delta",
        "golomb_rice",
        "adaptive_golomb_rice",
        "exp_golomb",
        "adaptive_exp_golomb",
        "leb2k",
        "adaptive_leb2k",
        "huffman",
    ])

    ap.add_argument("--update_types", nargs="+", choices=["delta", "full"], default=["delta"])

    # Common experiment args
    ap.add_argument("--num_clients", type=int, default=5)
    ap.add_argument("--num_rounds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default=None)
    ap.add_argument("--num_bits", type=str, default="8")
    ap.add_argument("--delta_scale", type=str, default="0.01")

    ap.add_argument(
        "--legend_fields",
        nargs="+",
        default=["method", "k", "update_type"],
        choices=["method", "k", "num_bits", "delta_scale", "update_type", "model", "seed", "adaptive_scale_mode", "target_zero_frac"],
        help="Fields to include in plot legends / x-axis labels"
    )

    # Controls (defaults match what you previously used)
    ap.add_argument("--k", type=str, default="7", help="k value(s): single integer like '7' or comma-separated like '4,5,6,7'")
    ap.add_argument("--smoothing", type=int, default=12)
    ap.add_argument("--update_strategy", default="dense")
    ap.add_argument("--adaptive_scale_mode", default="none")
    ap.add_argument("--target_zero_frac", type=str, default="0.90", help="Target zero fraction(s): single '0.90' or comma-separated '0.90,0.92,0.94'")
    ap.add_argument("--adapt_rate", type=float, default=0.2, help="EMA rate for adapting delta_scale (0..1)")
    ap.add_argument("--drift_lambda", type=float, default=0.25, help="Blend weight for drift prior (0..1)")
    ap.add_argument("--coder_aware_zero_margin", type=float, default=0.05, help="Allow z_est up to target_zero_frac + margin (default: 0.05)")

    # Optional execution-context constraints (uplink-only)
    ap.add_argument("--uplink_byte_budget", type=int, default=0)
    ap.add_argument("--max_uplink_encode_time_ms", type=float, default=0.0)
    ap.add_argument("--leaf_root", type=str, default="./data/leaf", help="Root directory for LEAF datasets")

    # LEAF experiment options
    ap.add_argument("--seeds", type=str, default="0", help="Seed(s): single like '0' or comma-separated like '0,1,2,3,4'")
    ap.add_argument("--client_frac", type=float, default=1.0, help="Fraction of LEAF users to keep (default: 1.0 = all)")

    ap.add_argument("--run_name", type=str, default=None, help="Name for this run. If not provided, auto-generated from dataset/methods/params.")
    ap.add_argument("--collect_deltas", action="store_true")
    ap.add_argument("--auto_plot", action="store_true", help="Pass --auto_plot to main.py")
    ap.add_argument("--verbose_main", action="store_true", help="Pass --verbose to main.py")
    ap.add_argument("--show_main_output", action="store_true", help="Print main.py stdout output to terminal.")
    ap.add_argument("--extra_main_args", nargs=argparse.REMAINDER, default=[])
    ap.add_argument("--resume", type=str, default=None,
                    help="Path to a previous sweep output directory to resume. "
                         "Already-completed runs are skipped. Results append to the existing directory.")
    ap.add_argument("--show_plots", action="store_true")

    args = ap.parse_args()

    # Parse --k to handle both single value and comma-separated multiple values
    if "," in args.k:
        k_values = [int(x.strip()) for x in args.k.split(",") if x.strip()]
    else:
        k_values = [int(args.k)]

    # Parse --seeds to handle both single value and comma-separated multiple values
    if "," in args.seeds:
        seed_values = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    else:
        seed_values = [int(args.seeds)]

    # Parse num_bits and delta_scale for matrix sweeps
    num_bits_values = _parse_int_list_csv(args.num_bits, 8)
    delta_scale_values = _parse_float_list_csv(args.delta_scale, 0.01)

    # Check if user is explicitly sweeping these
    user_is_sweeping_num_bits = args.num_bits is not None and "," in args.num_bits
    user_is_sweeping_delta_scale = args.delta_scale is not None and "," in args.delta_scale
    user_explicitly_set_delta_scale = "--delta_scale" in sys.argv

    # Parse --target_zero_frac for sweeping multiple values
    if "," in args.target_zero_frac:
        target_zero_frac_values = [float(x.strip()) for x in args.target_zero_frac.split(",") if x.strip()]
    else:
        target_zero_frac_values = [float(args.target_zero_frac)]

    # Parse --adaptive_scale_mode for sweeping multiple values
    if "," in args.adaptive_scale_mode:
        adaptive_scale_mode_values = [x.strip() for x in args.adaptive_scale_mode.split(",") if x.strip()]
    else:
        adaptive_scale_mode_values = [args.adaptive_scale_mode]

    repo_root = Path(args.repo_root).resolve()
    main_py = (repo_root / args.main).resolve()

    if args.run_name:
        sweep_base_name = args.run_name
    else:
        k_for_name_sweep = k_values[0] if len(k_values) == 1 else None
        delta_scale_first = delta_scale_values[0] if delta_scale_values else 0.01
        sweep_base_name = _generate_run_name(
            args.datasets[0],
            args.methods,
            args.num_rounds,
            args.epochs,
            k_for_name_sweep,
            delta_scale_first,
        )
    if args.resume:
        resume_path = Path(args.resume)
        out_dir = (resume_path if resume_path.is_absolute() else REPO_ROOT / args.resume).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        stamp = _utc_stamp()
        out_dir = (RESULTS_ROOT / f"{stamp}_{sweep_base_name}").resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()

    console = Console(force_terminal=True)

    console.print(f"\n[cyan]Sweep started:[/cyan] {_format_timestamp(start_time)}")
    console.print(f"[cyan]Output directory:[/cyan] {out_dir}\n")

    live_state = {
        "current_run_name": "",
        "current_command": "",
        "current_round": 0,
        "current_total_rounds": 0,
        "current_accuracy": 0.0,
        "current_uplink_rate": 0.0,
        "run_start_time": 0.0,
    }

    models = args.models or [None]
    all_runs: List[RunSeries] = []

    grid = {
        "datasets": args.datasets,
        "models": models,
        "methods": args.methods,
        "k_values": k_values,
        "num_bits_values": num_bits_values,
        "delta_scale_values": delta_scale_values,
        "seed_values": seed_values,
        "update_types": args.update_types,
        "adaptive_scale_mode_values": adaptive_scale_mode_values,
        "target_zero_frac_values": target_zero_frac_values,
    }

    planned_runs: List[Tuple[str, Optional[str], str, str, Optional[int], Optional[int], Optional[float], Optional[float], Optional[int], str]] = []
    for ds in args.datasets:
        for model in models:
            for method in args.methods:
                method_k_values = k_values if _method_uses_k(method) else [None]

                method_num_bits_values = num_bits_values
                method_delta_scale_values = delta_scale_values

                for ut in args.update_types:
                    for num_bits_val in method_num_bits_values:
                        for delta_scale_val in method_delta_scale_values:
                            for tz_val in target_zero_frac_values:
                                for k_val in method_k_values:
                                    for seed_val in seed_values:
                                        for asm_val in adaptive_scale_mode_values:
                                            planned_runs.append((ds, model, method, ut, k_val, num_bits_val, delta_scale_val, tz_val, seed_val, asm_val))

    total_runs = len(planned_runs)
    total_rounds = total_runs * args.num_rounds
    completed_rounds = 0
    current_run = 0

    integer_coder_like = {
        "elias_gamma", "elias_delta",
        "leb2k", "adaptive_leb2k",
        "huffman",
        "golomb_rice", "adaptive_golomb_rice",
        "exp_golomb", "adaptive_exp_golomb",
    }

    run_name_base = args.run_name if args.run_name else _generate_run_name(
        args.datasets[0],
        args.methods,
        args.num_rounds,
        args.epochs,
        k_values[0] if len(k_values) == 1 else None,
        delta_scale_values[0] if delta_scale_values else 0.01,
    )

    # Resume: detect already-completed runs
    completed_indices: Set[int] = set()
    if args.resume:
        resume_dir = Path(args.resume)
        state_path = resume_dir / "sweep_state.json"
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                completed_indices = set(state.get("completed_indices", []))
                console.print(f"[yellow]Resume:[/yellow] {len(completed_indices)}/{total_runs} runs already completed per checkpoint")
            except Exception:
                console.print("[yellow]Resume: checkpoint file corrupted, scanning run directories...[/yellow]")

        if not completed_indices:
            console.print("[yellow]Resume: scanning results/runs/ for completed runs...[/yellow]")
            for i, (ds_, model_, method_, ut_, k_val_, nb_, ds_val_, tz_, seed_, asm_) in enumerate(planned_runs):
                suffix = _predict_run_name_suffix(
                    run_name_base,
                    method_, k_val_, nb_, ds_val_, tz_, seed_, asm_,
                )
                existing = _find_existing_run_dir(repo_root, suffix)
                if existing is not None and _run_dir_has_valid_results(existing, args.num_rounds):
                    completed_indices.add(i)
            console.print(f"[yellow]Resume:[/yellow] {len(completed_indices)}/{total_runs} completed runs detected via run directories")

        console.print(f"[yellow]Will run {total_runs - len(completed_indices)} remaining, skip {len(completed_indices)} completed[/yellow]")

    with Live(
        _build_live_display(
            start_time=start_time,
            total_runs=total_runs,
            total_rounds=total_rounds,
            completed_rounds=completed_rounds,
            current_run_index=0,
            current_run_name="",
            current_command="",
            current_round=0,
            current_total_rounds=0,
            current_accuracy=0.0,
            current_uplink_rate=0.0,
            run_start_time=0.0,
        ),
        console=console,
        auto_refresh=False,
    ) as live:
        for run_idx, (ds, model, method, ut, k_val, num_bits_val, delta_scale_val, tz_val, seed_val, adaptive_scale_mode_val) in enumerate(planned_runs):
            current_run += 1

            if run_idx in completed_indices:
                suffix = _predict_run_name_suffix(
                    run_name_base,
                    method, k_val, num_bits_val, delta_scale_val,
                    tz_val, seed_val, adaptive_scale_mode_val,
                )
                existing = _find_existing_run_dir(repo_root, suffix)
                if existing is not None and _run_dir_has_valid_results(existing, args.num_rounds):
                    try:
                        cmd_stub = [
                            args.python, "-u", str(main_py),
                            "--dataset", ds, "--compression_method", method,
                            "--update_type", ut,
                        ]
                        r = _make_runseries_from_existing(
                            existing, ds, model, method, ut,
                            k_val, num_bits_val, delta_scale_val, seed_val, cmd_stub,
                        )
                        all_runs.append(r)
                        completed_rounds += args.num_rounds
                        params_str = f"-k{k_val}" if _method_uses_k(method) else ""
                        final_acc = r.accuracy[-1] if r.accuracy else 0.0
                        live.console.print(f"[blue]Cached:[/blue] {ds}-{method}{params_str}-{ut}: {final_acc:.2f}%")
                        continue
                    except Exception as e:
                        live.console.print(f"  [yellow]Cached run {run_idx} load failed, re-running: {e}[/yellow]")

            run_name = f"{_utc_stamp()}_{run_name_base}_{method}"
            if k_val is not None:
                run_name += f"_k{k_val}"
            if num_bits_val is not None:
                run_name += f"_b{num_bits_val}"
            if delta_scale_val is not None:
                run_name += f"_ds{delta_scale_val:g}"
            if adaptive_scale_mode_val != "none":
                run_name += f"_{adaptive_scale_mode_val}"
                if tz_val is not None:
                    run_name += f"_tz{tz_val:g}"
            if seed_val is not None:
                run_name += f"_seed{seed_val}"

            extra = [
                "--num_clients", str(args.num_clients),
                "--num_rounds", str(args.num_rounds),
                "--epochs", str(args.epochs),
                "--batch_size", str(args.batch_size),
                "--num_bits", str(num_bits_val),
                "--update_strategy", str(args.update_strategy),
                "--adaptive_scale_mode", adaptive_scale_mode_val,
                "--seed", str(seed_val),
            ]

            if adaptive_scale_mode_val != "none":
                extra += ["--target_zero_frac", str(tz_val)]
                extra += ["--adapt_rate", str(args.adapt_rate)]
                extra += ["--drift_lambda", str(args.drift_lambda)]

            if adaptive_scale_mode_val == "zero_frac_drift_coder":
                extra += ["--coder_aware_zero_margin", str(args.coder_aware_zero_margin)]

            if args.device:
                extra += ["--device", str(args.device)]

            if method in {
                "golomb_rice", "adaptive_golomb_rice",
                "exp_golomb", "adaptive_exp_golomb",
            }:
                extra += ["--k", str(k_val)]

            if method in {
                "leb2k", "adaptive_leb2k",
            }:
                if k_val is None or k_val == 0 or k_val == "0":
                    extra += ["--k", "1"]
                else:
                    extra += ["--k", str(k_val)]

            if method in {"adaptive_golomb_rice", "adaptive_exp_golomb"}:
                extra += ["--smoothing", str(args.smoothing)]

            if int(args.uplink_byte_budget) > 0:
                extra += ["--uplink_byte_budget", str(int(args.uplink_byte_budget))]
            if float(args.max_uplink_encode_time_ms) > 0:
                extra += ["--max_uplink_encode_time_ms", str(float(args.max_uplink_encode_time_ms))]

            if ut == "delta" and method in integer_coder_like:
                extra += ["--delta_scale", str(delta_scale_val)]
            if ut == "delta" and method in "quantization":
                extra += ["--delta_scale", str(delta_scale_val)]

            if args.collect_deltas:
                extra += ["--collect_deltas"]

            if ds.startswith("leaf:") and args.leaf_root:
                extra += ["--leaf_root", args.leaf_root]

            if ds.startswith("leaf:"):
                extra += ["--client_frac", str(args.client_frac)]

            if ds == "mnist":
                extra.extend(["--batch_size", "5"])

            if ds == "cifar10":
                extra.extend(["--epochs", "5", "--batch_size", "5"])
                if not user_explicitly_set_delta_scale:
                    extra.extend(["--delta_scale", "0.0003"])
            elif ds == "leaf:femnist":
                extra.extend([
                    "--lr", "0.004",
                    "--batch_size", "10",
                    "--num_clients", "10",
                    "--optimizer", "adam",
                    "--pool_size_frac", "0.05",
                    "--epochs", "3"
                ])
            elif ds == "leaf:shakespeare":
                extra.extend([
                    "--lr", "0.8",
                    "--batch_size", "5",
                    "--num_clients", "10",
                    "--client_pool_size", "118",
                    "--epochs", "5"
                ])
            elif ds == "leaf:sent140":
                extra.extend([
                    "--lr", "0.0003",
                    "--batch_size", "32",
                    "--num_clients", "10",
                    "--pool_size_frac", "0.2",
                    "--model", "bag_of_words_logreg",
                ])
                if not user_explicitly_set_delta_scale:
                    extra.extend(["--delta_scale", "0.001"])

            extra += args.extra_main_args

            run_label = f"{ds}-{method}-{ut}"
            command_str = (
                f"python main.py --dataset {ds} --compression_method {method} "
                f"--update_type {ut} --num_rounds {args.num_rounds} --epochs {args.epochs}"
            )

            live_state["current_run_name"] = run_label
            live_state["current_command"] = command_str
            live_state["current_round"] = 0
            live_state["current_total_rounds"] = args.num_rounds
            live_state["current_accuracy"] = 0.0
            live_state["current_uplink_rate"] = 0.0
            live_state["run_start_time"] = time.time()

            live.update(
                _build_live_display(
                    start_time=start_time,
                    total_runs=total_runs,
                    total_rounds=total_rounds,
                    completed_rounds=completed_rounds,
                    current_run_index=current_run - 1,
                    current_run_name=live_state["current_run_name"],
                    current_command=live_state["current_command"],
                    current_round=live_state["current_round"],
                    current_total_rounds=live_state["current_total_rounds"],
                    current_accuracy=live_state["current_accuracy"],
                    current_uplink_rate=live_state["current_uplink_rate"],
                    run_start_time=live_state["run_start_time"],
                )
            )
            live.refresh()

            def handle_progress(progress):
                live_state["current_round"] = progress["round"]
                live_state["current_total_rounds"] = progress["total_rounds"]
                live_state["current_accuracy"] = progress["accuracy"]
                live_state["current_uplink_rate"] = progress["uplink_rate"]

                overall_completed = completed_rounds + progress["round"]

                live.update(
                    _build_live_display(
                        start_time=start_time,
                        total_runs=total_runs,
                        total_rounds=total_rounds,
                        completed_rounds=overall_completed,
                        current_run_index=current_run - 1,
                        current_run_name=live_state["current_run_name"],
                        current_command=live_state["current_command"],
                        current_round=live_state["current_round"],
                        current_total_rounds=live_state["current_total_rounds"],
                        current_accuracy=live_state["current_accuracy"],
                        current_uplink_rate=live_state["current_uplink_rate"],
                        run_start_time=live_state["run_start_time"],
                    )
                )
                live.refresh()

            run_elapsed = 0.0
            try:
                r = run_one(
                    args.python,
                    main_py,
                    ds,
                    method,
                    ut,
                    model,
                    extra,
                    repo_root,
                    k=k_val,
                    num_bits=num_bits_val,
                    delta_scale=delta_scale_val,
                    seed=seed_val,
                    verbose=args.verbose,
                    auto_plot=args.auto_plot,
                    verbose_main=args.verbose_main,
                    run_name=run_name,
                    show_main_output=args.show_main_output,
                    on_progress=handle_progress,
                )
                all_runs.append(r)
                completed_rounds += args.num_rounds
                success = True
                completed_indices.add(run_idx)
                _save_sweep_checkpoint(out_dir, sorted(completed_indices), all_runs)
            except Exception as e:
                completed_rounds += args.num_rounds
                success = False
                live.console.print(f"\n  [ERROR] {e}")
                r = None

            run_elapsed = time.time() - live_state["run_start_time"]

            if success:
                final_acc = r.accuracy[-1] if r.accuracy else 0.0
                last_ur = None
                for v in reversed(r.uplink_rate):
                    if v is not None and v > 0:
                        last_ur = v
                        break
                params_str = f"-k{k_val}" if method in {"golomb_rice", "adaptive_golomb_rice", "exp_golomb", "adaptive_exp_golomb", "leb2k", "adaptive_leb2k"} else ""
                if last_ur:
                    live.console.print(f"[green]Passed:[/green] {ds}-{method}{params_str}-{ut}: {final_acc:.2f}% - {last_ur:.1f}% uplink - {_format_elapsed(run_elapsed)}")
                else:
                    live.console.print(f"[green]Passed:[/green] {ds}-{method}{params_str}-{ut}: {final_acc:.2f}% - {_format_elapsed(run_elapsed)}")
            else:
                params_str = f"-k{k_val}" if method in {"golomb_rice", "adaptive_golomb_rice", "exp_golomb", "adaptive_exp_golomb", "leb2k", "adaptive_leb2k"} else ""
                live.console.print(f"[red]Failed:[/red] {ds}-{method}{params_str}-{ut} - {_format_elapsed(run_elapsed)}")

            live.update(
                _build_live_display(
                    start_time=start_time,
                    total_runs=total_runs,
                    total_rounds=total_rounds,
                    completed_rounds=completed_rounds,
                    current_run_index=current_run,
                    current_run_name=live_state["current_run_name"],
                    current_command=live_state["current_command"],
                    current_round=live_state["current_total_rounds"],
                    current_total_rounds=live_state["current_total_rounds"],
                    current_accuracy=live_state["current_accuracy"],
                    current_uplink_rate=live_state["current_uplink_rate"],
                    run_start_time=0.0,
                )
            )
            live.refresh()

    elapsed = time.time() - start_time

    # Rich summary table
    table = Table(title="Sweep Results Summary", show_header=True, header_style="bold magenta")
    table.add_column("Run", style="cyan", width=45)
    table.add_column("Final Acc", style="green", justify="right", width=10)
    table.add_column("Uplink %", style="yellow", justify="right", width=10)

    for r in all_runs:
        run_name = f"{r.dataset}-{r.method}"
        if r.k:
            run_name += f"-k{r.k}"
        run_name += f"-{r.update_type}"

        acc = f"{r.accuracy[-1]:.2f}%" if r.accuracy else "N/A"
        uplink = "N/A"
        for v in reversed(r.uplink_rate):
            if v is not None and v > 0:
                uplink = f"{v:.1f}%"
                break

        table.add_row(run_name, acc, uplink)

    console.print(table)
    console.print(f"\n[bold green]Sweep completed in {_format_elapsed(elapsed)}[/bold green]")
    console.print(f"[cyan]Results saved to:[/cyan] {out_dir}")

    write_summary_csv(all_runs, out_dir / "sweep_results.csv")
    write_sweep_config(out_dir / "sweep_config.json", args, grid, all_runs)

    plot_all(all_runs, out_dir=out_dir, show=args.show_plots, legend_fields=args.legend_fields)


if __name__ == "__main__":
    main()

