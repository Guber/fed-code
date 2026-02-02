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
from typing import Any, Dict, List, Optional, Tuple
import math
from collections import defaultdict

import matplotlib.pyplot as plt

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

    # Timing (optional; depends on CSV columns)
    round_total_s: List[Optional[float]]
    uplink_encode_s: List[Optional[float]]
    uplink_decode_s: List[Optional[float]]
    downlink_encode_s: List[Optional[float]]

    # NEW: per-client/per-round codeword samples for uplink (mean bits per symbol)
    # NEW: per-client/per-round uplink codeword stats rows (from uplink_codeword_stats_round_*.json)
    uplink_codeword_rows: List[Dict[str, Any]]

    cmd: List[str]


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
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")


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
        i_round_total_s = idx(lambda c: "round_total" in c and ("sec" in c or c.endswith("_s") or "time" in c))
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
    *,
    verbose: bool = False,
) -> RunSeries:
    cmd = [
        python,
        str(main_py),
        "--dataset", dataset,
        "--compression_method", method,
        "--update_type", update_type,
    ]
    if model:
        cmd += ["--model", model]
    cmd += extra_args

    print("\n==>", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)

    if verbose:
        # Print stdout/stderr from main.py even on success (useful for debugging).
        if proc.stdout:
            print(proc.stdout.rstrip())
        if proc.stderr:
            print(proc.stderr.rstrip(), file=sys.stderr)

    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Run failed: dataset={dataset} method={method} update_type={update_type}")

    run_dir = _resolve_run_dir(cwd, proc.stdout)

    (
        rounds, acc, ur, dr, ub, db,
        round_total_s, uplink_encode_s, uplink_decode_s, downlink_encode_s
    ) = _load_round_csv(run_dir)

    cw_rows = _load_uplink_codeword_rows(run_dir)

    return RunSeries(
        dataset=dataset,
        model=model or "",
        method=method,
        update_type=update_type,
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

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset", "model", "method", "update_type",
            "run_dir",
            "final_acc", "best_acc",
            "final_uplink_rate", "final_downlink_rate",
            "final_uplink_bytes", "final_downlink_bytes",
            "mean_round_total_s",
            "mean_uplink_codeword_rows",
        ])

        for r in all_runs:
            cw_mu, _ = _codeword_rows_mean_std(r.uplink_codeword_rows)
            w.writerow([
                r.dataset,
                r.model or "default",
                r.method,
                r.update_type,
                str(r.run_dir),
                r.accuracy[-1] if r.accuracy else None,
                max(r.accuracy) if r.accuracy else None,
                last(r.uplink_rate),
                last(r.downlink_rate),
                last(r.uplink_bytes),
                last(r.downlink_bytes),
                _mean_non_none(r.round_total_s),
                cw_mu,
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
    values_getter,  # returns per-round series (List[Optional[float]])
) -> Tuple[List[str], List[float], List[float]]:
    """
    Aggregates all per-round values by method across runs, returns:
      labels, means, stds
    """
    groups: Dict[str, List[float]] = defaultdict(list)

    for r in runs:
        if r.dataset != dataset:
            continue
        vals = _finite_vals(values_getter(r))
        if vals:
            groups[r.method].extend(vals)

    labels = list(groups.keys())
    means: List[float] = []
    stds: List[float] = []
    for m in labels:
        mu, sd = _mean_std(groups[m])
        means.append(mu if mu is not None else float("nan"))
        stds.append(sd if sd is not None else 0.0)

    return labels, means, stds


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
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"[saved] {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def _codeword_boxplot_by_method(
    runs: List[RunSeries],
    *,
    dataset: str,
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

            per_method_samples[r.method].append(vf)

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


def plot_dataset_series(runs: List[RunSeries], out_dir: Path, dataset: str, show: bool = False) -> None:
    """
    Produces:

      A) One combined figure with 3 panels (stacked):
         1) accuracy per round (line)
         2) mean uplink compression rate by method (bar)
         3) mean downlink compression rate by method (bar)

      B) Separate files:
         - accuracy line
         - uplink bar
         - downlink bar
         - codeword-length boxplot (uplink) by method

      C) Time complexity bar plot (mean round_total_s) per method (separate file)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_runs = [r for r in runs if r.dataset == dataset]

    # ----------------------------
    # Separate accuracy plot (line)
    # ----------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    for r in ds_runs:
        model_part = r.model if r.model else "default"
        label = f"{r.method} | {r.update_type} | {model_part}"
        ax.plot(r.rounds, r.accuracy, label=label, linewidth=2)
    ax.set_title(f"{dataset}: Accuracy")
    ax.set_xlabel("Round")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize="small", loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    p_acc = out_dir / f"{dataset}_accuracy.png"
    plt.savefig(p_acc, dpi=160, bbox_inches="tight")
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
        values_getter=lambda r: r.uplink_rate,
    )
    _save_bar_plot(
        labels=up_labels,
        means=up_means,
        stds=up_stds,
        title=f"{dataset}: Mean uplink compression rate over rounds",
        ylabel="Uplink compression (%)",
        out_path=out_dir / f"{dataset}_uplink_rate_bar.png",
        show=show,
    )

    # ----------------------------
    # Downlink compression (bar over methods)
    # ----------------------------
    dn_labels, dn_means, dn_stds = _bar_by_method_from_round_series(
        ds_runs,
        dataset=dataset,
        values_getter=lambda r: r.downlink_rate,
    )
    _save_bar_plot(
        labels=dn_labels,
        means=dn_means,
        stds=dn_stds,
        title=f"{dataset}: Mean downlink compression rate over rounds",
        ylabel="Downlink compression (%)",
        out_path=out_dir / f"{dataset}_downlink_rate_bar.png",
        show=show,
    )

    # ----------------------------
    # Codeword length (boxplot over methods)
    # ----------------------------
    cw_labels, cw_data = _codeword_boxplot_by_method(ds_runs, dataset=dataset)
    _save_box_plot(
        labels=cw_labels,
        data=cw_data,
        title=f"{dataset}: Uplink codeword length distribution (mean bits per symbol)",
        ylabel="Mean codeword length (bits)",
        out_path=out_dir / f"{dataset}_uplink_codeword_bits_box.png",
        show=show,
    )

    # ----------------------------
    # Combined 3-panel figure:
    #   1) accuracy line
    #   2) uplink bar
    #   3) downlink bar
    # ----------------------------
    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(12, 14))

    # Panel 1: accuracy line
    ax1 = axes[0]
    for r in ds_runs:
        model_part = r.model if r.model else "default"
        label = f"{r.method} | {r.update_type} | {model_part}"
        ax1.plot(r.rounds, r.accuracy, label=label, linewidth=2)
    ax1.set_title(f"{dataset}: Accuracy over rounds")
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
    p_combo = out_dir / f"{dataset}_summary_3panel.png"
    plt.savefig(p_combo, dpi=160, bbox_inches="tight")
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
            label = r.method  # method-only for time chart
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
        p = out_dir / f"{dataset}_time_complexity.png"
        plt.savefig(p, dpi=160, bbox_inches="tight")
        print(f"[saved] {p}")
        if show:
            plt.show()
        plt.close(fig)
    else:
        print(f"[skip] {dataset}_time_complexity.png (no round_total_s data found)")


def plot_all(all_runs: List[RunSeries], out_dir: Path, show: bool = False) -> None:
    by_ds: Dict[str, List[RunSeries]] = {}
    for r in all_runs:
        by_ds.setdefault(r.dataset, []).append(r)

    for ds, runs in by_ds.items():
        plot_dataset_series(runs, out_dir=out_dir, dataset=ds, show=show)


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
        "leb128",
        "adaptive_leb128",
        "huffman",
    ])

    ap.add_argument("--update_types", nargs="+", choices=["delta", "full"], default=["delta"])

    # Common experiment args
    ap.add_argument("--num_clients", type=int, default=5)
    ap.add_argument("--num_rounds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default=None)
    ap.add_argument("--num_bits", type=int, default=8)
    ap.add_argument("--delta_scale", type=float, default=0.01)

    # Controls (defaults match what you previously used)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--smoothing", type=int, default=12)
    ap.add_argument("--update_strategy", default="dense")
    ap.add_argument("--adaptive_scale_mode", default="none")

    # Optional execution-context constraints (uplink-only)
    ap.add_argument("--uplink_byte_budget", type=int, default=0)
    ap.add_argument("--max_uplink_encode_time_ms", type=float, default=0.0)

    ap.add_argument("--collect_deltas", action="store_true")
    ap.add_argument("--extra_main_args", nargs=argparse.REMAINDER, default=[])
    ap.add_argument("--show_plots", action="store_true")

    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    main_py = (repo_root / args.main).resolve()

    stamp = _utc_stamp()
    out_dir = (RESULTS_ROOT / stamp).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    models = args.models or [None]
    all_runs: List[RunSeries] = []

    grid = {
        "datasets": args.datasets,
        "models": models,
        "methods": args.methods,
        "update_types": args.update_types,
    }

    integer_coder_like = {
        "elias_gamma", "elias_delta",
        "leb128", "adaptive_leb128",
        "huffman",
        "golomb_rice", "adaptive_golomb_rice",
        "exp_golomb", "adaptive_exp_golomb",
    }

    for ds in args.datasets:
        for model in models:
            for method in args.methods:
                for ut in args.update_types:
                    extra = [
                        "--num_clients", str(args.num_clients),
                        "--num_rounds", str(args.num_rounds),
                        "--epochs", str(args.epochs),
                        "--batch_size", str(args.batch_size),
                        "--num_bits", str(args.num_bits),
                        "--update_strategy", str(args.update_strategy),
                        "--adaptive_scale_mode", str(args.adaptive_scale_mode),
                    ]

                    if args.device:
                        extra += ["--device", str(args.device)]

                    if method in {
                        "golomb_rice", "adaptive_golomb_rice",
                        "exp_golomb", "adaptive_exp_golomb",
                        "leb128", "adaptive_leb128",
                    }:
                        extra += ["--k", str(args.k)]

                    if method in {"adaptive_golomb_rice", "adaptive_exp_golomb"}:
                        extra += ["--smoothing", str(args.smoothing)]

                    # constraints only if enabled
                    if int(args.uplink_byte_budget) > 0:
                        extra += ["--uplink_byte_budget", str(int(args.uplink_byte_budget))]
                    if float(args.max_uplink_encode_time_ms) > 0:
                        extra += ["--max_uplink_encode_time_ms", str(float(args.max_uplink_encode_time_ms))]

                    if ut == "delta" and method in integer_coder_like:
                        extra += ["--delta_scale", str(args.delta_scale)]

                    if args.collect_deltas and ut == "delta":
                        extra += ["--collect_deltas"]

                    extra += args.extra_main_args

                    r = run_one(
                        args.python,
                        main_py,
                        ds,
                        method,
                        ut,
                        model,
                        extra,
                        repo_root,
                        verbose=args.verbose,
                    )
                    all_runs.append(r)

    write_summary_csv(all_runs, out_dir / "sweep_results.csv")
    write_sweep_config(out_dir / "sweep_config.json", args, grid, all_runs)

    plot_all(all_runs, out_dir=out_dir, show=args.show_plots)


if __name__ == "__main__":
    main()

