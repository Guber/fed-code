# analyze_delta_distribution.py
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt

# Ensure repo root is on PYTHONPATH (before importing local packages)
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Standardized output location:
#   <repo-root>/results/analyze_delta_distribution/YYYY-MM-DD_HH-MM-SS/
from datetime import datetime, timezone

RESULTS_ROOT = REPO_ROOT / "results" / "analyze_delta_distribution"

from fl_compression.coders.exp_golomb import exp_golomb_codeword_bits
from fl_compression.coders.varint import varint_codeword_bits
from fl_compression.mappings import zigzag_encode


# -----------------------------
# Theory length helpers
# -----------------------------

def _gamma_bits_theory(x: int) -> int:
    # Elias gamma for x>=1: 2*floor(log2(x)) + 1
    if x <= 0:
        raise ValueError("gamma expects x>=1")
    return 2 * (x.bit_length() - 1) + 1


def _delta_bits_theory(x: int) -> int:
    # Elias delta: gamma(bit_length(x)) + (bit_length(x)-1)
    if x <= 0:
        raise ValueError("delta expects x>=1")
    n = x.bit_length()
    return _gamma_bits_theory(n) + (n - 1)


def _rice_bits_theory(u: int, k: int) -> int:
    # Golomb-Rice: unary(q) => q ones + 0 => q+1 bits, + k remainder bits
    if u < 0:
        raise ValueError("Rice expects u>=0")
    if k < 0:
        raise ValueError("k>=0")
    q = u >> k
    return (q + 1) + k


# -----------------------------
# Files / artifacts
# -----------------------------

def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _safe_filename_part(value: object) -> str:
    """Return a filesystem-friendly filename component for dataset/run labels."""
    text = str(value)
    # Windows does not allow these characters in filenames. Also keeps outputs
    # consistent for dataset names like "leaf:femnist".
    for ch in '<>:"/\\|?*':
        text = text.replace(ch, '_')
    return text


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")


@dataclass(frozen=True)
class DeltaArtifact:
    run_dir: Path
    artifact_dir: Path
    meta: Dict
    u: np.ndarray
    x: Optional[np.ndarray]


def _find_delta_artifacts(runs_dir: Path, *, subdir: str = "delta_samples") -> List[DeltaArtifact]:
    """
    Searches for:
      runs/*/<subdir>/meta.json
      runs/*/<subdir>/u_samples.npz (or u_samples.npy)
      optional x_samples.npz (or x_samples.npy)

    Returns list of DeltaArtifact objects.
    """
    out: List[DeltaArtifact] = []
    if not runs_dir.exists():
        return out

    for run in sorted(runs_dir.iterdir()):
        if not run.is_dir():
            continue

        art = run / subdir
        meta_path = art / "meta.json"
        if not meta_path.exists():
            continue

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        # Load u
        u = None
        u_npz = art / "u_samples.npz"
        u_npy = art / "u_samples.npy"
        if u_npz.exists():
            try:
                with np.load(u_npz) as z:
                    u = z["u"]
            except Exception:
                u = None
        elif u_npy.exists():
            try:
                u = np.load(u_npy)
            except Exception:
                u = None

        if u is None:
            continue

        # Load x (optional)
        x = None
        x_npz = art / "x_samples.npz"
        x_npy = art / "x_samples.npy"
        if x_npz.exists():
            try:
                with np.load(x_npz) as z:
                    x = z["x"]
            except Exception:
                x = None
        elif x_npy.exists():
            try:
                x = np.load(x_npy)
            except Exception:
                x = None

        out.append(
            DeltaArtifact(
                run_dir=run,
                artifact_dir=art,
                meta=meta,
                u=np.asarray(u),
                x=None if x is None else np.asarray(x),
            )
        )

    return out


def _filter_artifacts(
    arts: List[DeltaArtifact],
    datasets: Sequence[str],
    delta_scale: Optional[float],
    *,
    num_bits: Optional[int] = None,
    run_name_contains: Optional[str] = None,
    run_from: Optional[str] = None,
    run_to: Optional[str] = None,
) -> List[DeltaArtifact]:
    ds_set = {d.lower() for d in datasets}
    out: List[DeltaArtifact] = []

    for a in arts:
        m = a.meta or {}
        ds = str(m.get("dataset", "")).lower()
        ut = str(m.get("update_type", "")).lower()
        if ds not in ds_set:
            continue
        if ut and ut != "delta":
            continue

        if num_bits is not None:
            try:
                nb = int(m.get("num_bits", -1))
            except Exception:
                nb = -1
            if nb != int(num_bits):
                continue

        if delta_scale is not None:
            # NOTE: older runs may store "delta_scale_used_last" instead of "delta_scale"
            ds_meta = m.get("delta_scale", None)
            if ds_meta is None:
                ds_meta = m.get("delta_scale_used_last", None)

            try:
                ds_meta_f = float(ds_meta)
            except Exception:
                ds_meta_f = None

            if ds_meta_f is None or abs(ds_meta_f - float(delta_scale)) > 1e-12:
                continue

        # --- Run name / timestamp filtering ---
        run_name = a.run_dir.name

        if run_name_contains is not None:
            if run_name_contains.lower() not in run_name.lower():
                continue

        # Extract timestamp prefix (first 19 chars: YYYY-MM-DD_HH-MM-SS)
        ts = run_name[:19] if len(run_name) >= 19 else run_name

        if run_from is not None:
            if ts < run_from:
                continue

        if run_to is not None:
            # Pad to 19 chars so e.g. "2026-05-06" compares as "2026-05-06_00-00-00"
            to_ts = run_to if len(run_to) >= 19 else run_to.ljust(19, "0")[:19]
            if ts > to_ts:
                continue

        out.append(a)

    return out


def _concat_samples(
    arts: List[DeltaArtifact],
    *,
    max_u: Optional[int] = None,
    max_x: Optional[int] = None,
    seed: int = 0,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
    """
    Concatenate u/x across multiple runs for one dataset.
    Optionally subsample to max_u/max_x for speed.
    Returns (u_all, x_all, merged_meta)
    """
    rng = np.random.default_rng(int(seed))

    u_list = [np.asarray(a.u).astype(np.int64, copy=False).reshape(-1) for a in arts]
    u_all = np.concatenate(u_list, axis=0) if u_list else np.zeros((0,), dtype=np.int64)

    x_list = [np.asarray(a.x).astype(np.float64, copy=False).reshape(-1) for a in arts if a.x is not None]
    x_all = np.concatenate(x_list, axis=0) if x_list else None

    if max_u is not None and u_all.size > int(max_u):
        idx = rng.choice(u_all.size, size=int(max_u), replace=False)
        u_all = u_all[idx]

    if x_all is not None and (max_x is not None) and x_all.size > int(max_x):
        idx = rng.choice(x_all.size, size=int(max_x), replace=False)
        x_all = x_all[idx]

    merged_meta: Dict = {}
    for a in arts:
        merged_meta.update(a.meta or {})
    return u_all, x_all, merged_meta


# -----------------------------
# Stats: PMF, entropy, fitting
# -----------------------------

def _pmf_from_u(u: np.ndarray, *, u_max: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (pmf, bins_u), where bins_u are integer bin indices 0..u_max plus overflow bin u_max+1.
    Any u > u_max is counted into overflow bin (u_max+1).
    """
    u = np.asarray(u).astype(np.int64, copy=False).reshape(-1)
    bins = np.arange(0, int(u_max) + 2, dtype=np.int64)  # 0..u_max+1

    if u.size == 0:
        pmf = np.zeros((bins.size,), dtype=np.float64)
        return pmf, bins

    clipped = np.where(u > int(u_max), int(u_max) + 1, u)
    counts = np.bincount(clipped, minlength=bins.size).astype(np.float64, copy=False)
    pmf = counts / max(1.0, float(counts.sum()))
    return pmf, bins


def _shannon_entropy_bits(pmf: np.ndarray) -> float:
    pmf = np.asarray(pmf, dtype=np.float64)
    p = pmf[pmf > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log2(p)).sum())


def _conditional_entropy_nonzero_bits(pmf: np.ndarray) -> float:
    """
    H(U | U != 0) computed from PMF that includes u=0.
    If P(U!=0)=0, returns 0.
    """
    pmf = np.asarray(pmf, dtype=np.float64).reshape(-1)
    if pmf.size == 0:
        return 0.0
    p0 = float(pmf[0]) if pmf.size > 0 else 0.0
    p_nz = 1.0 - p0
    if p_nz <= 0:
        return 0.0
    pmf_nz = pmf.copy()
    pmf_nz[0] = 0.0
    pmf_nz = pmf_nz / p_nz
    return _shannon_entropy_bits(pmf_nz)


def _fit_laplace_b(x: np.ndarray) -> float:
    """Laplace(0,b) MLE: b = mean(|x|)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 1e-3
    return float(np.mean(np.abs(x)))


def _fit_gaussian_sigma(x: np.ndarray) -> float:
    """Gaussian N(0, sigma^2) MLE: sigma = std(x)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 1e-3
    sigma = float(np.std(x))
    return sigma if sigma > 0 else 1e-12


def _quantize_to_signed_int(x: np.ndarray, *, delta_scale: float, width_bits: int) -> np.ndarray:
    """
    Quantize float deltas to signed integer q with fixed signed width:
      q = clip(round(x / delta_scale), [-(2^(w-1)), 2^(w-1)-1])
    """
    if delta_scale <= 0:
        raise ValueError("delta_scale must be > 0")

    min_q = -(1 << (int(width_bits) - 1))
    max_q = (1 << (int(width_bits) - 1)) - 1

    q = np.round(np.asarray(x, dtype=np.float64) / float(delta_scale))
    q = np.clip(q, min_q, max_q).astype(np.int64, copy=False)
    return q


def _signed_to_u_zigzag(q: np.ndarray, *, width_bits: int) -> np.ndarray:
    q = np.asarray(q, dtype=np.int64).reshape(-1)
    return np.asarray([zigzag_encode(int(v), int(width_bits)) for v in q.tolist()], dtype=np.int64)


def _laplace_u_samples(
    *,
    b: float,
    n: int,
    delta_scale: float,
    width_bits: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    x = rng.laplace(loc=0.0, scale=float(max(b, 1e-12)), size=int(n))
    q = _quantize_to_signed_int(x, delta_scale=float(delta_scale), width_bits=int(width_bits))
    return _signed_to_u_zigzag(q, width_bits=int(width_bits))


def _gaussian_u_samples(
    *,
    sigma: float,
    n: int,
    delta_scale: float,
    width_bits: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    x = rng.normal(loc=0.0, scale=float(max(sigma, 1e-12)), size=int(n))
    q = _quantize_to_signed_int(x, delta_scale=float(delta_scale), width_bits=int(width_bits))
    return _signed_to_u_zigzag(q, width_bits=int(width_bits))


def _zero_inflated_laplace_u_samples(
    *,
    pi0: float,
    b: float,
    n: int,
    delta_scale: float,
    width_bits: int,
    seed: int,
) -> np.ndarray:
    """
    Zero-inflated Laplace: with prob pi0 emit q=0, else emit Laplace(0,b) sample.
    Then quantize + zigzag.
    This matches the empirical "spike at zero + Laplace tails" story better than pure Laplace.
    """
    rng = np.random.default_rng(int(seed))
    pi0 = float(np.clip(pi0, 0.0, 1.0))
    mask_zero = rng.random(int(n)) < pi0
    x = rng.laplace(loc=0.0, scale=float(max(b, 1e-12)), size=int(n))
    x = np.asarray(x, dtype=np.float64)
    x[mask_zero] = 0.0
    q = _quantize_to_signed_int(x, delta_scale=float(delta_scale), width_bits=int(width_bits))
    return _signed_to_u_zigzag(q, width_bits=int(width_bits))


# -----------------------------
# Expected bits (symbol model)
# -----------------------------

CoderLenFn = Callable[[int], int]


def _expected_bits_from_pmf(pmf: np.ndarray, bins_u: np.ndarray, length_fn: CoderLenFn) -> float:
    pmf = np.asarray(pmf, dtype=np.float64)
    bins_u = np.asarray(bins_u, dtype=np.int64)
    if pmf.size != bins_u.size:
        raise ValueError("pmf and bins_u must have the same length")

    total = 0.0
    for p, u in zip(pmf.tolist(), bins_u.tolist()):
        if p <= 0:
            continue
        total += float(p) * float(length_fn(int(u)))
    return float(total)


def _coder_specs(
    *,
    eg_ks: Sequence[int],
    rice_ks: Sequence[int],
    varint_payloads: Sequence[int],
) -> List[Tuple[str, str, CoderLenFn]]:
    specs: List[Tuple[str, str, CoderLenFn]] = []

    for k in eg_ks:
        k_i = int(k)

        def _make_eg(k_local: int) -> CoderLenFn:
            return lambda u: int(exp_golomb_codeword_bits(int(u), int(k_local)))

        specs.append(("exp_golomb", f"k={k_i}", _make_eg(k_i)))

    for k in rice_ks:
        k_i = int(k)

        def _make_rice(k_local: int) -> CoderLenFn:
            return lambda u: int(_rice_bits_theory(int(u), int(k_local)))

        specs.append(("golomb_rice", f"k={k_i}", _make_rice(k_i)))

    specs.append(("elias_gamma", "-", lambda u: int(_gamma_bits_theory(int(u) + 1))))
    specs.append(("elias_delta", "-", lambda u: int(_delta_bits_theory(int(u) + 1))))

    for p in varint_payloads:
        p_i = int(p)
        byte_aligned = (p_i == 7)

        def _make_varint(p_local: int, byte_aligned_local: bool) -> CoderLenFn:
            return lambda u: int(varint_codeword_bits(int(u), int(p_local), bool(byte_aligned_local)))

        specs.append(("leb2k", f"p={p_i}", _make_varint(p_i, byte_aligned)))

    return specs


# -----------------------------
# Plotting
# -----------------------------

def _plot_pmf_overlay(
    *,
    out_path: Path,
    dataset: str,
    pmf_emp: np.ndarray,
    pmf_lap: np.ndarray,
    pmf_gau: Optional[np.ndarray],
    pmf_zil: Optional[np.ndarray],
    bins_u: np.ndarray,
    u_max: int,
    title_extra: str,
    skip_u0: bool,
    xlim: Optional[int],
) -> None:
    """
    Plot PMF curves on a log y-axis without drawing fake epsilon floors.

    Previous version used np.maximum(pmf, 1e-15), which made every zero-probability
    bin appear as an artificial horizontal line near 1e-15. That is visually ugly
    and misleading. This version masks zero bins and only plots actual positive
    probability mass.
    """
    bins_u = np.asarray(bins_u, dtype=np.int64)

    start_idx = 1 if skip_u0 else 0
    end_idx = bins_u.size
    if xlim is not None:
        xlim_i = int(xlim)
        end_idx = min(end_idx, xlim_i + 1)
        if end_idx <= start_idx:
            end_idx = start_idx + 1

    x = bins_u[start_idx:end_idx]

    # For 1e6 samples, the smallest real nonzero probability is 1e-6.
    # Keeping the lower bound here removes the useless empty region below 1e-6.
    y_floor = 1e-6
    y_top = 1.05

    plt.figure(figsize=(10, 6))

    def _plot_positive(y_full: np.ndarray, label: str) -> None:
        y = np.asarray(y_full[start_idx:end_idx], dtype=np.float64)
        mask = np.isfinite(y) & (y > 0.0)
        if not np.any(mask):
            return

        # Markers help in tail plots, but make the full 0..u_max plot too busy.
        if xlim is None:
            plt.plot(x[mask], y[mask], linewidth=1.4, label=label)
        else:
            plt.plot(x[mask], y[mask], marker=".", markersize=4, linewidth=1.3, label=label)

    _plot_positive(pmf_emp, "empirical")
    _plot_positive(pmf_lap, "laplace")
    if pmf_gau is not None:
        _plot_positive(pmf_gau, "gaussian")
    if pmf_zil is not None:
        _plot_positive(pmf_zil, "zero-inflated laplace")

    plt.yscale("log")
    plt.ylim(bottom=y_floor, top=y_top)

    if xlim is not None:
        plt.xlim(left=start_idx, right=int(xlim))

    xlabel = f"u (0..{u_max} + overflow)"
    if skip_u0:
        xlabel += " (excluding u=0)"
    plt.xlabel(xlabel)
    plt.ylabel("PMF = P(U = u) (log scale)")

    title = f"Quantized delta PMF (u) | {dataset} | {title_extra}"
    if xlim is not None:
        title += f" | xlim={int(xlim)}"
    plt.title(title)

    plt.grid(True, which="both", axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_x_hist_with_fits(
    *,
    out_path: Path,
    dataset: str,
    x_emp: np.ndarray,
    b: float,
    sigma: float,
    title_extra: str,
    bins: int = 200,
    clip_sigma: float = 8.0,
) -> None:
    x_emp = np.asarray(x_emp, dtype=np.float64).reshape(-1)
    if x_emp.size == 0:
        return

    s = float(max(np.std(x_emp), 1e-12))
    lo = -clip_sigma * s
    hi = clip_sigma * s
    x_clip = np.clip(x_emp, lo, hi)

    plt.figure()
    plt.hist(x_clip, bins=int(bins), density=True, alpha=0.6, label="empirical (clipped)")

    xs = np.linspace(lo, hi, 2000)

    b_eff = float(max(b, 1e-12))
    lap_pdf = (1.0 / (2.0 * b_eff)) * np.exp(-np.abs(xs) / b_eff)
    plt.plot(xs, lap_pdf, label=f"laplace fit (b={b_eff:.4g})")

    sig_eff = float(max(sigma, 1e-12))
    gau_pdf = (1.0 / (sig_eff * math.sqrt(2.0 * math.pi))) * np.exp(-(xs * xs) / (2.0 * sig_eff * sig_eff))
    plt.plot(xs, gau_pdf, label=f"gaussian fit (σ={sig_eff:.4g})")

    plt.xlabel("float delta x")
    plt.ylabel("density")
    plt.title(f"Delta histogram with fitted PDFs | {dataset} | {title_extra}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _plot_expected_bits_bars(
    *,
    out_path: Path,
    dataset: str,
    rows: List[Dict[str, object]],
    title_extra: str,
    dists: Sequence[str],
) -> None:
    key_order: List[Tuple[str, str]] = []
    values: Dict[str, List[float]] = {d: [] for d in dists}
    labels: List[str] = []

    seen = set()
    for r in rows:
        k = (str(r["coder"]), str(r["param"]))
        if k not in seen:
            seen.add(k)
            key_order.append(k)

    for coder, param in key_order:
        labels.append(f"{coder}\n{param}")
        for dist in dists:
            match = next(
                (rr for rr in rows if str(rr["coder"]) == coder and str(rr["param"]) == param and str(rr["dist"]) == dist),
                None,
            )
            values[dist].append(float(match["expected_bits"]) if match is not None else float("nan"))

    x = np.arange(len(labels))
    width = 0.8 / max(1, len(dists))

    plt.figure(figsize=(max(12, len(labels) * 0.95), 5.8))
    for i, dist in enumerate(dists):
        offset = (i - (len(dists) - 1) / 2.0) * width
        plt.bar(x + offset, values[dist], width=width, label=dist)

    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel("expected bits / symbol")
    plt.grid(True, axis="y", alpha=0.25)
    plt.title(f"Expected code length under PMFs | {dataset} | {title_extra}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


# -----------------------------
# CSV/JSON exports
# -----------------------------

def _write_expected_bits_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = [
        "dataset",
        "coder",
        "param",
        "dist",
        "expected_bits",
        "entropy_bits",
        "gap_bits",
        "efficiency",
        "p0",
        "H_nonzero",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


# -----------------------------
# CLI
# -----------------------------

def _parse_int_list(s: str) -> List[int]:
    s = (s or "").strip()
    if not s:
        return []
    out: List[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Analyze collected FL delta samples: empirical u-PMF, Laplace/Gaussian/ZIL fits, entropy, and expected coder bits."
    )

    ap.add_argument("--runs_dir", type=str, default="../results/runs", help="Runs directory (default: ../results/runs)")
    # NOTE: --out_dir removed in favor of standardized results path
    ap.add_argument("--subdir", type=str, default="delta_samples", help="Delta artifact subdirectory name (default: delta_samples)")

    ap.add_argument("--datasets", nargs="+", default=["mnist", "cifar10"], help="Datasets to include (default: mnist cifar10)")
    ap.add_argument("--delta_scale", type=float, default=None, help="Filter by delta_scale (exact match). If omitted, uses meta per dataset.")
    ap.add_argument("--num_bits", type=int, default=None, help="Filter by quantization bit width (e.g. 8 or 16).")
    ap.add_argument("--seed", type=int, default=0, help="Seed (default: 0)")

    ap.add_argument("--max_u_samples", type=int, default=1_000_000, help="Max u samples to use (default: 1e6)")
    ap.add_argument("--max_x_samples", type=int, default=200_000, help="Max x samples to use (default: 2e5)")
    ap.add_argument("--u_max", type=int, default=2047, help="Max u bin before overflow bucket (default: 2047)")

    ap.add_argument("--laplace_n", type=int, default=1_000_000, help="Synthetic Laplace u sample count (default: 1e6)")
    ap.add_argument("--gaussian_n", type=int, default=1_000_000, help="Synthetic Gaussian u sample count (default: 1e6)")
    ap.add_argument("--zil_n", type=int, default=1_000_000, help="Synthetic zero-inflated Laplace u sample count (default: 1e6)")
    ap.add_argument("--disable_zil", action="store_true", help="Disable zero-inflated Laplace (ZIL) baseline.")

    ap.add_argument("--eg_ks", type=str, default="0,2,8", help="Exp-Golomb k list (comma-separated) (default: 0,2,8)")
    ap.add_argument("--rice_ks", type=str, default="0,2,8", help="Golomb-Rice k list (comma-separated) (default: 0,2,8)")
    ap.add_argument("--varint_payloads", type=str, default="5,6,7", help="Varint payload bits list (comma-separated) (default: 5,6,7)")

    ap.add_argument("--no_x_hist", action="store_true", help="Disable float-x histogram + fit plot.")
    ap.add_argument("--tail_xlim", type=int, default=64, help="Tail zoom x-limit for u-PMF (default: 64).")
    ap.add_argument("--no_tail_plots", action="store_true", help="Disable tail zoom u-PMF plots.")

    ap.add_argument("--run_name_contains", type=str, default=None, help="Only include runs whose directory name contains this substring.")
    ap.add_argument("--run_from", type=str, default=None, help="Only include runs with timestamp >= this (YYYY-MM-DD_HH-MM-SS or YYYY-MM-DD).")
    ap.add_argument("--run_to", type=str, default=None, help="Only include runs with timestamp <= this (YYYY-MM-DD_HH-MM-SS or YYYY-MM-DD).")

    return ap


def main() -> None:
    args = build_parser().parse_args()

    stamp = _utc_stamp()
    out_dir = RESULTS_ROOT / stamp
    _safe_mkdir(out_dir)

    runs_dir = Path(args.runs_dir).resolve()

    all_arts = _find_delta_artifacts(runs_dir, subdir=str(args.subdir))
    if not all_arts:
        raise SystemExit(f"No delta artifacts found under {runs_dir}. Did you run with --collect_deltas?")

    arts = _filter_artifacts(
        all_arts,
        datasets=args.datasets,
        delta_scale=args.delta_scale,
        num_bits=args.num_bits,
        run_name_contains=args.run_name_contains,
        run_from=args.run_from,
        run_to=args.run_to,
    )
    if not arts:
        raise SystemExit("No matching delta artifacts after filtering (dataset/delta_scale).")

    by_ds: Dict[str, List[DeltaArtifact]] = {}
    for a in arts:
        ds = str(a.meta.get("dataset", "unknown")).lower()
        by_ds.setdefault(ds, []).append(a)

    eg_ks = _parse_int_list(args.eg_ks)
    rice_ks = _parse_int_list(args.rice_ks)
    varint_payloads = _parse_int_list(args.varint_payloads)
    coders = _coder_specs(eg_ks=eg_ks, rice_ks=rice_ks, varint_payloads=varint_payloads)

    expected_bits_rows: List[Dict[str, object]] = []
    entropy_summary_rows: List[Dict[str, object]] = []

    for ds, ds_arts in by_ds.items():
        ds_file = _safe_filename_part(ds)

        u_emp, x_emp, meta = _concat_samples(
            ds_arts,
            max_u=int(args.max_u_samples) if args.max_u_samples else None,
            max_x=int(args.max_x_samples) if args.max_x_samples else None,
            seed=int(args.seed),
        )

        if u_emp.size == 0:
            print(f"[skip] dataset={ds}: no u samples")
            continue

        # Determine delta_scale + width_bits for synthesis
        delta_scale = args.delta_scale
        if delta_scale is None:
            ds_meta = meta.get("delta_scale", None)
            if ds_meta is None:
                ds_meta = meta.get("delta_scale_used_last", None)
            try:
                delta_scale = float(ds_meta if ds_meta is not None else 0.01)
            except Exception:
                delta_scale = 0.01

        try:
            width_bits = int(meta.get("num_bits", 8))
        except Exception:
            width_bits = 8

        # Empirical PMF
        pmf_emp, bins_u = _pmf_from_u(u_emp, u_max=int(args.u_max))

        # Empirical zero fraction and conditional entropy
        p0_emp = float(pmf_emp[0]) if pmf_emp.size > 0 else 0.0
        h_emp = _shannon_entropy_bits(pmf_emp)
        h_emp_nz = _conditional_entropy_nonzero_bits(pmf_emp)

        # Fit params
        if x_emp is None or x_emp.size == 0:
            b = 1e-3
            sigma = 1e-3
            title_extra = f"delta_scale={delta_scale:g} | (no x_samples; fits fallback)"
        else:
            b = _fit_laplace_b(x_emp)
            sigma = _fit_gaussian_sigma(x_emp)
            title_extra = f"delta_scale={delta_scale:g} | b={b:.4g} | sigma={sigma:.4g}"

        # Synthetic PMFs
        u_lap = _laplace_u_samples(
            b=b,
            n=int(args.laplace_n),
            delta_scale=float(delta_scale),
            width_bits=int(width_bits),
            seed=int(args.seed) + 1337,
        )
        pmf_lap, _ = _pmf_from_u(u_lap, u_max=int(args.u_max))
        h_lap = _shannon_entropy_bits(pmf_lap)
        h_lap_nz = _conditional_entropy_nonzero_bits(pmf_lap)
        p0_lap = float(pmf_lap[0])

        u_gau = _gaussian_u_samples(
            sigma=sigma,
            n=int(args.gaussian_n),
            delta_scale=float(delta_scale),
            width_bits=int(width_bits),
            seed=int(args.seed) + 7331,
        )
        pmf_gau, _ = _pmf_from_u(u_gau, u_max=int(args.u_max))
        h_gau = _shannon_entropy_bits(pmf_gau)
        h_gau_nz = _conditional_entropy_nonzero_bits(pmf_gau)
        p0_gau = float(pmf_gau[0])

        pmf_zil = None
        h_zil = None
        h_zil_nz = None
        p0_zil = None
        if not args.disable_zil:
            u_zil = _zero_inflated_laplace_u_samples(
                pi0=p0_emp,
                b=b,
                n=int(args.zil_n),
                delta_scale=float(delta_scale),
                width_bits=int(width_bits),
                seed=int(args.seed) + 4242,
            )
            pmf_zil, _ = _pmf_from_u(u_zil, u_max=int(args.u_max))
            h_zil = _shannon_entropy_bits(pmf_zil)
            h_zil_nz = _conditional_entropy_nonzero_bits(pmf_zil)
            p0_zil = float(pmf_zil[0])

        # --- Plots ---
        pmf_path = out_dir / f"u_pmf_empirical_vs_laplace_gauss_{ds_file}.png"
        _plot_pmf_overlay(
            out_path=pmf_path,
            dataset=ds,
            pmf_emp=pmf_emp,
            pmf_lap=pmf_lap,
            pmf_gau=pmf_gau,
            pmf_zil=pmf_zil,
            bins_u=bins_u,
            u_max=int(args.u_max),
            title_extra=title_extra,
            skip_u0=False,
            xlim=None,
        )
        print(f"[saved] {pmf_path}")

        if not args.no_tail_plots:
            tail_xlim = int(args.tail_xlim)

            pmf_tail = out_dir / f"u_pmf_tail_u0to{tail_xlim}_{ds_file}.png"
            _plot_pmf_overlay(
                out_path=pmf_tail,
                dataset=ds,
                pmf_emp=pmf_emp,
                pmf_lap=pmf_lap,
                pmf_gau=pmf_gau,
                pmf_zil=pmf_zil,
                bins_u=bins_u,
                u_max=int(args.u_max),
                title_extra=title_extra,
                skip_u0=False,
                xlim=tail_xlim,
            )
            print(f"[saved] {pmf_tail}")

            pmf_tail_nz = out_dir / f"u_pmf_tail_no_u0_u1to{tail_xlim}_{ds_file}.png"
            _plot_pmf_overlay(
                out_path=pmf_tail_nz,
                dataset=ds,
                pmf_emp=pmf_emp,
                pmf_lap=pmf_lap,
                pmf_gau=pmf_gau,
                pmf_zil=pmf_zil,
                bins_u=bins_u,
                u_max=int(args.u_max),
                title_extra=title_extra,
                skip_u0=True,
                xlim=tail_xlim,
            )
            print(f"[saved] {pmf_tail_nz}")

        if (not args.no_x_hist) and (x_emp is not None) and (x_emp.size > 0):
            xhist_path = out_dir / f"x_hist_fit_{ds_file}.png"
            _plot_x_hist_with_fits(
                out_path=xhist_path,
                dataset=ds,
                x_emp=x_emp,
                b=b,
                sigma=sigma,
                title_extra=f"delta_scale={delta_scale:g}",
            )
            print(f"[saved] {xhist_path}")

        rows_ds: List[Dict[str, object]] = []

        dist_map: Dict[str, Tuple[np.ndarray, float, float, float]] = {
            "empirical": (pmf_emp, h_emp, p0_emp, h_emp_nz),
            "laplace": (pmf_lap, h_lap, p0_lap, h_lap_nz),
            "gaussian": (pmf_gau, h_gau, p0_gau, h_gau_nz),
        }
        if pmf_zil is not None and h_zil is not None and p0_zil is not None and h_zil_nz is not None:
            dist_map["zil"] = (pmf_zil, h_zil, p0_zil, h_zil_nz)

        for coder_name, param_str, length_fn in coders:
            for dist_name, (pmf_d, h_d, p0_d, h_nz_d) in dist_map.items():
                eb = _expected_bits_from_pmf(pmf_d, bins_u, length_fn)
                gap = float(eb - h_d)
                eff = float(h_d / eb) if eb > 0 else 0.0
                rows_ds.append(
                    {
                        "dataset": ds,
                        "coder": coder_name,
                        "param": param_str,
                        "dist": dist_name,
                        "expected_bits": float(eb),
                        "entropy_bits": float(h_d),
                        "gap_bits": float(gap),
                        "efficiency": float(eff),
                        "p0": float(p0_d),
                        "H_nonzero": float(h_nz_d),
                    }
                )

        expected_bits_rows.extend(rows_ds)

        bits_plot_path = out_dir / f"expected_bits_{ds_file}.png"
        dists_for_plot = ["empirical", "laplace", "gaussian"] + (["zil"] if "zil" in dist_map else [])
        _plot_expected_bits_bars(
            out_path=bits_plot_path,
            dataset=ds,
            rows=rows_ds,
            title_extra=title_extra,
            dists=dists_for_plot,
        )
        print(f"[saved] {bits_plot_path}")

        zf = float(np.mean((u_emp.reshape(-1) == 0).astype(np.float64)))
        summary_row: Dict[str, object] = {
            "dataset": ds,
            "num_u_samples": int(u_emp.size),
            "num_x_samples": int(0 if (x_emp is None) else x_emp.size),
            "delta_scale": float(delta_scale),
            "num_bits": int(width_bits),
            "u_zero_frac": float(zf),
            "laplace_b": float(b),
            "gaussian_sigma": float(sigma),
            "H_emp_u": float(h_emp),
            "H_emp_u_nonzero": float(h_emp_nz),
            "H_laplace_u": float(h_lap),
            "H_laplace_u_nonzero": float(h_lap_nz),
            "H_gaussian_u": float(h_gau),
            "H_gaussian_u_nonzero": float(h_gau_nz),
        }
        if "zil" in dist_map and h_zil is not None and h_zil_nz is not None:
            summary_row["H_zil_u"] = float(h_zil)
            summary_row["H_zil_u_nonzero"] = float(h_zil_nz)
        entropy_summary_rows.append(summary_row)

    csv_path = out_dir / "expected_bits.csv"
    _write_expected_bits_csv(csv_path, expected_bits_rows)
    print(f"[saved] {csv_path}")

    json_path = out_dir / "expected_bits.json"
    _write_json(json_path, expected_bits_rows)
    print(f"[saved] {json_path}")

    summary_csv = out_dir / "dataset_entropy_summary.csv"
    if entropy_summary_rows:
        cols: List[str] = []
        for r in entropy_summary_rows:
            for k in r.keys():
                if k not in cols:
                    cols.append(k)

        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in entropy_summary_rows:
                w.writerow({k: r.get(k, "") for k in cols})
        print(f"[saved] {summary_csv}")

        summary_json = out_dir / "dataset_entropy_summary.json"
        _write_json(summary_json, entropy_summary_rows)
        print(f"[saved] {summary_json}")

    # Save run config for reproducibility
    run_cfg = {
        "timestamp_utc": stamp,
        "runs_dir": str(runs_dir),
        "subdir": str(args.subdir),
        "datasets": list(args.datasets),
        "delta_scale_filter": args.delta_scale,
        "seed": int(args.seed),
        "max_u_samples": int(args.max_u_samples),
        "max_x_samples": int(args.max_x_samples),
        "u_max": int(args.u_max),
        "laplace_n": int(args.laplace_n),
        "gaussian_n": int(args.gaussian_n),
        "zil_n": int(args.zil_n),
        "disable_zil": bool(args.disable_zil),
        "eg_ks": args.eg_ks,
        "rice_ks": args.rice_ks,
        "varint_payloads": args.varint_payloads,
        "no_x_hist": bool(args.no_x_hist),
        "tail_xlim": int(args.tail_xlim),
        "no_tail_plots": bool(args.no_tail_plots),
        "out_dir": str(out_dir),
    }
    _write_json(out_dir / "run_config.json", run_cfg)
    print(f"[saved] {out_dir / 'run_config.json'}")


if __name__ == "__main__":
    main()
