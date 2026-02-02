
"""
Utilities for computing paper-style boxplot statistics for codeword lengths.

This module intentionally operates on *measured* codeword bit lengths
(e.g., from BitWriter.tell_bits() deltas or exact byte counts) and stores
only summary statistics to keep disk usage low.

The returned statistics are compatible with matplotlib.axes.Axes.bxp().
"""
from __future__ import annotations

from typing import Dict, Iterable, List
import math


def _percentile(sorted_vals: List[float], p: float) -> float:
    """
    Compute percentile p (0-100) using linear interpolation (NumPy-style).
    Assumes sorted_vals is non-empty and sorted ascending.
    """
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty list")
    if p <= 0:
        return float(sorted_vals[0])
    if p >= 100:
        return float(sorted_vals[-1])

    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return float(d0 + d1)


def compute_codeword_box_stats(bits: Iterable[int]) -> Dict[str, float]:
    """
    Compute exact boxplot-relevant statistics from measured codeword lengths.

    Args:
        bits: Iterable of measured codeword lengths in *bits*.
              Each entry corresponds to one encoded symbol / unit / payload,
              depending on the compression method.

    Returns:
        Dictionary with the following keys:
            cw_n
            cw_mean_bits
            cw_p25, cw_p50, cw_p75
            cw_whisker_low, cw_whisker_high
            cw_min, cw_max
            cw_p90, cw_p95, cw_p99

    Notes:
        - Tukey whiskers are computed as:
              [Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]
          and then clipped to the actual data range.
        - All values are exact with respect to the provided measurements.
    """
    vals = list(bits)
    if not vals:
        # No symbols: return a degenerate box (should be rare but safe)
        return {
            "cw_n": 0,
            "cw_mean_bits": 0.0,
            "cw_p25": 0.0,
            "cw_p50": 0.0,
            "cw_p75": 0.0,
            "cw_whisker_low": 0.0,
            "cw_whisker_high": 0.0,
            "cw_min": 0.0,
            "cw_max": 0.0,
            "cw_p90": 0.0,
            "cw_p95": 0.0,
            "cw_p99": 0.0,
        }

    vals_sorted = sorted(float(v) for v in vals)
    n = len(vals_sorted)

    mean_bits = sum(vals_sorted) / n

    q25 = _percentile(vals_sorted, 25.0)
    q50 = _percentile(vals_sorted, 50.0)
    q75 = _percentile(vals_sorted, 75.0)

    iqr = q75 - q25
    whisker_low = max(vals_sorted[0], q25 - 1.5 * iqr)
    whisker_high = min(vals_sorted[-1], q75 + 1.5 * iqr)

    return {
        "cw_n": n,
        "cw_mean_bits": mean_bits,
        "cw_p25": q25,
        "cw_p50": q50,
        "cw_p75": q75,
        "cw_whisker_low": whisker_low,
        "cw_whisker_high": whisker_high,
        "cw_min": vals_sorted[0],
        "cw_max": vals_sorted[-1],
        "cw_p90": _percentile(vals_sorted, 90.0),
        "cw_p95": _percentile(vals_sorted, 95.0),
        "cw_p99": _percentile(vals_sorted, 99.0),
    }


def to_bxp_stats(
    stats: Dict[str, float],
    label: str | None = None,
) -> Dict[str, float]:
    """
    Convert cw_* stats into a dict compatible with matplotlib Axes.bxp().

    Args:
        stats: Output of compute_codeword_box_stats()
        label: Optional label for the box (method name)

    Returns:
        Dict suitable for Axes.bxp(), containing:
            med, q1, q3, whislo, whishi, mean, label
    """
    bxp = {
        "med": stats["cw_p50"],
        "q1": stats["cw_p25"],
        "q3": stats["cw_p75"],
        "whislo": stats["cw_whisker_low"],
        "whishi": stats["cw_whisker_high"],
        "mean": stats["cw_mean_bits"],
    }
    if label is not None:
        bxp["label"] = label
    return bxp
