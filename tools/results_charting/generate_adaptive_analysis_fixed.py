from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.results_charting.static_results_utils import (
    ADAPTIVE_METHODS,
    METHOD_DISPLAY_NAMES,
    METHOD_STYLE,
    STATIC_METHOD_ORDER,
    discover_run_dirs,
    load_run_metadata,
    load_training_results,
    normalize_columns,
)

ADAPTIVE_DISPLAY_NAMES = {
    "adaptive_golomb_rice": "Adaptive Golomb--Rice",
    "adaptive_exp_golomb": "Adaptive Exp--Golomb",
    "adaptive_leb2k": "Adaptive LEB2k",
}

ALL_METHOD_ORDER = STATIC_METHOD_ORDER + [
    m for m in ADAPTIVE_METHODS if m not in STATIC_METHOD_ORDER
]

ADAPTIVE_STYLE = {
    "adaptive_golomb_rice": {"marker": "*", "color": "#9467bd", "linestyle": "--"},
    "adaptive_exp_golomb": {"marker": "P", "color": "#8c564b", "linestyle": "--"},
    "adaptive_leb2k": {"marker": "X", "color": "#e377c2", "linestyle": "--"},
}

INTEGER_CODING_METHODS = [
    "golomb_rice", "exp_golomb", "leb2k",
    "adaptive_golomb_rice", "adaptive_exp_golomb", "adaptive_leb2k",
]

INTEGER_CODING_ORDER = [
    "golomb_rice", "exp_golomb", "leb2k",
    "adaptive_golomb_rice", "adaptive_exp_golomb", "adaptive_leb2k",
]

DATASET_DISPLAY_NAMES = {
    "mnist": "MNIST",
    "cifar10": "CIFAR-10",
    "femnist": "FEMNIST",
    "sent140": "Sent140",
    "shakespeare": "Shakespeare",
}

plt.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 9,
})


def _display_method(name: str) -> str:
    return ADAPTIVE_DISPLAY_NAMES.get(name, METHOD_DISPLAY_NAMES.get(name, name))


def _method_style(name: str) -> dict:
    if name in ADAPTIVE_STYLE:
        base = ADAPTIVE_STYLE[name].copy()
        if "linestyle" not in base:
            base["linestyle"] = "--"
        return base
    base = METHOD_STYLE.get(name, {"marker": "o", "color": "#333333"})
    return {**base, "linestyle": "-"}


def _display_dataset(name: str) -> str:
    return DATASET_DISPLAY_NAMES.get(name, name)


def _load_all_runs(
    results_root: Path,
    sweep_names: list[str],
    dataset: str | None = None,
) -> pd.DataFrame:
    all_frames: list[pd.DataFrame] = []
    for sweep_name in sweep_names:
        run_dirs = discover_run_dirs(results_root, sweep_name)
        for run_dir in run_dirs:
            meta = load_run_metadata(run_dir)
            if meta is None:
                continue
            df = load_training_results(run_dir)
            if df is None or df.empty:
                continue
            for k, v in meta.items():
                if k not in df.columns:
                    df[k] = v
            all_frames.append(df)

    if not all_frames:
        raise SystemExit("No training results loaded from matched run folders.")

    df = pd.concat(all_frames, ignore_index=True)
    df = normalize_columns(df)

    if dataset:
        df = df[df["dataset"] == dataset]

    required = {"round", "uplink_bytes"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Required columns missing after normalization: {missing}")

    return df


def _load_codeword_stats_per_round(run_dir: Path) -> pd.DataFrame | None:
    cw_files = sorted(run_dir.glob("uplink_codeword_stats_round_*.json"))
    if not cw_files:
        return None
    all_rows: list[dict] = []
    for f in cw_files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(data, list):
                all_rows.extend(data)
        except Exception:
            continue
    if not all_rows:
        return None
    return pd.DataFrame(all_rows)


def _per_run_summary(df: pd.DataFrame) -> pd.DataFrame:
    has_encode = "round_encode_time_s" in df.columns
    has_accuracy = "accuracy" in df.columns
    has_decode = "round_decode_time_s" in df.columns
    has_downlink = "downlink_bytes" in df.columns
    has_downlink_encode = "downlink_encode_time_s" in df.columns

    has_tz = "target_zero_frac" in df.columns and df["target_zero_frac"].notna().any()

    def _agg(grp: pd.DataFrame) -> dict[str, Any]:
        grp_sorted = grp.sort_values("round")
        result: dict[str, Any] = {
            "run_id": grp["run_id"].iloc[0],
            "dataset": grp["dataset"].iloc[0],
            "method": grp["method"].iloc[0],
            "seed": grp["seed"].iloc[0] if "seed" in grp.columns else None,
            "mean_uplink_bytes": float(grp_sorted["uplink_bytes"].mean()),
        }
        if has_tz:
            result["target_zero_frac"] = grp["target_zero_frac"].iloc[0]
        if has_downlink:
            result["mean_downlink_bytes"] = float(grp_sorted["downlink_bytes"].mean())
        if has_accuracy:
            result["final_accuracy"] = float(grp_sorted["accuracy"].iloc[-1])
        if has_encode:
            result["mean_encode_time_s"] = float(grp_sorted["round_encode_time_s"].mean())
        if has_decode:
            result["mean_decode_time_s"] = float(grp_sorted["round_decode_time_s"].mean())
        if has_downlink_encode:
            result["mean_downlink_encode_time_s"] = float(grp_sorted["downlink_encode_time_s"].mean())
        return result

    return pd.DataFrame([_agg(grp) for _, grp in df.groupby("run_id", sort=False)])


def _per_method_summary(per_run_df: pd.DataFrame) -> pd.DataFrame:
    has_accuracy = "final_accuracy" in per_run_df.columns
    has_encode = "mean_encode_time_s" in per_run_df.columns
    has_decode = "mean_decode_time_s" in per_run_df.columns
    has_downlink = "mean_downlink_bytes" in per_run_df.columns
    has_downlink_encode = "mean_downlink_encode_time_s" in per_run_df.columns
    has_dataset = "dataset" in per_run_df.columns
    has_tz = (
        "target_zero_frac" in per_run_df.columns
        and per_run_df["target_zero_frac"].notna().any()
    )

    group_keys: list[str] = ["method"]
    if has_tz:
        group_keys.append("target_zero_frac")
    if has_dataset:
        group_keys.append("dataset")

    rows: list[dict[str, Any]] = []
    for keys, subset in per_run_df.groupby(group_keys, sort=False):
        if isinstance(keys, tuple):
            method = keys[0]
            tz = keys[1] if has_tz and len(keys) > 1 else None
            ds = keys[-1] if has_dataset and len(keys) > 1 else None
            if has_tz and has_dataset and len(keys) > 2:
                ds = keys[2]
        else:
            method = keys
            tz = None
            ds = None

        if method not in ALL_METHOD_ORDER:
            continue

        row: dict[str, Any] = {
            "method": method,
            "num_runs": len(subset),
            "mean_uplink_bytes": float(subset["mean_uplink_bytes"].mean()),
            "std_uplink_bytes": float(subset["mean_uplink_bytes"].std(ddof=1)) if len(subset) >= 2 else 0.0,
        }
        if has_tz:
            row["target_zero_frac"] = tz
        if has_dataset:
            row["dataset"] = ds
        if has_downlink:
            row["mean_downlink_bytes"] = float(subset["mean_downlink_bytes"].mean())
        if has_accuracy:
            row["mean_final_accuracy"] = float(subset["final_accuracy"].mean())
            row["std_final_accuracy"] = float(subset["final_accuracy"].std(ddof=1)) if len(subset) >= 2 else 0.0
        if has_encode:
            row["mean_encode_time_s"] = float(subset["mean_encode_time_s"].mean())
            row["std_encode_time_s"] = float(subset["mean_encode_time_s"].std(ddof=1)) if len(subset) >= 2 else 0.0
        if has_decode:
            row["mean_decode_time_s"] = float(subset["mean_decode_time_s"].mean())
            row["std_decode_time_s"] = float(subset["mean_decode_time_s"].std(ddof=1)) if len(subset) >= 2 else 0.0
        if has_downlink_encode:
            row["mean_downlink_encode_time_s"] = float(subset["mean_downlink_encode_time_s"].mean())
            row["std_downlink_encode_time_s"] = float(subset["mean_downlink_encode_time_s"].std(ddof=1)) if len(subset) >= 2 else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


def _compute_bytes_saved(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "dataset" in df.columns:
        for ds, ds_grp in df.groupby("dataset"):
            bl = ds_grp[ds_grp["method"] == "baseline"]
            if bl.empty:
                continue
            baseline_ul = float(bl["mean_uplink_bytes"].iloc[0])
            mask = df["dataset"] == ds
            df.loc[mask, "bytes_saved_pct"] = 100.0 * (
                1.0 - df.loc[mask, "mean_uplink_bytes"] / baseline_ul
            )
    else:
        baseline = df[df["method"] == "baseline"]
        if baseline.empty:
            return df
        baseline_ul = float(baseline["mean_uplink_bytes"].iloc[0])
        df["bytes_saved_pct"] = 100.0 * (1.0 - df["mean_uplink_bytes"] / baseline_ul)
    return df


# ---------------------------------------------------------------------------
# Helpers for Comparison Table
# ---------------------------------------------------------------------------

def _extract_k_from_metadata(run_dir: Path) -> int | None:
    from tools.results_charting.static_results_utils import CONFIG_FILENAMES
    for fname in CONFIG_FILENAMES:
        path = run_dir / fname
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                k = data.get("k")
                if k is not None:
                    return int(k)
        except Exception:
            continue
    return None


def _extract_target_zero_frac(run_dir: Path) -> float | None:
    config_files = ["run_config.json", "config.json", "metadata.json"]
    for fname in config_files:
        path = run_dir / fname
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                tz = data.get("target_zero_frac")
                if tz is not None:
                    return float(tz)
        except Exception:
            continue
    return None


def _load_all_runs_with_k(
    results_root: Path,
    sweep_names: list[str],
    dataset: str | None = None,
    delta_scale: float | None = None,
    baseline_sweep_name: str | None = None,
    extra_methods: list[str] | None = None,
) -> pd.DataFrame:
    all_rows: list[dict] = []

    target_methods = set(INTEGER_CODING_METHODS)
    target_methods.add("baseline")
    target_methods.add("quantization")
    if extra_methods:
        target_methods.update(extra_methods)

    for sweep_name in sweep_names:
        run_dirs = discover_run_dirs(results_root, sweep_name)
        for run_dir in run_dirs:
            meta = load_run_metadata(run_dir)
            if meta is None:
                continue
            method = meta.get("method", "")
            if method not in target_methods:
                continue
            if dataset and meta.get("dataset") != dataset:
                continue
            ds = meta.get("delta_scale")
            if delta_scale is not None and ds is not None:
                if abs(float(ds) - delta_scale) > 1e-9:
                    continue

            df = load_training_results(run_dir)
            if df is None or df.empty:
                continue
            df = normalize_columns(df)

            has_accuracy = "accuracy" in df.columns
            has_encode = "round_encode_time_s" in df.columns
            has_decode = "round_decode_time_s" in df.columns
            has_downlink = "downlink_bytes" in df.columns

            grp = df.sort_values("round")
            row: dict[str, Any] = {
                "run_id": run_dir.name,
                "dataset": meta.get("dataset", ""),
                "method": method,
                "k": _extract_k_from_metadata(run_dir) if method in INTEGER_CODING_METHODS else None,
                "target_zero_frac": _extract_target_zero_frac(run_dir),
                "delta_scale": ds,
                "mean_uplink_bytes": float(grp["uplink_bytes"].mean()),
            }
            if has_downlink:
                row["mean_downlink_bytes"] = float(grp["downlink_bytes"].mean())
            if has_accuracy:
                row["final_accuracy"] = float(grp["accuracy"].iloc[-1])
            if has_encode:
                row["mean_encode_time_s"] = float(grp["round_encode_time_s"].mean())
            if has_decode:
                row["mean_decode_time_s"] = float(grp["round_decode_time_s"].mean())
            all_rows.append(row)

    if baseline_sweep_name:
        run_dirs = discover_run_dirs(results_root, baseline_sweep_name)
        for run_dir in run_dirs:
            meta = load_run_metadata(run_dir)
            if meta is None:
                continue
            method = meta.get("method", "")
            if method not in ("baseline", "quantization"):
                continue
            if dataset and meta.get("dataset") != dataset:
                continue

            df = load_training_results(run_dir)
            if df is None or df.empty:
                continue
            df = normalize_columns(df)

            has_accuracy = "accuracy" in df.columns
            has_encode = "round_encode_time_s" in df.columns
            has_decode = "round_decode_time_s" in df.columns
            has_downlink = "downlink_bytes" in df.columns

            grp = df.sort_values("round")
            row: dict[str, Any] = {
                "run_id": run_dir.name,
                "dataset": meta.get("dataset", ""),
                "method": method,
                "k": None,
                "target_zero_frac": None,
                "delta_scale": meta.get("delta_scale"),
                "mean_uplink_bytes": float(grp["uplink_bytes"].mean()),
            }
            if has_downlink:
                row["mean_downlink_bytes"] = float(grp["downlink_bytes"].mean())
            if has_accuracy:
                row["final_accuracy"] = float(grp["accuracy"].iloc[-1])
            if has_encode:
                row["mean_encode_time_s"] = float(grp["round_encode_time_s"].mean())
            if has_decode:
                row["mean_decode_time_s"] = float(grp["round_decode_time_s"].mean())
            all_rows.append(row)

    if not all_rows:
        raise SystemExit("No matching runs found for integer coding methods.")
    return pd.DataFrame(all_rows)


def _aggregate_with_k(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-run rows for the comparison table.

    Important pandas detail:
    baseline and quantization rows intentionally have k=None. If they are
    grouped together with coding methods using group_keys that include "k",
    pandas drops those rows by default because groupby(..., dropna=True).
    Therefore, reference methods are handled separately and all groupby calls
    use dropna=False as an additional safeguard.
    """
    has_accuracy = "final_accuracy" in raw_df.columns
    has_encode = "mean_encode_time_s" in raw_df.columns
    has_decode = "mean_decode_time_s" in raw_df.columns
    has_downlink = "mean_downlink_bytes" in raw_df.columns
    has_tz = (
        "target_zero_frac" in raw_df.columns
        and raw_df["target_zero_frac"].notna().any()
    )

    ref_methods = {"baseline", "quantization"}

    # Coding methods have a real k value and can safely be grouped by k.
    # Reference methods must NOT be included here because their k is None/NaN.
    coding_df = raw_df[raw_df["method"].isin(INTEGER_CODING_METHODS)].copy()

    # Keep baseline/quantization plus any explicitly requested extra methods
    # that are not part of the integer-coding family.
    extra_df = raw_df[
        ~raw_df["method"].isin(ref_methods | set(INTEGER_CODING_METHODS))
    ].copy()
    ref_df = pd.concat(
        [raw_df[raw_df["method"].isin(ref_methods)].copy(), extra_df],
        ignore_index=True,
    )

    rows: list[dict] = []

    group_keys = ["method", "k"]
    if has_tz and not coding_df.empty and coding_df["target_zero_frac"].notna().any():
        group_keys.append("target_zero_frac")
    group_keys.append("dataset")

    if not coding_df.empty:
        for keys, grp in coding_df.groupby(group_keys, sort=False, dropna=False):
            if isinstance(keys, tuple):
                method, k_val, *rest = keys
                ds = rest[-1] if rest else None
                tz = rest[0] if len(rest) > 1 else None
            else:
                method, k_val, ds, tz = keys, None, None, None

            row: dict[str, Any] = {
                "method": method,
                "k": k_val,
                "dataset": ds,
                "num_runs": len(grp),
                "mean_uplink_bytes": float(grp["mean_uplink_bytes"].mean()),
            }
            if has_tz:
                row["target_zero_frac"] = tz
            if has_downlink:
                row["mean_downlink_bytes"] = float(grp["mean_downlink_bytes"].mean())
            if has_accuracy:
                vals = grp["final_accuracy"].dropna()
                row["mean_final_accuracy"] = float(vals.mean()) if not vals.empty else None
                row["std_final_accuracy"] = float(vals.std(ddof=1)) if len(vals) >= 2 else 0.0
            if has_encode:
                vals = grp["mean_encode_time_s"].dropna()
                row["mean_encode_time_s"] = float(vals.mean()) if not vals.empty else None
            if has_decode:
                vals = grp["mean_decode_time_s"].dropna()
                row["mean_decode_time_s"] = float(vals.mean()) if not vals.empty else None
            rows.append(row)

    ref_group_keys = ["method", "dataset"]
    if has_tz:
        ref_group_keys.append("target_zero_frac")

    if not ref_df.empty:
        for keys, grp in ref_df.groupby(ref_group_keys, sort=False, dropna=False):
            if isinstance(keys, tuple):
                method, ds = keys[0], keys[1]
                tz = keys[2] if len(keys) > 2 else None
            else:
                method, ds, tz = keys, None, None

            row: dict[str, Any] = {
                "method": method,
                "k": None,
                "dataset": ds,
                "num_runs": len(grp),
                "mean_uplink_bytes": float(grp["mean_uplink_bytes"].mean()),
            }
            if has_tz:
                row["target_zero_frac"] = tz
            if has_downlink:
                row["mean_downlink_bytes"] = float(grp["mean_downlink_bytes"].mean())
            if has_accuracy:
                vals = grp["final_accuracy"].dropna()
                row["mean_final_accuracy"] = float(vals.mean()) if not vals.empty else None
                row["std_final_accuracy"] = float(vals.std(ddof=1)) if len(vals) >= 2 else 0.0
            if has_encode:
                vals = grp["mean_encode_time_s"].dropna()
                row["mean_encode_time_s"] = float(vals.mean()) if not vals.empty else None
            if has_decode:
                vals = grp["mean_decode_time_s"].dropna()
                row["mean_decode_time_s"] = float(vals.mean()) if not vals.empty else None
            rows.append(row)

    return pd.DataFrame(rows)

def _fmt_reduction(kib: float, baseline_kib: float) -> str:
    if baseline_kib <= 0:
        return f"{kib:.1f} / --"
    red = 100.0 * (1.0 - kib / baseline_kib)
    return f"{kib:.1f} / {red:.1f}"


def _fmt_delta_acc(method_acc: float | None, quant_acc: float | None) -> str:
    if method_acc is None or quant_acc is None:
        return "--"
    delta = method_acc - quant_acc
    return f"{delta:+.2f}"


# ---------------------------------------------------------------------------
# Visualization 1: Comparison Table
# ---------------------------------------------------------------------------

def _build_comparison_table(
    raw_df: pd.DataFrame,
    results_root: Path,
    sweep_names: list[str],
    methods: list[str] | None = None,
    k_column: bool = False,
    delta_scale: float | None = None,
) -> str:
    summary = _aggregate_with_k(raw_df)

    if methods:
        ref_mask = summary["method"].isin({"baseline", "quantization"})
        coding_mask = summary["method"].isin(methods)
        summary = summary[ref_mask | coding_mask]

    has_accuracy = "mean_final_accuracy" in summary.columns
    has_encode = "mean_encode_time_s" in summary.columns
    has_decode = "mean_decode_time_s" in summary.columns
    has_downlink = "mean_downlink_bytes" in summary.columns
    has_tz = (
        "target_zero_frac" in summary.columns
        and summary["target_zero_frac"].notna().any()
        and summary["target_zero_frac"].nunique() > 1
    )

    baseline_row = summary[summary["method"] == "baseline"]
    baseline_ul = float(baseline_row["mean_uplink_bytes"].iloc[0]) if not baseline_row.empty else None
    baseline_dl = float(baseline_row["mean_downlink_bytes"].iloc[0]) if has_downlink and not baseline_row.empty else None

    quant_row = summary[summary["method"] == "quantization"]
    quant_acc = None
    if has_accuracy and not quant_row.empty:
        val = quant_row["mean_final_accuracy"].iloc[0]
        if pd.notna(val):
            quant_acc = float(val)

    if baseline_ul is None:
        raise SystemExit("No baseline method found. Cannot compute reduction percentages.")

    datasets = sorted(summary["dataset"].unique())

    method_order = [m for m in INTEGER_CODING_ORDER if m in summary["method"].values]
    if methods:
        for m in methods:
            if m not in method_order and m not in ("baseline", "quantization"):
                method_order.append(m)

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
    ]

    caption_parts = []
    if delta_scale is not None:
        caption_parts.append(f"$\\delta_{{\\mathrm{{scale}}}}={delta_scale}$")
    if datasets:
        caption_parts.append(", ".join(_display_dataset(d) for d in datasets))
    if has_tz:
        tz_vals = sorted(summary["target_zero_frac"].dropna().unique())
        if len(tz_vals) <= 4:
            caption_parts.append(
                "target $z_f \\in \\{" + ", ".join(f"{v:.2f}" for v in tz_vals) + "\\}$"
            )
    caption = "Integer coding compression performance"
    if caption_parts:
        caption += " (" + "; ".join(caption_parts) + ")"
    caption += "."
    lines.append(f"\\caption{{{caption}}}")

    label_parts = [p for p in sweep_names[:1]]
    if datasets:
        label_parts.extend(datasets)
    lines.append(f"\\label{{tab:{'-'.join(label_parts)}-k-compression}}")
    lines.append("\\small")

    num_data_cols = 2
    if has_downlink:
        num_data_cols += 1
    if has_encode:
        num_data_cols += 1
    if has_decode:
        num_data_cols += 1
    if has_accuracy:
        num_data_cols += 1
    if has_accuracy:
        num_data_cols += 1

    col_spec = "l" * (1 + int(k_column)) + "l" + "r" * (num_data_cols - 1)
    if has_tz:
        col_spec = "l" + col_spec

    header_parts = []
    if has_tz:
        header_parts.append("tz")
    if k_column:
        header_parts.append("k")
    header_parts.append("Method")
    header_parts.append("Uplink KiB / red. \\%")
    if has_downlink:
        header_parts.append("Downlink KiB / red. \\%")
    if has_encode:
        header_parts.append("Enc. ms")
    if has_decode:
        header_parts.append("Dec. ms")
    if has_accuracy:
        header_parts.append("Final acc.")
    if has_accuracy:
        header_parts.append("$\\Delta$ acc.")

    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")
    lines.append(" & ".join(header_parts) + " \\\\")
    lines.append("\\midrule")

    prev_method = None
    for _, row in summary.iterrows():
        method = str(row["method"])
        k_val = row.get("k")
        ds = row.get("dataset", "")

        if method not in method_order:
            continue

        if method != prev_method and prev_method is not None:
            lines.append("\\midrule")
        prev_method = method

        ul_kib = float(row["mean_uplink_bytes"]) / 1024.0
        ul_cell = _fmt_reduction(ul_kib, baseline_ul / 1024.0)

        dl_cell = ""
        if has_downlink:
            dl_kib = float(row["mean_downlink_bytes"]) / 1024.0
            dl_cell = _fmt_reduction(dl_kib, baseline_dl / 1024.0) if baseline_dl else f"{dl_kib:.1f} / --"

        enc_cell = "--"
        if has_encode and pd.notna(row.get("mean_encode_time_s")):
            enc_cell = f"{float(row['mean_encode_time_s']) * 1000.0:.1f}"

        dec_cell = ""
        if has_decode:
            if pd.notna(row.get("mean_decode_time_s")):
                dec_cell = f"{float(row['mean_decode_time_s']) * 1000.0:.1f}"
            else:
                dec_cell = "--"

        acc_cell = ""
        if has_accuracy:
            val = row.get("mean_final_accuracy")
            acc_cell = f"{float(val):.2f}" if pd.notna(val) else "--"

        delta_cell = ""
        if has_accuracy:
            val = row.get("mean_final_accuracy")
            delta_cell = _fmt_delta_acc(float(val) if pd.notna(val) else None, quant_acc)

        method_display = _display_method(method)

        parts = []
        if has_tz:
            tz = row.get("target_zero_frac")
            parts.append(f"{float(tz):.2f}" if pd.notna(tz) else "--")
        if k_column:
            if method in ADAPTIVE_METHODS:
                k_str = "$--$"
            elif pd.notna(k_val) and k_val is not None:
                k_str = str(int(k_val))
            else:
                k_str = "$--$"
            parts.append(k_str)
        parts.append(method_display)
        parts.append(ul_cell)
        if has_downlink:
            parts.append(dl_cell)
        if has_encode:
            parts.append(enc_cell)
        if has_decode:
            parts.append(dec_cell)
        if has_accuracy:
            parts.append(acc_cell)
        if has_accuracy:
            parts.append(delta_cell)

        lines.append(" & ".join(parts) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Visualization 2: Parameter Across Rounds
# ---------------------------------------------------------------------------

def _collect_parameter_round_records(
    results_root: Path,
    sweep_names: list[str],
) -> pd.DataFrame:
    """Load per-round codeword/adaptive-parameter records from run folders.

    The previous implementation only loaded ADAPTIVE_METHODS, which meant that
    Huffman runs were invisible even when their adaptive zero-fraction scale was
    logged in uplink_codeword_stats_round_*.json.  For parameter plots we keep
    adaptive methods for k, and also keep Huffman for the zero-fraction/scale
    trace when it exists.
    """
    records: list[pd.DataFrame] = []
    keep_methods = set(ADAPTIVE_METHODS) | {"huffman"}

    for sweep_name in sweep_names:
        run_dirs = discover_run_dirs(results_root, sweep_name)
        for run_dir in run_dirs:
            meta = load_run_metadata(run_dir)
            if meta is None:
                continue

            method = str(meta.get("method", ""))
            if method not in keep_methods:
                continue

            cw_df = _load_codeword_stats_per_round(run_dir)
            if cw_df is None or cw_df.empty:
                continue

            cw_df = cw_df.copy()
            cw_df["run_id"] = run_dir.name
            cw_df["sweep_name"] = sweep_name
            cw_df["dataset"] = meta.get("dataset", "")
            cw_df["method"] = method

            target_zero_frac = meta.get("target_zero_frac")
            if target_zero_frac is None:
                target_zero_frac = _extract_target_zero_frac(run_dir)
            cw_df["target_zero_frac"] = target_zero_frac

            records.append(cw_df)

    if not records:
        raise SystemExit("No codeword stats found for adaptive/Huffman parameter plots.")

    all_cw = pd.concat(records, ignore_index=True)
    if "round" not in all_cw.columns:
        raise SystemExit("Codeword stats are missing required 'round' column.")
    return all_cw


def _series_label(method: str, target_zero_frac: Any, include_target: bool) -> str:
    label = _display_method(method)
    if include_target and target_zero_frac is not None and pd.notna(target_zero_frac):
        label += f" ($z_f$={float(target_zero_frac):.2f})"
    return label


def _build_k_rounds(
    results_root: Path,
    sweep_names: list[str],
) -> plt.Figure:
    all_cw = _collect_parameter_round_records(results_root, sweep_names)

    if "k" not in all_cw.columns or not all_cw["k"].notna().any():
        raise SystemExit("No adaptive k values found in codeword stats.")

    k_methods = ["adaptive_golomb_rice", "adaptive_exp_golomb"]
    k_df = all_cw[
        all_cw["method"].isin(k_methods)
        & all_cw["k"].notna()
    ].copy()

    if k_df.empty:
        raise SystemExit("No adaptive Golomb-Rice / Exp-Golomb k values found.")

    include_target = (
        "target_zero_frac" in k_df.columns
        and k_df["target_zero_frac"].notna().nunique() > 1
    )

    fig, ax = plt.subplots(figsize=(10, 4.8))

    group_keys = ["method"]
    if include_target:
        group_keys.append("target_zero_frac")

    for keys, sub in k_df.groupby(group_keys, sort=False, dropna=False):
        if isinstance(keys, tuple):
            method = str(keys[0])
            target_zero_frac = keys[1] if len(keys) > 1 else None
        else:
            method = str(keys)
            target_zero_frac = None

        grouped = sub.groupby("round")["k"].agg(["mean", "std", "count"]).sort_index()
        rounds = grouped.index.values
        means = grouped["mean"].values
        stds = grouped["std"].values
        stds = np.where(pd.isna(stds) | (grouped["count"] < 2), 0.0, stds)

        style = _method_style(method)
        ax.plot(
            rounds,
            means,
            marker=style["marker"],
            color=style["color"],
            markerfacecolor=style["color"],
            markeredgecolor="black",
            markeredgewidth=0.4,
            linestyle="-",
            linewidth=1.6,
            markersize=5,
            label=_series_label(method, target_zero_frac, include_target),
            zorder=5,
        )
        ax.fill_between(
            rounds,
            means - stds,
            means + stds,
            color=style["color"],
            alpha=0.15,
            zorder=3,
        )

    ax.set_xlabel("Round")
    ax.set_ylabel("Selected $k$ parameter")
    ax.set_ylim(bottom=-0.2)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    return fig


def _build_zero_fraction_rounds(
    results_root: Path,
    sweep_names: list[str],
) -> plt.Figure:
    """Plot the per-round zero-fraction adaptation trace.

    The available per-round artifact stores the adaptive delta scale used by
    the zero-fraction controller.  Therefore this chart visualizes that scale
    over rounds.  If Huffman runs are present, the plot is intentionally limited
    to Huffman only, as requested, so the zero-fraction adaptation is not mixed
    with the integer-coder adaptive-k plots.
    """
    all_cw = _collect_parameter_round_records(results_root, sweep_names)

    if "delta_scale" not in all_cw.columns or not all_cw["delta_scale"].notna().any():
        raise SystemExit("No delta_scale values found for zero-fraction adaptation plot.")

    zf_df = all_cw[all_cw["delta_scale"].notna()].copy()

    huffman_df = zf_df[zf_df["method"] == "huffman"].copy()
    if not huffman_df.empty:
        zf_df = huffman_df
        print("[parameter_rounds] Huffman delta_scale data found; zero-fraction plot limited to Huffman only.")

    include_target = (
        "target_zero_frac" in zf_df.columns
        and zf_df["target_zero_frac"].notna().nunique() > 1
    )

    fig, ax = plt.subplots(figsize=(10, 4.8))

    group_keys = ["method"]
    if include_target:
        group_keys.append("target_zero_frac")

    method_order = ["huffman"] + [m for m in ADAPTIVE_METHODS if m in set(zf_df["method"])]
    zf_df["_method_order"] = zf_df["method"].apply(
        lambda m: method_order.index(m) if m in method_order else len(method_order)
    )
    zf_df = zf_df.sort_values(["_method_order", "round"])

    for keys, sub in zf_df.groupby(group_keys, sort=False, dropna=False):
        if isinstance(keys, tuple):
            method = str(keys[0])
            target_zero_frac = keys[1] if len(keys) > 1 else None
        else:
            method = str(keys)
            target_zero_frac = None

        grouped = sub.groupby("round")["delta_scale"].agg(["mean", "std", "count"]).sort_index()
        rounds = grouped.index.values
        means = grouped["mean"].values
        stds = grouped["std"].values
        stds = np.where(pd.isna(stds) | (grouped["count"] < 2), 0.0, stds)

        style = _method_style(method)
        ax.plot(
            rounds,
            means,
            marker=style["marker"],
            color=style["color"],
            markerfacecolor=style["color"],
            markeredgecolor="black",
            markeredgewidth=0.4,
            linestyle=style.get("linestyle", "-"),
            linewidth=1.6,
            markersize=5,
            label=_series_label(method, target_zero_frac, include_target),
            zorder=5,
        )
        ax.fill_between(
            rounds,
            means - stds,
            means + stds,
            color=style["color"],
            alpha=0.15,
            zorder=3,
        )

    ax.set_xlabel("Round")
    ax.set_ylabel(r"Zero-fraction adaptation scale ($\delta_{\mathrm{scale}}$)")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    return fig


def _parameter_rounds_output_paths(output: Path) -> tuple[Path, Path]:
    """Derive separate output names from the user-provided --output path."""
    suffix = output.suffix or ".pdf"
    base = output.with_suffix("")
    return (
        base.with_name(base.name + "_k").with_suffix(suffix),
        base.with_name(base.name + "_zero_fraction").with_suffix(suffix),
    )


# Backwards-compatible wrapper for any external imports.
def _build_parameter_rounds(
    df: pd.DataFrame,
    results_root: Path,
    sweep_names: list[str],
) -> tuple[plt.Figure, plt.Figure]:
    return (
        _build_k_rounds(results_root, sweep_names),
        _build_zero_fraction_rounds(results_root, sweep_names),
    )


# ---------------------------------------------------------------------------
# Visualization 3: Uplink Bytes Across Rounds (Static vs Adaptive)
# ---------------------------------------------------------------------------

def _build_uplink_rounds(df: pd.DataFrame) -> plt.Figure:
    methods_in_data = sorted(df["method"].unique(), key=lambda m: (
        ALL_METHOD_ORDER.index(m) if m in ALL_METHOD_ORDER else len(ALL_METHOD_ORDER)
    ))

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for method in methods_in_data:
        sub = df[df["method"] == method].copy()
        style = _method_style(method)
        display = _display_method(method)

        grouped = sub.groupby("round")["uplink_bytes"].agg(["mean", "std", "count"])
        grouped = grouped.sort_index()
        rounds = grouped.index.values
        means = grouped["mean"].values / 1024.0
        stds = grouped["std"].values / 1024.0
        stds = np.where(pd.isna(stds) | (grouped["count"] < 2), 0.0, stds)

        ax.plot(
            rounds, means,
            marker=style["marker"],
            color=style["color"],
            markerfacecolor=style["color"],
            markeredgecolor="black",
            markeredgewidth=0.4,
            linestyle=style.get("linestyle", "-"),
            linewidth=1.2,
            markersize=4,
            label=display,
            zorder=5 if method not in ADAPTIVE_METHODS else 6,
        )
        ax.fill_between(
            rounds, means - stds, means + stds,
            color=style["color"], alpha=0.12, zorder=3,
        )

    ax.set_xlabel("Round")
    ax.set_ylabel("Mean uplink (KiB)")
    ax.tick_params(labelsize=9)
    ax.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D
    static_handle = Line2D([0], [0], linestyle="-", linewidth=1.2, color="gray", label="Static")
    adaptive_handle = Line2D([0], [0], linestyle="--", linewidth=1.2, color="gray", label="Adaptive")
    legend1 = ax.legend(handles=[static_handle, adaptive_handle], loc="upper right", fontsize=9, title="Method type")
    ax.add_artist(legend1)
    ax.legend(fontsize=8, loc="center right", ncol=1)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Visualization 4: Scatter (Static-style total reduction vs codec time)
# ---------------------------------------------------------------------------

def _pareto_frontier_indices(df: pd.DataFrame, x_col: str, y_col: str) -> list[int]:
    pareto = []
    for i, (_, row) in enumerate(df.iterrows()):
        dominated = False
        for j, (_, other) in enumerate(df.iterrows()):
            if i == j:
                continue
            if other[y_col] >= row[y_col] and other[x_col] <= row[x_col]:
                if other[y_col] > row[y_col] or other[x_col] < row[x_col]:
                    dominated = True
                    break
        if not dominated:
            pareto.append(i)
    return pareto


def _plot_point(
    ax: plt.Axes,
    x_val: float,
    y_val: float,
    style: dict,
    zorder: int = 5,
) -> None:
    ax.scatter(
        x_val,
        y_val,
        marker=style["marker"],
        c=style["color"],
        s=80,
        edgecolors="black",
        linewidths=0.5,
        zorder=zorder,
    )


def _build_scatter(
    df: pd.DataFrame,
    exclude_methods: list[str] | None = None,
    original_tz_value: float | None = None,
) -> plt.Figure:
    """Build a clean scatter plot for communication reduction vs. codec time.

    This version intentionally has:
    - no per-point text labels,
    - no zoomed-out / overview panel,
    - separate non-overlapping legend boxes,
    - optional original-tz opacity override via --original-tz-value.
    """
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D

    per_run = _per_run_summary(df)
    summary = _per_method_summary(per_run)

    if exclude_methods:
        summary = summary[~summary["method"].isin(exclude_methods)].copy()

    if "mean_encode_time_s" not in summary.columns:
        raise SystemExit("Encode time column missing; scatter requires codec timing data.")
    if "mean_downlink_bytes" not in summary.columns:
        raise SystemExit("Downlink bytes missing; total communication reduction requires downlink_bytes.")

    ordered_methods = [m for m in ALL_METHOD_ORDER if m in summary["method"].values]
    summary = summary.copy()
    summary["method_order"] = summary["method"].apply(
        lambda m: ordered_methods.index(m) if m in ordered_methods else len(ordered_methods)
    )

    sort_cols = ["method_order"]
    if "target_zero_frac" in summary.columns:
        sort_cols.append("target_zero_frac")
    if "dataset" in summary.columns:
        sort_cols.append("dataset")
    summary = summary.sort_values(sort_cols)

    has_tz_col = "target_zero_frac" in summary.columns and summary["target_zero_frac"].notna().any()

    summary["codec_time_ms"] = summary["mean_encode_time_s"] * 1000.0
    if "mean_downlink_encode_time_s" in summary.columns:
        summary["codec_time_ms"] += summary["mean_downlink_encode_time_s"].fillna(0.0) * 1000.0
    if "mean_decode_time_s" in summary.columns:
        summary["codec_time_ms"] += summary["mean_decode_time_s"].fillna(0.0) * 1000.0

    summary["total_bytes"] = summary["mean_uplink_bytes"] + summary["mean_downlink_bytes"]

    # Compute total communication reduction against the baseline for each dataset.
    # Baseline and quantization often come from static sweeps and may not have
    # target_zero_frac, so the baseline is dataset-level rather than z_f-level.
    summary["total_communication_reduction_percent"] = np.nan
    if "dataset" in summary.columns:
        for ds, ds_grp in summary.groupby("dataset", dropna=False):
            baseline = ds_grp[ds_grp["method"] == "baseline"]
            if baseline.empty:
                continue
            baseline_total = float(baseline["total_bytes"].iloc[0])
            mask = summary["dataset"] == ds
            summary.loc[mask, "total_communication_reduction_percent"] = (
                100.0 * (1.0 - summary.loc[mask, "total_bytes"] / baseline_total)
            )
    else:
        baseline = summary[summary["method"] == "baseline"]
        if baseline.empty:
            raise SystemExit("No baseline method found; cannot compute communication reduction.")
        baseline_total = float(baseline["total_bytes"].iloc[0])
        summary["total_communication_reduction_percent"] = (
            100.0 * (1.0 - summary["total_bytes"] / baseline_total)
        )

    summary = summary.dropna(subset=["codec_time_ms", "total_communication_reduction_percent"]).copy()
    if summary.empty:
        raise SystemExit("No valid points remain for scatter plot after filtering missing values.")

    def _same_tz(a: float | None, b: float | None, tol: float = 1e-6) -> bool:
        if a is None or b is None:
            return False
        try:
            return abs(float(a) - float(b)) <= tol
        except Exception:
            return False

    tz_values: list[float] = []
    if has_tz_col:
        tz_values = sorted(float(v) for v in summary["target_zero_frac"].dropna().unique())

    # Build opacity/size mapping. The original value is always 50% opacity,
    # regardless of numeric ordering. Other z_f values become stronger as they increase.
    non_original_tz = [v for v in tz_values if not _same_tz(v, original_tz_value)]
    tz_opacity_map: dict[float, float] = {}
    tz_size_map: dict[float, float] = {}

    for i, v in enumerate(non_original_tz):
        rel = i / max(len(non_original_tz) - 1, 1)
        tz_opacity_map[float(v)] = 0.65 + 0.35 * rel
        tz_size_map[float(v)] = 88.0 + 28.0 * rel

    if original_tz_value is not None:
        matched = [v for v in tz_values if _same_tz(v, original_tz_value)]
        original_key = float(matched[0]) if matched else float(original_tz_value)
        tz_opacity_map[original_key] = 0.50
        tz_size_map[original_key] = 76.0

    def _tz_style(tz: Any) -> tuple[float, float]:
        if tz is None or pd.isna(tz):
            return 0.95, 92.0
        tz_f = float(tz)
        for key in tz_opacity_map:
            if _same_tz(key, tz_f):
                return float(tz_opacity_map[key]), float(tz_size_map.get(key, 92.0))
        return 0.85, 92.0

    # Main plot + separate legend axes. Separate axes are used so legend boxes
    # cannot overlap each other, even when many methods are present.
    fig = plt.figure(figsize=(9.8, 5.9))
    gs = GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[4.9, 1.18],
        height_ratios=[3.1, 1.15],
        wspace=0.035,
        hspace=0.18,
    )
    ax = fig.add_subplot(gs[:, 0])
    ax_method_leg = fig.add_subplot(gs[0, 1])
    ax_zf_leg = fig.add_subplot(gs[1, 1])
    ax_method_leg.axis("off")
    ax_zf_leg.axis("off")

    # Draw trajectories first so markers remain clear on top. This is the only
    # connection between z_f levels; no per-point text labels are drawn.
    for method in ordered_methods:
        sub = summary[summary["method"] == method].copy()
        if sub.empty:
            continue
        if has_tz_col and "target_zero_frac" in sub.columns:
            sub = sub.sort_values("target_zero_frac")
        else:
            sub = sub.sort_values("codec_time_ms")
        if len(sub) < 2:
            continue
        style = _method_style(method)
        ax.plot(
            sub["codec_time_ms"],
            sub["total_communication_reduction_percent"],
            color=style["color"],
            linestyle="-",
            linewidth=1.05,
            alpha=0.38,
            zorder=2,
        )

    # Dashed Pareto frontier: points that are not dominated by another point
    # with both lower/equal codec time and higher/equal communication reduction.
    pareto_indices = _pareto_frontier_indices(
        summary,
        x_col="codec_time_ms",
        y_col="total_communication_reduction_percent",
    )
    if pareto_indices:
        pareto = summary.iloc[pareto_indices].sort_values("codec_time_ms")
        ax.plot(
            pareto["codec_time_ms"],
            pareto["total_communication_reduction_percent"],
            color="0.20",
            linestyle="--",
            linewidth=1.25,
            alpha=0.78,
            zorder=4,
        )

    plotted_methods: list[str] = []
    plotted_points: list[dict[str, Any]] = []
    for _, row in summary.iterrows():
        method = str(row["method"])
        style = _method_style(method)
        tz = row.get("target_zero_frac") if has_tz_col else None
        opacity, marker_size = _tz_style(tz)
        x_val = float(row["codec_time_ms"])
        y_val = float(row["total_communication_reduction_percent"])
        ax.scatter(
            x_val,
            y_val,
            marker=style["marker"],
            c=style["color"],
            alpha=opacity,
            s=marker_size,
            edgecolors="black",
            linewidths=0.55,
            zorder=5,
        )
        plotted_points.append({
            "method": method,
            "x": x_val,
            "y": y_val,
            "style": style,
            "alpha": opacity,
            "size": marker_size,
        })
        if method not in plotted_methods:
            plotted_methods.append(method)

    # No point labels on the main plot. A zoom inset is added below without
    # labels, so crowded methods such as Huffman remain readable.
    x_min = float(summary["codec_time_ms"].min())
    x_max = float(summary["codec_time_ms"].max())
    y_min = float(summary["total_communication_reduction_percent"].min())
    y_max = float(summary["total_communication_reduction_percent"].max())
    x_span = max(x_max - x_min, 1.0)
    y_span = max(y_max - y_min, 1.0)

    main_xlim = (x_min - 0.08 * x_span, x_max + 0.08 * x_span)
    main_ylim = (y_min - 0.08 * y_span, y_max + 0.10 * y_span)
    ax.set_xlim(*main_xlim)
    ax.set_ylim(*main_ylim)

    ax.annotate(
        "better:\nless time,\nhigher reduction",
        xy=(x_min + 0.05 * x_span, y_max - 0.04 * y_span),
        xytext=(x_min + 0.23 * x_span, y_max - 0.22 * y_span),
        arrowprops=dict(arrowstyle="->", color="0.35", linewidth=1.1),
        fontsize=9,
        color="0.35",
        ha="left",
        va="center",
    )


    # Zoomed inset for the dense non-reference method cluster. Keep this label-free
    # because labels inside the inset overlap heavily around Huffman and nearby coders.
    inset_points = [
        p for p in plotted_points
        if p["method"] not in ("baseline", "quantization")
    ]
    if len(inset_points) >= 2:
        xs = [p["x"] for p in inset_points]
        ys = [p["y"] for p in inset_points]
        ix_min, ix_max = min(xs), max(xs)
        iy_min, iy_max = min(ys), max(ys)
        ix_span_raw = ix_max - ix_min
        iy_span_raw = iy_max - iy_min
        ix_span = max(ix_span_raw, 1.0)
        iy_span = max(iy_span_raw, 0.5)

        # Keep the zoom rectangle tight to the cluster.  A fixed 35 ms pad made
        # the parent zoom box much wider than the actual dense group on some
        # datasets.  Use mostly local padding, with only a small global floor.
        ix_pad = max(0.10 * ix_span, 0.015 * x_span)
        iy_pad = max(0.14 * iy_span, 0.020 * y_span)
        inset_xlim = (ix_min - ix_pad, ix_max + ix_pad)
        inset_ylim = (iy_min - iy_pad, iy_max + iy_pad)

        # Place the inset on the right side of the main plot, like the static scatter,
        # but do not add text labels inside it.
        axins = ax.inset_axes([0.52, 0.10, 0.43, 0.42])

        # Repeat same method trajectories in the inset where they pass through
        # the zoom window. This preserves the adaptive trend without adding labels.
        for method in ordered_methods:
            sub = summary[summary["method"] == method].copy()
            if sub.empty or method in ("baseline", "quantization"):
                continue
            if has_tz_col and "target_zero_frac" in sub.columns:
                sub = sub.sort_values("target_zero_frac")
            else:
                sub = sub.sort_values("codec_time_ms")
            if len(sub) < 2:
                continue
            style = _method_style(method)
            axins.plot(
                sub["codec_time_ms"],
                sub["total_communication_reduction_percent"],
                color=style["color"],
                linestyle="-",
                linewidth=0.85,
                alpha=0.34,
                zorder=2,
            )

        for pt in inset_points:
            style = pt["style"]
            axins.scatter(
                pt["x"],
                pt["y"],
                marker=style["marker"],
                c=style["color"],
                alpha=pt["alpha"],
                s=max(46.0, 0.72 * float(pt["size"])),
                edgecolors="black",
                linewidths=0.45,
                zorder=5,
            )

        axins.set_xlim(*inset_xlim)
        axins.set_ylim(*inset_ylim)
        axins.tick_params(axis="both", labelsize=7)
        axins.grid(True, linestyle=":", linewidth=0.65, alpha=0.32)
        axins.spines["top"].set_color("0.55")
        axins.spines["right"].set_color("0.55")
        axins.spines["left"].set_color("0.55")
        axins.spines["bottom"].set_color("0.55")
        # Draw the parent rectangle/connectors after both parent and inset limits
        # are fixed; otherwise the indicator can look unbound/misaligned.
        indicator = ax.indicate_inset_zoom(
            axins,
            edgecolor="0.50",
            linewidth=0.95,
            alpha=0.85,
        )
        # Matplotlib returns a rectangle plus connector artists. Keep the
        # connector lines subtle, but make the actual zoom bounds visible.
        try:
            rect, connectors = indicator
            rect.set_zorder(8)
            rect.set_facecolor("none")
            for con in connectors:
                con.set_alpha(0.55)
                con.set_linewidth(0.75)
                con.set_zorder(7)
        except Exception:
            pass

    ax.set_xlabel("Mean round codec time (ms)")
    ax.set_ylabel("Total communication reduction (%)")
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.38)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("0.35")
    ax.spines["bottom"].set_color("0.35")

    method_handles = []
    for method in plotted_methods:
        style = _method_style(method)
        method_handles.append(
            Line2D(
                [0], [0],
                marker=style["marker"],
                color=style["color"],
                markerfacecolor=style["color"],
                markeredgecolor="black",
                markeredgewidth=0.55,
                linestyle="None",
                markersize=7.2,
                label=_display_method(method),
            )
        )

    if pareto_indices:
        method_handles.append(
            Line2D(
                [0], [0],
                color="0.20",
                linestyle="--",
                linewidth=1.25,
                label="Pareto frontier",
            )
        )

    if method_handles:
        ax_method_leg.legend(
            handles=method_handles,
            loc="upper left",
            bbox_to_anchor=(-0.02, 1.0),
            frameon=True,
            edgecolor="0.70",
            framealpha=0.95,
            title="Method",
            title_fontsize=9,
            fontsize=7.7,
            borderpad=0.65,
            labelspacing=0.50,
            handletextpad=0.55,
        )

    zf_handles = []
    zf_keys = sorted(tz_opacity_map.keys())
    if original_tz_value is not None:
        original_keys = [k for k in zf_keys if _same_tz(k, original_tz_value)]
        other_keys = [k for k in zf_keys if not _same_tz(k, original_tz_value)]
        zf_keys = original_keys + other_keys

    for tz_key in zf_keys:
        is_original = _same_tz(tz_key, original_tz_value)
        zf_handles.append(
            Line2D(
                [0], [0],
                marker="o",
                color="gray",
                alpha=float(tz_opacity_map[tz_key]),
                markerfacecolor="gray",
                markeredgecolor="black",
                markeredgewidth=0.55,
                linestyle="None",
                markersize=7.0 if is_original else 8.0,
                label="Original compression" if is_original else f"$z_f$ = {tz_key:.2f}",
            )
        )

    if zf_handles:
        ax_zf_leg.legend(
            handles=zf_handles,
            loc="upper left",
            bbox_to_anchor=(-0.02, 1.0),
            frameon=True,
            edgecolor="0.70",
            framealpha=0.95,
            title="$z_f$ / opacity",
            title_fontsize=9,
            fontsize=7.9,
            borderpad=0.65,
            labelspacing=0.60,
            handletextpad=0.55,
        )

    fig.subplots_adjust(left=0.08, right=0.992, top=0.975, bottom=0.13)
    return fig

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Adaptive compression analysis for Section 3."
    )
    ap.add_argument(
        "--type", type=str, required=True,
        choices=["comparison_table", "parameter_rounds", "uplink_rounds", "scatter"],
        help="Which visualization to generate.",
    )
    ap.add_argument("--results-root", type=str, required=True, help="Path to results/runs directory")
    ap.add_argument("--run-sweep-names", type=str, required=True, help="Comma-separated sweep names")
    ap.add_argument("--output", type=str, default=None, help="Output file path (.pdf/.png/.tex)")
    ap.add_argument("--output-tex", type=str, default=None, help="Output path for LaTeX table (.tex)")
    ap.add_argument("--dataset", type=str, default=None, help="Optional dataset filter")
    ap.add_argument("--methods", type=str, default=None,
                    help="Comma-separated method subset for comparison_table")
    ap.add_argument("--k-column", action="store_true", default=False,
                    help="Include k column in comparison_table")
    ap.add_argument("--delta-scale", type=float, default=None,
                    help="Filter to specific delta_scale value for comparison_table")
    ap.add_argument("--baseline-sweep-name", type=str, default=None,
                    help="Sweep name to load baseline/quantization from for reduction %%")
    ap.add_argument("--exclude-methods", type=str, default=None,
                    help="Comma-separated method names to exclude from scatter plot")
    ap.add_argument("--original-tz-value", type=float, default=None,
                    help=(
                        "For scatter: target zero-fraction value corresponding to the original "
                        "compression setting. This value is drawn at 50%% opacity and shown in "
                        "the opacity legend as 'Original compression'."
                    ))
    return ap


def main() -> None:
    args = build_parser().parse_args()

    results_root = Path(args.results_root)
    if not results_root.is_dir():
        raise SystemExit(f"Results root not found: {results_root}")

    sweep_names = [s.strip() for s in args.run_sweep_names.split(",")]

    df = _load_all_runs(results_root, sweep_names, dataset=args.dataset)

    methods_present = sorted(df["method"].unique())
    ds_display = ", ".join(sorted(set(df["dataset"].unique())))
    print(f"[data] {len(df)} rows, {len(methods_present)} methods: "
          f"{', '.join(_display_method(m) for m in methods_present)}")
    print(f"[data] datasets: {ds_display}")

    if args.type == "comparison_table":
        methods = [m.strip() for m in args.methods.split(",")] if args.methods else None
        extra_methods = [m for m in (methods or []) if m not in INTEGER_CODING_METHODS]
        raw_df = _load_all_runs_with_k(
            results_root, sweep_names,
            dataset=args.dataset,
            delta_scale=args.delta_scale,
            baseline_sweep_name=args.baseline_sweep_name,
            extra_methods=extra_methods or None,
        )
        tex = _build_comparison_table(
            raw_df, results_root, sweep_names,
            methods=methods,
            k_column=args.k_column,
            delta_scale=args.delta_scale,
        )
        out_path = Path(args.output_tex) if args.output_tex else (
            Path(args.output) if args.output else None
        )
        if out_path is None:
            raise SystemExit("--output-tex or --output required for comparison_table")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(tex, encoding="utf-8")
        print(f"[saved] {out_path}")

    elif args.type == "parameter_rounds":
        if args.output is None:
            raise SystemExit("--output required for parameter_rounds")
        out_path = Path(args.output)
        k_out_path, zf_out_path = _parameter_rounds_output_paths(out_path)

        fig_k = _build_k_rounds(results_root, sweep_names)
        k_out_path.parent.mkdir(parents=True, exist_ok=True)
        fig_k.savefig(k_out_path, dpi=200, bbox_inches="tight")
        print(f"[saved] {k_out_path}")
        plt.close(fig_k)

        fig_zf = _build_zero_fraction_rounds(results_root, sweep_names)
        zf_out_path.parent.mkdir(parents=True, exist_ok=True)
        fig_zf.savefig(zf_out_path, dpi=200, bbox_inches="tight")
        print(f"[saved] {zf_out_path}")
        plt.close(fig_zf)

    elif args.type == "uplink_rounds":
        fig = _build_uplink_rounds(df)
        if args.output is None:
            raise SystemExit("--output required for uplink_rounds")
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"[saved] {out_path}")
        plt.close(fig)

    elif args.type == "scatter":
        exclude_methods = [m.strip() for m in args.exclude_methods.split(",")] if args.exclude_methods else None
        fig = _build_scatter(
            df,
            exclude_methods=exclude_methods,
            original_tz_value=args.original_tz_value,
        )
        if args.output is None:
            raise SystemExit("--output required for scatter")
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"[saved] {out_path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
