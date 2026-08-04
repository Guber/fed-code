from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.results_charting.static_results_utils import (
    load_run_metadata,
    load_training_results,
    normalize_columns,
    resolve_run_dirs,
)

DATASET_DISPLAY_NAMES = {
    "mnist": "MNIST",
    "cifar10": "CIFAR-10",
    "femnist": "FEMNIST",
    "sent140": "Sent140",
    "shakespeare": "Shakespeare",
}


def _load_codeword_stats(run_dir: Path) -> pd.DataFrame | None:
    cw_files = sorted(run_dir.glob("uplink_codeword_stats_round_*.json"))
    if not cw_files:
        return None
    all_rows = []
    for f in cw_files:
        try:
            data = json.loads(f.read_text())
            if isinstance(data, list):
                all_rows.extend(data)
        except Exception:
            continue
    if not all_rows:
        return None
    return pd.DataFrame(all_rows)


def _load_run_zero_fraction(run_dir: Path) -> float | None:
    samples_path = run_dir / "delta_samples" / "u_samples.npz"
    if not samples_path.exists():
        return None
    try:
        values_u = np.load(samples_path)["u"]
    except (KeyError, OSError, ValueError):
        return None
    return float(np.mean(values_u == 0)) if values_u.size else None


def _load_delta_analysis_summary(results_root: Path) -> pd.DataFrame | None:
    analysis_root = results_root.parent / "analyze_delta_distribution"
    if not analysis_root.is_dir():
        return None
    ts_dirs = sorted(analysis_root.iterdir())
    dfs = []
    for d in ts_dirs:
        csv_path = d / "dataset_entropy_summary.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            if not df.empty:
                dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else None


def _match_zero_frac(
    delta_analysis: pd.DataFrame,
    dataset: str,
    delta_scale: float,
    num_bits: int | None = None,
) -> float | None:
    candidates = delta_analysis[
        (np.abs(delta_analysis["delta_scale"] - delta_scale) < 1e-12)
    ]
    if candidates.empty:
        return None
    candidates = candidates[
        candidates["dataset"].str.contains(dataset, case=False, na=False)
    ]
    if candidates.empty:
        return None
    if num_bits is not None and "num_bits" in candidates.columns:
        candidates = candidates[candidates["num_bits"] == num_bits]
        if candidates.empty:
            return None
    if "u_zero_frac" in candidates.columns:
        return float(candidates["u_zero_frac"].iloc[0])
    return None


def _display_dataset(name: str) -> str:
    return DATASET_DISPLAY_NAMES.get(name, name)


def _fmt_mean_std(
    mean: float, std: float, decimals: int, *, omit_zero: bool = True
) -> str:
    mean_text = f"{mean:.{decimals}f}"
    if pd.isna(std) or (omit_zero and round(float(std), decimals) == 0):
        return mean_text
    return f"{mean_text} ({float(std):.{decimals}f})"


def _flag_outliers(df: pd.DataFrame, dataset: str) -> list[str]:
    notes = []
    accs = df["final_accuracy"].dropna().values
    if len(accs) < 2:
        return notes
    max_acc = accs.max()
    for _, row in df.iterrows():
        acc = row.get("final_accuracy")
        if pd.notna(acc) and acc < max_acc - 10.0:
            notes.append(
                f"[outlier] {dataset}: delta_scale={float(row['delta_scale']):.6f} "
                f"accuracy={acc:.2f}% is >10pp below max ({max_acc:.2f}%)"
            )
    return notes


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Delta-scale sensitivity analysis for quantization."
    )
    ap.add_argument("--results-root", type=str, required=True)
    ap.add_argument("--run-sweep-name", type=str, required=True)
    ap.add_argument("--method", type=str, default="quantization")
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--bits", type=int, default=8,
                    help="Filter to this quantization bit-width (default: 8)")
    ap.add_argument("--output", type=str, default=None,
                    help="Output path for plot. If multiple datasets, used as prefix.")
    ap.add_argument("--output-tex", type=str, default=None,
                    help="Output path for LaTeX table (.tex)")
    ap.add_argument("--target-delta-scale", type=float, default=None,
                    help="Optional target delta scale to mark with a vertical line (default: not shown)")
    ap.add_argument("--uncertainty", choices=("std", "std-all"), default="std")
    args = ap.parse_args()

    results_root = Path(args.results_root)

    run_dirs = resolve_run_dirs(results_root, args.run_sweep_name)
    if not run_dirs:
        raise SystemExit(f"No run directories found for sweep {args.run_sweep_name}.")

    delta_analysis = _load_delta_analysis_summary(results_root)

    records: list[dict] = []
    for run_dir in run_dirs:
        meta = load_run_metadata(run_dir)
        if meta is None:
            continue
        if meta.get("method") != args.method:
            continue
        if args.dataset and meta.get("dataset") != args.dataset:
            continue

        num_bits = meta.get("num_bits")
        if num_bits != args.bits:
            continue

        ds = meta.get("delta_scale")
        if ds is None:
            continue

        df = load_training_results(run_dir)
        if df is None or df.empty:
            continue

        df = normalize_columns(df)

        if "uplink_bytes" not in df.columns:
            continue

        mean_ul = float(df["uplink_bytes"].mean())
        final_acc = None
        if "accuracy" in df.columns:
            df_sorted = df.sort_values("round")
            final_acc = float(df_sorted["accuracy"].iloc[-1])

        cw_df = _load_codeword_stats(run_dir)
        mean_cw_bits = None
        if cw_df is not None and "cw_mean_bits" in cw_df.columns:
            mean_cw_bits = float(cw_df["cw_mean_bits"].mean())

        zf = _load_run_zero_fraction(run_dir)
        if zf is None and delta_analysis is not None:
            zf = _match_zero_frac(
                delta_analysis, meta.get("dataset", ""), ds, num_bits=num_bits
            )

        records.append({
            "dataset": meta.get("dataset", ""),
            "delta_scale": ds,
            "num_bits": num_bits,
            "zero_fraction": zf,
            "mean_codeword_length": mean_cw_bits,
            "mean_uplink_bytes": mean_ul,
            "final_accuracy": final_acc,
        })

    if not records:
        raise SystemExit("No valid records found. Check method/bits/dataset filters.")

    df_raw = pd.DataFrame(records)

    group_keys = ["dataset", "delta_scale", "num_bits"]
    df_agg = (
        df_raw.groupby(group_keys, sort=False)
        .agg(
            num_runs=("final_accuracy", "count"),
            mean_uplink_bytes=("mean_uplink_bytes", "mean"),
            std_uplink_bytes=("mean_uplink_bytes", "std"),
            final_accuracy=("final_accuracy", "mean"),
            std_final_accuracy=("final_accuracy", "std"),
            mean_codeword_length=("mean_codeword_length", "mean"),
            std_codeword_length=("mean_codeword_length", "std"),
            zero_fraction=("zero_fraction", "mean"),
            std_zero_fraction=("zero_fraction", "std"),
        )
        .reset_index()
    )
    for col in (
        "std_uplink_bytes",
        "std_final_accuracy",
        "std_codeword_length",
        "std_zero_fraction",
    ):
        df_agg[col] = df_agg[col].fillna(0.0)
    df_agg = df_agg.sort_values(["dataset", "delta_scale"]).reset_index(drop=True)

    datasets = df_agg["dataset"].unique()
    out_prefix = Path(args.output) if args.output else None

    for ds_name in datasets:
        sub = df_agg[df_agg["dataset"] == ds_name]
        for n in _flag_outliers(sub, ds_name):
            print(n, file=sys.stderr)

    for ds_name in datasets:
        sub = df_agg[df_agg["dataset"] == ds_name]
        disp = _display_dataset(ds_name)
        print(f"\nDelta-scale sensitivity for {args.bits}-bit quantization on {disp}")
        print("=" * 110)
        print(f"{'delta_scale':>12}  {'zero_frac':>10}  {'cw_mean':>10}  {'uplink_kib':>12}  {'accuracy':>8}")
        print("-" * 110)
        for _, row in sub.iterrows():
            ds_str = f"{float(row['delta_scale']):.6f}"
            zf_str = f"{float(row['zero_fraction']):.4f}" if pd.notna(row.get("zero_fraction")) else "        --"
            cw_str = f"{float(row['mean_codeword_length']):.4f}" if pd.notna(row.get("mean_codeword_length")) else "         --"
            ub_kib = float(row["mean_uplink_bytes"]) / 1024.0
            acc_str = f"{float(row['final_accuracy']):.2f}" if pd.notna(row.get("final_accuracy")) else "      --"
            print(f"{ds_str:>12}  {zf_str:>10}  {cw_str:>10}  {ub_kib:>12.1f}  {acc_str:>8}")
        print("=" * 110)
    print(f"[total rows: {len(df_agg)}]")

    if args.output_tex:
        std_all = args.uncertainty == "std-all"
        tex_lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{Delta-scale measurements for {args.bits}-bit quantized delta "
            f"updates with {args.method.capitalize()} payload coding on "
            f"{_display_dataset(args.dataset or '')} over 20 communication rounds. Values "
            "report means across five random seeds, with sample standard deviations in "
            "parentheses.}",
            f"\\label{{tab:{args.run_sweep_name}-delta-scale}}",
            "\\small",
            "\\begin{tabular}{lrrrr}",
            "\\toprule",
            "Delta scale & Zero frac. & CW mean (bits) & Uplink (KiB) & Accuracy (\\%) \\\\",
            "\\midrule",
        ]
        for _, row in df_agg.iterrows():
            ds_val = float(row["delta_scale"])
            ds_str = f"{ds_val:.4f}".rstrip("0").rstrip(".")
            zf_str = _fmt_mean_std(float(row["zero_fraction"]), float(row["std_zero_fraction"]), 4, omit_zero=not std_all) if pd.notna(row.get("zero_fraction")) else "--"
            cw_str = _fmt_mean_std(float(row["mean_codeword_length"]), float(row["std_codeword_length"]), 4, omit_zero=not std_all) if pd.notna(row.get("mean_codeword_length")) else "--"
            ub_kib = float(row["mean_uplink_bytes"]) / 1024.0
            ub_std_kib = float(row["std_uplink_bytes"]) / 1024.0
            ub_str = _fmt_mean_std(ub_kib, ub_std_kib, 2, omit_zero=not std_all)
            acc_str = _fmt_mean_std(float(row["final_accuracy"]), float(row["std_final_accuracy"]), 2, omit_zero=not std_all) if pd.notna(row.get("final_accuracy")) else "--"
            tex_lines.append(f"{ds_str} & {zf_str} & {cw_str} & {ub_str} & {acc_str} \\\\")
        five_runs = bool((df_agg["num_runs"] == 5).all())
        note = (
            "Parentheses report sample standard deviations across the five runs."
            if five_runs and std_all
            else "Parentheses report sample standard deviations across the five runs "
            "(omitted where they round to 0.0)."
            if five_runs
            else
            "Parentheses report sample standard deviations across available runs "
            "(omitted where they round to 0.0)."
        )
        tex_lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            f"\\par\\scriptsize {note}",
            "\\end{table}",
        ])
        tex_path = Path(args.output_tex)
        tex_path.parent.mkdir(parents=True, exist_ok=True)
        tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
        print(f"[saved] {tex_path}")

    if out_prefix is None:
        return

    for ds_name in datasets:
        sub = df_agg[df_agg["dataset"] == ds_name].sort_values("delta_scale")
        disp = _display_dataset(ds_name)

        # Match the visual footprint of the delta-distribution plot:
        # - standard single-panel Matplotlib figure size
        # - default-like font sizes
        # - legend inside the axes, so it does not shrink the plotting area
        fig, ax1 = plt.subplots(1, 1, figsize=(6.4, 4.8))

        x = sub["delta_scale"].values
        acc = sub["final_accuracy"].values
        zf = sub["zero_fraction"].values

        color_acc = "#1f77b4"
        color_zf = "#d62728"

        ax1.plot(x, acc, marker="s", color=color_acc, linewidth=1.5, markersize=5, label="Accuracy")
        ax1.set_ylabel("Final accuracy (%)", fontsize=10, color=color_acc)
        ax1.set_xscale("log")
        ax1.grid(True, alpha=0.3, which="major")
        ax1.set_xlim(x.min() * 0.8, x.max() * 1.2)
        ax1.tick_params(axis="both", labelsize=10)
        ax1.tick_params(axis="y", labelcolor=color_acc)

        ax2 = ax1.twinx()
        ax2.plot(x, zf, marker="o", color=color_zf, linewidth=1.5, markersize=5, label="Zero fraction")
        ax2.set_ylabel("Zero fraction", fontsize=10, color=color_zf)
        ax2.tick_params(axis="both", labelsize=10)
        ax2.tick_params(axis="y", labelcolor=color_zf)

        ax1.set_xlabel("Delta scale", fontsize=10)

        if args.target_delta_scale is not None:
            ax1.axvline(
                x=args.target_delta_scale,
                color="gray",
                linestyle="--",
                linewidth=1.2,
                alpha=0.7,
                label=f"Target ({args.target_delta_scale})",
            )

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(
            lines1 + lines2,
            labels1 + labels2,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3 if args.target_delta_scale is not None else 2,
            frameon=True,
            fontsize=9,
            borderaxespad=0.0,
        )

        fig.tight_layout()
        if len(datasets) == 1:
            save_path = out_prefix
        else:
            save_path = out_prefix.with_stem(f"{out_prefix.stem}_{ds_name}")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0.08)
        print(f"[saved] {save_path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
