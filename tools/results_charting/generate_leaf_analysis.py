from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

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

DATASET_DISPLAY_NAMES = {
    "leaf:femnist": "FEMNIST",
    "leaf:sent140": "Sent140",
    "leaf:shakespeare": "Shakespeare",
    "femnist": "FEMNIST",
    "sent140": "Sent140",
    "shakespeare": "Shakespeare",
}


def _display_dataset(name: str) -> str:
    return DATASET_DISPLAY_NAMES.get(name, name)


def _display_method(name: str) -> str:
    return METHOD_DISPLAY_NAMES.get(name, name)


def _method_style(name: str) -> dict:
    return METHOD_STYLE.get(name, {"marker": "o", "color": "#333333"})


def load_leaf_runs(
    results_root: str | Path,
    run_sweep_name: str,
    dataset: str | None = None,
    methods: list[str] | None = None,
    exclude_adaptive: bool = True,
) -> pd.DataFrame:
    results_root = Path(results_root)
    if not results_root.is_dir():
        raise SystemExit(f"Results root not found: {results_root}")

    run_dirs = discover_run_dirs(results_root, run_sweep_name)
    if not run_dirs:
        raise SystemExit(f"No run folders matched run_sweep_name={run_sweep_name!r} in {results_root}")

    all_frames: list[pd.DataFrame] = []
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
    if exclude_adaptive:
        df = df[~df["method"].isin(ADAPTIVE_METHODS)]
    if methods:
        df = df[df["method"].isin(methods)]

    required = {"round", "uplink_bytes"}
    if not required.issubset(set(df.columns)):
        raise SystemExit(
            f"Required columns missing: {required - set(df.columns)}. "
            "LEAF training_results.csv should have UplinkBytesAvg."
        )

    return df


def _style_sort_key(method: str) -> int:
    try:
        return STATIC_METHOD_ORDER.index(method)
    except ValueError:
        return len(STATIC_METHOD_ORDER)


def _build_box_plot(
    ax: plt.Axes,
    df: pd.DataFrame,
) -> None:
    methods_in_data = sorted(df["method"].unique(), key=_style_sort_key)
    if not methods_in_data:
        return

    groups: list[pd.Series] = []
    labels: list[str] = []
    colors: list[str] = []

    for m in methods_in_data:
        vals = df[df["method"] == m]["uplink_bytes"].dropna() / 1024.0
        if vals.empty:
            continue
        groups.append(vals)
        labels.append(_display_method(m))
        colors.append(_method_style(m)["color"])

    if not groups:
        return

    bp = ax.boxplot(
        groups,
        tick_labels=labels,
        patch_artist=True,
        showmeans=False,
        meanline=False,
        medianprops={"color": "black", "linewidth": 1.2},
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
        widths=0.6,
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel("Per-round uplink (KiB)", fontsize=11)
    ax.tick_params(labelsize=9)
    ax.grid(True, axis="y", alpha=0.3)


def _build_line_plot(
    ax: plt.Axes,
    df: pd.DataFrame,
) -> None:
    if "accuracy" not in df.columns:
        ax.text(
            0.5, 0.5, "No accuracy data available",
            transform=ax.transAxes, ha="center", va="center", fontsize=11,
        )
        ax.set_ylabel("Accuracy (%)", fontsize=11)
        return

    methods_in_data = sorted(df["method"].unique(), key=_style_sort_key)

    for m in methods_in_data:
        sub = df[df["method"] == m].copy()
        style = _method_style(m)
        display = _display_method(m)

        grouped = sub.groupby("round")["accuracy"].agg(["mean", "std", "count"])
        grouped = grouped.sort_index()
        rounds = grouped.index.values
        means = grouped["mean"].values
        stds = grouped["std"].values
        stds = np.where(pd.isna(stds) | (grouped["count"] < 2), 0.0, stds)

        ax.plot(
            rounds, means,
            marker=style["marker"],
            color=style["color"],
            markerfacecolor=style["color"],
            markeredgecolor="black",
            markeredgewidth=0.4,
            linestyle="-",
            linewidth=1.2,
            markersize=5,
            label=display,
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

    ax.set_xlabel("Round", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.tick_params(labelsize=9)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")


def _build_dataset_comparison(
    df: pd.DataFrame,
) -> plt.Figure | None:
    datasets = sorted(df["dataset"].unique())
    if len(datasets) < 2:
        return None

    methods_in_data = sorted(
        set(df["method"].unique()) & set(STATIC_METHOD_ORDER),
        key=_style_sort_key,
    )
    if not methods_in_data:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    n_ds = len(datasets)
    n_m = len(methods_in_data)
    bar_width = 0.8 / n_m
    x = np.arange(n_ds)

    has_accuracy = "accuracy" in df.columns

    for mi, m in enumerate(methods_in_data):
        style = _method_style(m)
        display = _display_method(m)
        offset = (mi - (n_m - 1) / 2) * bar_width

        acc_vals = []
        ul_vals = []
        for ds_name in datasets:
            sub = df[(df["method"] == m) & (df["dataset"] == ds_name)]
            ul_vals.append(float(sub["uplink_bytes"].mean()) / 1024.0)
            if has_accuracy:
                acc_vals.append(float(sub["accuracy"].mean()))
            else:
                acc_vals.append(0.0)

        ax1.bar(
            x + offset, ul_vals, bar_width,
            color=style["color"], alpha=0.8, edgecolor="black", linewidth=0.4,
            label=display,
        )
        if has_accuracy:
            ax2.bar(
                x + offset, acc_vals, bar_width,
                color=style["color"], alpha=0.8, edgecolor="black", linewidth=0.4,
                label=display,
            )

    ds_labels = [_display_dataset(d) for d in datasets]
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_labels, fontsize=10)
    ax1.set_ylabel("Mean uplink (KiB)", fontsize=11)
    ax1.tick_params(labelsize=9)
    ax1.grid(True, axis="y", alpha=0.3)

    if has_accuracy:
        ax2.set_xticks(x)
        ax2.set_xticklabels(ds_labels, fontsize=10)
        ax2.set_ylabel("Mean accuracy (%)", fontsize=11)
        ax2.tick_params(labelsize=9)
        ax2.grid(True, axis="y", alpha=0.3)
        handles, labels = ax2.get_legend_handles_labels()
    else:
        handles, labels = ax1.get_legend_handles_labels()

    fig.legend(
        handles, labels, loc="lower center",
        ncol=min(n_m, 4), fontsize=8, frameon=True,
    )
    fig.subplots_adjust(bottom=0.20)
    fig.tight_layout(rect=[0, 0.12, 1, 1])

    return fig


def _build_tex_table(df: pd.DataFrame) -> str:
    methods_in_data = sorted(
        set(df["method"].unique()) & set(STATIC_METHOD_ORDER),
        key=_style_sort_key,
    )
    datasets = sorted(df["dataset"].unique())
    has_accuracy = "accuracy" in df.columns

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{LEAF dataset compression performance.}",
        "\\label{tab:leaf-compression}",
        "\\small",
    ]

    if has_accuracy:
        col_spec = "l" + "r" * len(datasets) + "r"
        header = "Method"
        for d in datasets:
            header += f" & {_display_dataset(d)} uplink (KiB)"
        header += " & Acc. (\\%) \\\\"
        lines.append("\\begin{tabular}{" + col_spec + "}")
        lines.append("\\toprule")
        lines.append(header)
        lines.append("\\midrule")

        for m in methods_in_data:
            row = _display_method(m)
            acc_val = None
            for ds_name in datasets:
                sub = df[(df["method"] == m) & (df["dataset"] == ds_name)]
                ul_kib = float(sub["uplink_bytes"].mean()) / 1024.0
                row += f" & {ul_kib:.1f}"
                if has_accuracy and acc_val is None:
                    acc_val = float(sub["accuracy"].mean())
            if has_accuracy and acc_val is not None:
                row += f" & {acc_val:.2f}"
            row += " \\\\"
            lines.append(row)
    else:
        col_spec = "l" + "r" * len(datasets)
        header = "Method"
        for d in datasets:
            header += f" & {_display_dataset(d)} uplink (KiB)"
        header += " \\\\"
        lines.append("\\begin{tabular}{" + col_spec + "}")
        lines.append("\\toprule")
        lines.append(header)
        lines.append("\\midrule")

        for m in methods_in_data:
            row = _display_method(m)
            for ds_name in datasets:
                sub = df[(df["method"] == m) & (df["dataset"] == ds_name)]
                ul_kib = float(sub["uplink_bytes"].mean()) / 1024.0
                row += f" & {ul_kib:.1f}"
            row += " \\\\"
            lines.append(row)

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generate LEAF dataset analysis figures for FL compression."
    )
    ap.add_argument("--results-root", type=str, required=True)
    ap.add_argument("--run-sweep-name", type=str, required=True)
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--methods", type=str, default=None,
                    help="Comma-separated method subset")
    ap.add_argument("--exclude-adaptive", action="store_true", default=True)
    ap.add_argument("--no-exclude-adaptive", action="store_false",
                    dest="exclude_adaptive")
    ap.add_argument("--output", type=str, default=None,
                    help="Output path for figure (.pdf/.png)")
    ap.add_argument("--output-tex", type=str, default=None,
                    help="Output path for LaTeX table (.tex)")
    ap.add_argument("--no-box", action="store_true",
                    help="Skip box plot")
    ap.add_argument("--no-line", action="store_true",
                    help="Skip line plot")
    ap.add_argument("--title", type=str, default=None,
                    help="Plot title override")
    return ap


def main() -> None:
    args = build_parser().parse_args()

    methods = args.methods.split(",") if args.methods else None

    df = load_leaf_runs(
        results_root=args.results_root,
        run_sweep_name=args.run_sweep_name,
        dataset=args.dataset,
        methods=methods,
        exclude_adaptive=args.exclude_adaptive,
    )

    methods_present = sorted(df["method"].unique(), key=_style_sort_key)
    ds_display = (
        _display_dataset(args.dataset)
        if args.dataset
        else ", ".join(sorted(set(df["dataset"].unique())))
    )
    print(f"[data] {len(df)} rows, {len(methods_present)} methods: "
          f"{', '.join(_display_method(m) for m in methods_present)}")
    print(f"[data] datasets: {ds_display}")
    print(f"[data] rounds: {int(df['round'].min())} - {int(df['round'].max())}")

    if args.output_tex:
        tex = _build_tex_table(df)
        tex_path = Path(args.output_tex)
        tex_path.parent.mkdir(parents=True, exist_ok=True)
        tex_path.write_text(tex, encoding="utf-8")
        print(f"[saved] {tex_path}")

    if args.output is None:
        datasets = sorted(df["dataset"].unique())
        if len(datasets) >= 2:
            fig = _build_dataset_comparison(df)
            if fig is not None:
                plt.show()
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    datasets = sorted(df["dataset"].unique())
    is_multi = len(datasets) >= 2

    if is_multi:
        fig = _build_dataset_comparison(df)
        if fig is not None:
            save_path = out_path.with_stem(f"{out_path.stem}_comparison")
            fig.savefig(save_path, dpi=200, bbox_inches="tight")
            print(f"[saved] {save_path}")
            plt.close(fig)
        box_line_path = out_path.with_stem(f"{out_path.stem}_box_line")
    else:
        box_line_path = out_path

    if args.no_box and args.no_line:
        return

    n_subplots = (0 if args.no_box else 1) + (0 if args.no_line else 1)
    if n_subplots == 0:
        return

    if n_subplots == 1:
        fig, ax = plt.subplots(figsize=(8, 5))
        if not args.no_box:
            _build_box_plot(ax, df)
        else:
            _build_line_plot(ax, df)
        if args.title:
            ax.set_title(args.title, fontsize=13)
        else:
            ax.set_title(
                f"{ds_display}: LEAF compression analysis",
                fontsize=13,
            )
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        _build_box_plot(ax1, df)
        _build_line_plot(ax2, df)
        if args.title:
            fig.suptitle(args.title, fontsize=13)
        else:
            fig.suptitle(
                f"{ds_display}: LEAF compression analysis",
                fontsize=13,
            )

    fig.tight_layout()
    fig.savefig(box_line_path, dpi=200, bbox_inches="tight")
    print(f"[saved] {box_line_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
