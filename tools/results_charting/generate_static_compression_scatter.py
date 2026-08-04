from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 9,
})

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.results_charting.static_results_utils import (
    METHOD_DISPLAY_NAMES,
    METHOD_STYLE,
    STATIC_METHOD_ORDER,
    load_and_aggregate_runs,
)

Y_METRIC_OPTIONS = [
    "total_communication_reduction_percent",
    "average_communication_reduction_percent",
    "uplink_reduction_percent",
    "uplink_kib",
    "downlink_reduction_percent",
    "downlink_kib",
]

Y_LABELS = {
    "total_communication_reduction_percent": "Total communication reduction (%)",
    "average_communication_reduction_percent": "Average communication reduction (%)",
    "uplink_reduction_percent": "Uplink reduction (%)",
    "uplink_kib": "Mean uplink (KiB)",
    "downlink_reduction_percent": "Downlink reduction (%)",
    "downlink_kib": "Mean downlink (KiB)",
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generate publication-ready scatter plot of static compression performance."
    )
    ap.add_argument("--results-root", type=str, required=True, help="Path to results/runs directory")
    ap.add_argument("--run-sweep-name", type=str, required=True, help="Sweep name to filter runs")
    ap.add_argument("--output", type=str, required=True, help="Output file path (.pdf or .png)")
    ap.add_argument("--y-metric", type=str, required=True, choices=Y_METRIC_OPTIONS, help="Y-axis metric")
    ap.add_argument("--dataset", type=str, default=None, help="Optional dataset filter")
    ap.add_argument("--update-type", type=str, default=None, help="Optional update type filter")
    ap.add_argument("--methods", type=str, default=None, help="Comma-separated method subset")
    ap.add_argument("--title", type=str, default=None, help="Plot title override")
    ap.add_argument("--exclude-adaptive", action="store_true", default=True, help="Exclude adaptive methods (default: true)")
    ap.add_argument("--no-exclude-adaptive", action="store_false", dest="exclude_adaptive", help="Include adaptive methods")
    return ap


def _pareto_frontier_indices(
    df: pd.DataFrame, x_col: str, y_col: str
) -> list[int]:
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


def main() -> None:
    args = build_parser().parse_args()

    methods = args.methods.split(",") if args.methods else None

    summary = load_and_aggregate_runs(
        results_root=args.results_root,
        run_sweep_name=args.run_sweep_name,
        dataset=args.dataset,
        update_type=args.update_type,
        methods=methods,
        exclude_adaptive=args.exclude_adaptive,
    )

    has_codec_time = "mean_encode_time_s" in summary.columns
    if not has_codec_time:
        raise SystemExit(
            "Encode time column (mean_encode_time_s) is missing. "
            "Scatter plot requires codec time data."
        )

    ordered = pd.DataFrame({"method": [m for m in STATIC_METHOD_ORDER if m in summary["method"].values]})
    summary = ordered.merge(summary, on="method", how="left")

    summary["uplink_kib"] = summary["mean_uplink_bytes"] / 1024.0
    summary["downlink_kib"] = summary["mean_downlink_bytes"] / 1024.0

    summary["codec_time_ms"] = summary["mean_encode_time_s"] * 1000.0
    if "mean_downlink_encode_time_s" in summary.columns:
        summary["codec_time_ms"] += summary["mean_downlink_encode_time_s"] * 1000.0
    if "mean_decode_time_s" in summary.columns:
        summary["codec_time_ms"] += summary["mean_decode_time_s"] * 1000.0

    x_col = "codec_time_ms"
    y_col = args.y_metric

    fig, ax = plt.subplots(figsize=(8.0, 5.2))

    main_valid = []

    for _, row in summary.iterrows():
        method = str(row["method"])
        style = METHOD_STYLE.get(method, {"marker": "o", "color": "#333333"})
        display = METHOD_DISPLAY_NAMES.get(method, method)

        x_val = float(row[x_col])
        y_val = float(row[y_col])

        if math.isnan(x_val) or math.isnan(y_val):
            print(f"[skip] {method}: missing x or y value", file=sys.stderr)
            continue

        _plot_point(ax, x_val, y_val, style, zorder=5)

        main_valid.append({"method": method, "x": x_val, "y": y_val, "style": style, "display": display})

    # --- Pareto frontier ---
    if main_valid:
        pdf = pd.DataFrame(main_valid)
        pareto_idx = _pareto_frontier_indices(pdf, "x", "y")
        pareto_points = sorted(
            [pdf.iloc[i] for i in pareto_idx], key=lambda p: p["x"]
        )
        if len(pareto_points) >= 2:
            px = [p["x"] for p in pareto_points]
            py = [p["y"] for p in pareto_points]
            ax.plot(
                px, py,
                linestyle="--",
                color="gray",
                linewidth=1.0,
                alpha=0.5,
                dashes=(6, 3),
                zorder=2,
            )

    # --- Inset axes (zoomed to non-baseline, non-quantization methods) ---
    cluster_pts = [p for p in main_valid if p["method"] not in ("baseline", "quantization")]
    if cluster_pts:
        xs = [p["x"] for p in cluster_pts]
        ys = [p["y"] for p in cluster_pts]
        x_lo, x_hi = min(xs), max(xs)
        y_lo, y_hi = min(ys), max(ys)
        x_pad = max((x_hi - x_lo) * 0.05, 50.0)
        y_pad = max((y_hi - y_lo) * 0.05, 0.6)
        inset_xlim = (x_lo - x_pad, x_hi + x_pad)
        inset_ylim = (y_lo - y_pad, y_hi + y_pad)
    else:
        inset_xlim = (0, 1)
        inset_ylim = (0, 1)

    axins = ax.inset_axes([0.50, 0.10, 0.42, 0.42])

    INSET_LABEL_OFFSETS = {
        "elias_gamma": (8, 6),
        "elias_delta": (8, -8),
        "golomb_rice": (-8, 8),
        "exp_golomb": (8, -6),
        "leb2k": (-8, -8),
        "huffman": (8, -10),
    }

    for pt in main_valid:
        xv, yv = pt["x"], pt["y"]
        if xv < inset_xlim[0] or xv > inset_xlim[1]:
            continue
        if yv < inset_ylim[0] or yv > inset_ylim[1]:
            continue
        _plot_point(axins, xv, yv, pt["style"], zorder=5)
        offset = INSET_LABEL_OFFSETS.get(pt["method"], (6, 6))
        axins.annotate(
            pt["display"],
            xy=(xv, yv),
            xytext=offset,
            textcoords="offset points",
            fontsize=6,
            zorder=6,
        )

    axins.set_xlim(*inset_xlim)
    axins.set_ylim(*inset_ylim)
    axins.tick_params(axis="both", labelsize=7)
    axins.grid(True, alpha=0.3)

    ax.indicate_inset_zoom(axins, ec="0.75", linewidth=0.7, alpha=0.6)

    # --- Legend ---
    from matplotlib.lines import Line2D

    legend_handles = []
    for method in STATIC_METHOD_ORDER:
        if method not in {p["method"] for p in main_valid}:
            continue
        style = METHOD_STYLE.get(method, {"marker": "o", "color": "#333333"})
        display = METHOD_DISPLAY_NAMES.get(method, method)
        legend_handles.append(
            Line2D(
                [0], [0],
                marker=style["marker"],
                color=style["color"],
                markerfacecolor=style["color"],
                markeredgecolor="black",
                markeredgewidth=0.5,
                linestyle="None",
                markersize=8,
                label=display,
            )
        )
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        ncol=2,
        frameon=True,
        edgecolor="gray",
        framealpha=0.85,
    )

    # --- Labels ---
    ax.set_xlabel("Mean round codec time (ms)")
    ax.set_ylabel(Y_LABELS.get(y_col, y_col))

    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"[saved] {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
