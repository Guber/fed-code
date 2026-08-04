from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.results_charting.static_results_utils import (
    load_run_metadata,
    load_training_results,
    normalize_columns,
    resolve_run_dirs,
)


CURVE_STYLES = {
    "baseline": {
        "label": "Raw baseline",
        "color": "#202020",
        "linestyle": "-",
        "marker": "o",
    },
    "quant_delta": {
        "label": "8-bit quantization, delta updates",
        "color": "#0072B2",
        "linestyle": "-",
        "marker": "s",
    },
    "quant_full": {
        "label": "8-bit quantization, full updates",
        "color": "#D55E00",
        "linestyle": "--",
        "marker": "^",
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot five-seed accuracy trajectories for the raw baseline and "
            "8-bit quantized delta/full updates."
        )
    )
    parser.add_argument("--results-root", required=True, help="Path to results/runs")
    parser.add_argument("--delta-run", required=True, help="Timestamped delta sweep name")
    parser.add_argument("--full-run", required=True, help="Timestamped full sweep name")
    parser.add_argument("--dataset", required=True, help="Dataset filter, e.g. mnist or cifar10")
    parser.add_argument("--output", required=True, help="Output PDF, SVG, or PNG")
    parser.add_argument(
        "--expected-seeds",
        type=int,
        default=5,
        help="Required number of runs per curve (default: 5; use 0 to disable)",
    )
    parser.add_argument(
        "--baseline-source",
        choices=("delta", "full"),
        default="delta",
        help="Sweep supplying the single raw-baseline curve (default: delta)",
    )
    parser.add_argument("--title", default=None, help="Optional plot title")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def _load_method_runs(
    results_root: Path,
    sweep_name: str,
    dataset: str,
    method: str,
) -> list[pd.DataFrame]:
    runs: list[pd.DataFrame] = []
    for run_dir in resolve_run_dirs(results_root, sweep_name):
        metadata = load_run_metadata(run_dir)
        if metadata is None:
            continue
        if metadata.get("dataset") != dataset or metadata.get("method") != method:
            continue
        frame = load_training_results(run_dir)
        if frame is None or frame.empty:
            continue
        frame = normalize_columns(frame)
        if "round" not in frame.columns or "accuracy" not in frame.columns:
            raise SystemExit(f"Missing round/accuracy columns in {run_dir}")
        clean = frame.loc[:, ["round", "accuracy"]].copy()
        clean["round"] = pd.to_numeric(clean["round"], errors="coerce")
        clean["accuracy"] = pd.to_numeric(clean["accuracy"], errors="coerce")
        clean = clean.dropna().sort_values("round").drop_duplicates("round", keep="last")
        if not clean.empty:
            clean["seed"] = metadata.get("seed")
            clean["run_dir"] = str(run_dir)
            runs.append(clean)
    return runs


def _aggregate_curve(runs: list[pd.DataFrame], expected_seeds: int, label: str) -> pd.DataFrame:
    if expected_seeds and len(runs) != expected_seeds:
        raise SystemExit(
            f"{label}: expected {expected_seeds} seed runs, found {len(runs)}. "
            "Use --expected-seeds 0 to allow incomplete data."
        )
    if not runs:
        raise SystemExit(f"{label}: no matching runs found.")

    combined = pd.concat(runs, ignore_index=True)
    summary = (
        combined.groupby("round", as_index=False)["accuracy"]
        .agg(mean="mean", std=lambda values: values.std(ddof=1), count="count")
        .sort_values("round")
    )
    summary["std"] = summary["std"].fillna(0.0)

    # Stored experiment accuracies are percentages, but tolerate [0, 1] inputs.
    if summary["mean"].max() <= 1.5:
        summary["mean"] *= 100.0
        summary["std"] *= 100.0
    return summary


def main() -> None:
    args = build_parser().parse_args()
    results_root = Path(args.results_root)
    baseline_sweep = args.delta_run if args.baseline_source == "delta" else args.full_run

    specs = {
        "baseline": (baseline_sweep, "baseline"),
        "quant_delta": (args.delta_run, "quantization"),
        "quant_full": (args.full_run, "quantization"),
    }
    curves: dict[str, pd.DataFrame] = {}
    for curve_name, (sweep_name, method) in specs.items():
        runs = _load_method_runs(results_root, sweep_name, args.dataset, method)
        curves[curve_name] = _aggregate_curve(
            runs, args.expected_seeds, CURVE_STYLES[curve_name]["label"]
        )
        print(f"[loaded] {CURVE_STYLES[curve_name]['label']}: {len(runs)} seeds")

    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    for curve_name, curve in curves.items():
        style = CURVE_STYLES[curve_name]
        rounds = curve["round"].to_numpy()
        mean = curve["mean"].to_numpy()
        std = curve["std"].to_numpy()
        ax.plot(
            rounds,
            mean,
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.8,
            marker=style["marker"],
            markersize=3.0,
            markevery=max(1, len(curve) // 10),
        )
        ax.fill_between(
            rounds,
            mean - std,
            mean + std,
            color=style["color"],
            alpha=0.16,
            linewidth=0,
        )

    if args.title:
        ax.set_title(args.title)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(frameon=True, framealpha=0.9, fontsize=8.5, loc="lower right")
    ax.margins(x=0)
    fig.tight_layout()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {output}")


if __name__ == "__main__":
    main()
