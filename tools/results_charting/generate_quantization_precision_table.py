from __future__ import annotations

import argparse
import sys
from pathlib import Path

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

DATASET_NAMES = {"mnist": "MNIST", "cifar10": "CIFAR-10"}


def _fmt_mean_std(
    mean: float, std: float, decimals: int, *, omit_zero: bool = True
) -> str:
    mean_text = f"{mean:.{decimals}f}"
    if pd.isna(std) or (omit_zero and round(float(std), decimals) == 0):
        return mean_text
    return f"{mean_text} ({float(std):.{decimals}f})"


def _load_precision_rows(
    results_root: Path,
    sweep_name: str,
    dataset: str,
    expected_runs: int,
) -> pd.DataFrame:
    records: list[dict] = []
    for run_dir in resolve_run_dirs(results_root, sweep_name):
        meta = load_run_metadata(run_dir)
        if meta is None:
            continue
        if meta.get("dataset") != dataset or meta.get("method") != "quantization":
            continue
        bits = meta.get("num_bits")
        if bits not in (8, 16):
            continue
        frame = load_training_results(run_dir)
        if frame is None or frame.empty:
            continue
        frame = normalize_columns(frame)
        if not {"round", "uplink_bytes", "accuracy"}.issubset(frame.columns):
            raise SystemExit(f"Missing round/uplink_bytes/accuracy columns in {run_dir}")
        ordered = frame.sort_values("round")
        records.append({
            "dataset": dataset,
            "num_bits": int(bits),
            "delta_scale": float(meta["delta_scale"]),
            "mean_uplink_bytes": float(ordered["uplink_bytes"].mean()),
            "final_accuracy": float(ordered["accuracy"].iloc[-1]),
        })

    if not records:
        raise SystemExit(f"No 8/16-bit quantization runs found in {sweep_name}.")
    raw = pd.DataFrame(records)
    grouped = (
        raw.groupby(["dataset", "num_bits", "delta_scale"], as_index=False)
        .agg(
            num_runs=("final_accuracy", "count"),
            mean_uplink_bytes=("mean_uplink_bytes", "mean"),
            std_uplink_bytes=("mean_uplink_bytes", "std"),
            mean_final_accuracy=("final_accuracy", "mean"),
            std_final_accuracy=("final_accuracy", "std"),
        )
        .sort_values("num_bits")
    )
    grouped[["std_uplink_bytes", "std_final_accuracy"]] = grouped[
        ["std_uplink_bytes", "std_final_accuracy"]
    ].fillna(0.0)
    if expected_runs and not (grouped["num_runs"] == expected_runs).all():
        counts = ", ".join(
            f"{int(row.num_bits)}-bit={int(row.num_runs)}"
            for row in grouped.itertuples()
        )
        raise SystemExit(
            f"{dataset}: expected {expected_runs} runs per precision, found {counts}."
        )
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a combined MNIST/CIFAR-10 8-bit versus 16-bit LaTeX table."
    )
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--mnist-run", required=True, help="Timestamped MNIST sweep")
    parser.add_argument("--cifar-run", required=True, help="Timestamped CIFAR-10 sweep")
    parser.add_argument("--output", required=True, help="Output .tex path")
    parser.add_argument("--expected-runs", type=int, default=5)
    parser.add_argument(
        "--uncertainty",
        choices=("std", "std-all"),
        default="std",
        help="Show sample standard deviations; std-all also prints values that round to zero.",
    )
    args = parser.parse_args()

    root = Path(args.results_root)
    summary = pd.concat([
        _load_precision_rows(root, args.mnist_run, "mnist", args.expected_runs),
        _load_precision_rows(root, args.cifar_run, "cifar10", args.expected_runs),
    ], ignore_index=True)

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Uplink payload size and final model accuracy for 8-bit and 16-bit "
        "quantized delta updates on MNIST and CIFAR-10. Values report means across five "
        "random seeds, with sample standard deviations in parentheses.}",
        "\\label{tab:quantization-precision-mnist-cifar}",
        "\\small",
        "\\setlength{\\tabcolsep}{5pt}",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Dataset & Precision & Delta scale & Uplink (KiB) & Accuracy (\\%) \\\\",
        "\\midrule",
    ]
    std_all = args.uncertainty == "std-all"
    for row in summary.itertuples():
        uplink = _fmt_mean_std(
            row.mean_uplink_bytes / 1024.0,
            row.std_uplink_bytes / 1024.0,
            2 if std_all else 1,
            omit_zero=not std_all,
        )
        accuracy = _fmt_mean_std(
            row.mean_final_accuracy,
            row.std_final_accuracy,
            2 if std_all else 3,
            omit_zero=not std_all,
        )
        scale = f"{row.delta_scale:.4f}".rstrip("0").rstrip(".")
        lines.append(
            f"{DATASET_NAMES.get(row.dataset, row.dataset)} & {row.num_bits}-bit "
            f"& {scale} & {uplink} & {accuracy} \\\\"
        )
    five_runs = bool((summary["num_runs"] == 5).all())
    note = (
        "Parentheses report sample standard deviations across the five runs."
        if five_runs and std_all
        else
        "Parentheses report sample standard deviations across the five runs "
        "(omitted where they round to 0.0)."
        if five_runs
        else
        "Parentheses report sample standard deviations across available runs "
        "(omitted where they round to 0.0)."
    )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        f"\\par\\scriptsize {note}",
        "\\end{table}",
    ])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {output}")


if __name__ == "__main__":
    main()
