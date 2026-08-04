from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.results_charting.static_results_utils import (
    METHOD_DISPLAY_NAMES,
    STATIC_METHOD_ORDER,
    load_and_aggregate_runs,
)

ACCURACY_DATASETS = {"mnist", "cifar10", "cifar-10", "femnist"}


def _resolve_metric_col(summary: pd.DataFrame, dataset: str | None) -> tuple[str | None, str, str]:
    ds = (dataset or "").lower()
    col = None
    met_label = "Final metric"
    delta_label = "$\\Delta$ vs quant."

    if ds in ACCURACY_DATASETS and "mean_final_accuracy" in summary.columns:
        col = "mean_final_accuracy"
        met_label = "Final acc."
        delta_label = "$\\Delta$ acc."
    elif "mean_final_loss" in summary.columns:
        col = "mean_final_loss"
        met_label = "Final loss"
        delta_label = "$\\Delta$ loss"
    elif "mean_final_perplexity" in summary.columns:
        col = "mean_final_perplexity"
        met_label = "Final ppl."
        delta_label = "$\\Delta$ ppl."

    return col, met_label, delta_label


def _fmt_metric(val: float, metric_col: str) -> str:
    if metric_col == "mean_final_accuracy":
        return f"{val:.2f}"
    if abs(val) < 1:
        return f"{val:.3f}"
    return f"{val:.2f}"


def _fmt_delta(val: float) -> str:
    return f"{val:+.2f}"


def _fmt_mean_std(
    mean: float, std: float, decimals: int = 1, signed: bool = False,
    omit_zero: bool = True,
) -> str:
    """Format uncertainty compactly as mean (sample standard deviation)."""
    sign = "+" if signed else ""
    mean_text = f"{mean:{sign}.{decimals}f}"
    if not math.isfinite(std):
        return f"{mean_text} (--)"
    if omit_zero and round(std, decimals) == 0:
        return mean_text
    return f"{mean_text} ({std:.{decimals}f})"


def _ratio_reduction_std(numerator: float, numerator_std: float,
                         denominator: float, denominator_std: float) -> float:
    """First-order uncertainty for 100 * (1 - numerator / denominator)."""
    if denominator == 0:
        return float("nan")
    return 100.0 * math.sqrt(
        (numerator_std / denominator) ** 2
        + (numerator * denominator_std / denominator ** 2) ** 2
    )


def _difference_std(left_std: float, right_std: float) -> float:
    """Uncertainty of a difference, assuming independent seed estimates."""
    return math.sqrt(left_std ** 2 + right_std ** 2)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generate LaTeX table of static compression performance."
    )
    ap.add_argument("--results-root", type=str, required=True, help="Path to results/runs directory")
    ap.add_argument("--run-sweep-name", type=str, help="Sweep name to filter runs")
    ap.add_argument("--delta-run", type=str, help="Delta-update sweep name for a combined table")
    ap.add_argument("--full-run", type=str, help="Full-update sweep name for a combined table")
    ap.add_argument("--combined", action="store_true", help="Emit one grouped delta + full table")
    ap.add_argument("--output", type=str, required=True, help="Output .tex file path")
    ap.add_argument("--dataset", type=str, default=None, help="Optional dataset filter")
    ap.add_argument("--update-type", type=str, default=None, help="Optional update type filter")
    ap.add_argument("--methods", type=str, default=None, help="Comma-separated method subset")
    ap.add_argument("--exclude-adaptive", action="store_true", default=True, help="Exclude adaptive methods (default: true)")
    ap.add_argument("--no-exclude-adaptive", action="store_false", dest="exclude_adaptive", help="Include adaptive methods")
    ap.add_argument(
        "--uncertainty", choices=("none", "std", "std-all"), default="none",
        help="Show uncertainty across runs/seeds (sample standard deviation)",
    )
    ap.add_argument(
        "--layout", choices=("wide", "two-row"), default="wide",
        help="Combined-table layout; two-row uses a compact five-column format",
    )
    return ap


def _load_summary(args: argparse.Namespace, sweep_name: str, update_type: str | None) -> pd.DataFrame:
    methods = args.methods.split(",") if args.methods else None
    summary = load_and_aggregate_runs(
        results_root=args.results_root,
        run_sweep_name=sweep_name,
        dataset=args.dataset,
        update_type=update_type,
        methods=methods,
        exclude_adaptive=args.exclude_adaptive,
    )
    ordered = pd.DataFrame({"method": [m for m in STATIC_METHOD_ORDER if m in summary["method"].values]})
    return ordered.merge(summary, on="method", how="left")


def _combined_rows(
    summary: pd.DataFrame, metric_col: str | None, show_std: bool, layout: str,
    show_zero_std: bool = False,
) -> list[str]:
    rows: list[str] = []
    indexed = summary.set_index("method")
    if "baseline" not in indexed.index or "quantization" not in indexed.index:
        raise SystemExit("Combined tables require baseline and quantization rows in both sweeps.")
    baseline = indexed.loc["baseline"]
    quant = indexed.loc["quantization"]

    def value(row: pd.Series, col: str, default: float = 0.0) -> float:
        raw = row.get(col, default)
        return default if pd.isna(raw) else float(raw)

    for method, row in indexed.iterrows():
        display = METHOD_DISPLAY_NAMES.get(method, method)
        if method == "quantization":
            display = "8b Quant."

        ukib = value(row, "mean_uplink_bytes") / 1024.0
        dkib = value(row, "mean_downlink_bytes") / 1024.0
        ured = value(row, "uplink_reduction_percent")
        dred = value(row, "downlink_reduction_percent")
        ustd = value(row, "std_uplink_bytes") / 1024.0
        dstd = value(row, "std_downlink_bytes") / 1024.0
        bustd = value(baseline, "std_uplink_bytes") / 1024.0
        bdstd = value(baseline, "std_downlink_bytes") / 1024.0
        ured_std = _ratio_reduction_std(ukib, ustd, value(baseline, "mean_uplink_bytes") / 1024.0, bustd)
        dred_std = _ratio_reduction_std(dkib, dstd, value(baseline, "mean_downlink_bytes") / 1024.0, bdstd)

        if show_std:
            decimals = 2 if show_zero_std else 1
            up_cell = f"{_fmt_mean_std(ukib, ustd, decimals, omit_zero=not show_zero_std)}/{_fmt_mean_std(ured, ured_std, decimals, omit_zero=not show_zero_std)}"
            down_cell = f"{_fmt_mean_std(dkib, dstd, decimals, omit_zero=not show_zero_std)}/{_fmt_mean_std(dred, dred_std, decimals, omit_zero=not show_zero_std)}"
        else:
            up_cell = f"{ukib:.1f}/{ured:.1f}"
            down_cell = f"{dkib:.1f}/{dred:.1f}"

        baseline_enc = value(baseline, "mean_encode_time_s")
        baseline_dec = value(baseline, "mean_decode_time_s")
        if method == "baseline":
            q_up = q_down = quality = "--"
            zero = "0.00 (0.00)" if show_zero_std else "0.0"
            enc = dec = zero
        else:
            qu = 100.0 * (1.0 - ukib / (value(quant, "mean_uplink_bytes") / 1024.0))
            qd = 100.0 * (1.0 - dkib / (value(quant, "mean_downlink_bytes") / 1024.0))
            qu_std = _ratio_reduction_std(ukib, ustd, value(quant, "mean_uplink_bytes") / 1024.0,
                                           value(quant, "std_uplink_bytes") / 1024.0)
            qd_std = _ratio_reduction_std(dkib, dstd, value(quant, "mean_downlink_bytes") / 1024.0,
                                           value(quant, "std_downlink_bytes") / 1024.0)
            decimals = 2 if show_zero_std else 1
            q_up = _fmt_mean_std(qu, qu_std, decimals, omit_zero=not show_zero_std) if show_std else f"{qu:.1f}"
            q_down = _fmt_mean_std(qd, qd_std, decimals, omit_zero=not show_zero_std) if show_std else f"{qd:.1f}"

            enc_delta = 1000.0 * (value(row, "mean_encode_time_s") - baseline_enc)
            dec_delta = 1000.0 * (value(row, "mean_decode_time_s") - baseline_dec)
            enc_std = 1000.0 * _difference_std(
                value(row, "std_encode_time_s"), value(baseline, "std_encode_time_s")
            )
            dec_std = 1000.0 * _difference_std(
                value(row, "std_decode_time_s"), value(baseline, "std_decode_time_s")
            )
            decimals = 2 if show_zero_std else 1
            enc = _fmt_mean_std(enc_delta, enc_std, decimals, signed=True, omit_zero=not show_zero_std) if show_std else f"{enc_delta:+.1f}"
            dec = _fmt_mean_std(dec_delta, dec_std, decimals, signed=True, omit_zero=not show_zero_std) if show_std else f"{dec_delta:+.1f}"

            if metric_col and not pd.isna(row.get(metric_col)) and not pd.isna(baseline.get(metric_col)):
                metric_delta = value(row, metric_col) - value(baseline, metric_col)
                std_col = metric_col.replace("mean_", "std_")
                metric_std = _difference_std(value(row, std_col), value(baseline, std_col))
                quality = _fmt_mean_std(metric_delta, metric_std, decimals=2, signed=True, omit_zero=not show_zero_std) if show_std else _fmt_delta(metric_delta)
            else:
                quality = "--"

        if layout == "two-row":
            rows.append(f"{display} & {up_cell} & {q_up} & {down_cell} & {q_down} \\\\")
            rows.append(
                f"\\quad\\scriptsize Runtime/quality"
                f" & $\\Delta t_{{\\mathrm{{enc}}}}$: {enc}"
                f" & $\\Delta t_{{\\mathrm{{dec}}}}$: {dec}"
                f" & $\\Delta$ acc.: {quality} & \\\\"
            )
        else:
            rows.append(f"{display} & {up_cell} & {q_up} & {down_cell} & {q_down} & {enc} & {dec} & {quality} \\\\")
    return rows


def _write_combined(args: argparse.Namespace) -> None:
    if not args.delta_run or not args.full_run:
        raise SystemExit("--combined requires both --delta-run and --full-run.")
    delta = _load_summary(args, args.delta_run, None)
    full = _load_summary(args, args.full_run, None)
    metric_col, _, delta_label = _resolve_metric_col(delta, args.dataset)
    delta_unit = " (pp)" if metric_col == "mean_final_accuracy" else ""
    show_std = args.uncertainty in ("std", "std-all")
    show_zero_std = args.uncertainty == "std-all"
    dataset = args.dataset or "run sweeps"
    dataset_display = {"mnist": "MNIST", "cifar10": "CIFAR-10", "leaf:femnist": "FEMNIST"}.get(dataset, dataset)
    if args.layout == "two-row":
        col_spec = "lrrrr"
        num_cols = 5
        header = (
            "Method & Up (KiB/red. \\%) & $Q_{\\mathrm{up}}$ (\\%)"
            " & Down (KiB/red. \\%) & $Q_{\\mathrm{down}}$ (\\%) "
        )
    else:
        col_spec = "lrrrrrrr"
        num_cols = 8
        header = (
            "Method & Up (KiB/red. \\%) & $Q_{\\mathrm{up}}$ (\\%)"
            " & Down (KiB/red. \\%) & $Q_{\\mathrm{down}}$ (\\%)"
            " & $\\Delta t_{\\mathrm{enc}}$ (ms)"
            " & $\\Delta t_{\\mathrm{dec}}$ (ms) & " + delta_label + delta_unit + " "
        )
    lines = [
        "\\begin{table}[htbp]", "\\centering",
        f"\\caption{{Static compression performance and final model quality on {dataset_display} for delta and full updates."
        + (" Values report means across five random seeds, with sample standard deviations in parentheses." if show_std else "")
        + "}",
        f"\\label{{tab:static-compression-{dataset.lower()}-delta-full}}", "\\small",
        "\\setlength{\\tabcolsep}{2.5pt}", "\\resizebox{\\linewidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}", "\\toprule",
        header + "\\\\",
        "\\midrule", f"\\multicolumn{{{num_cols}}}{{l}}{{\\textit{{Delta updates}}}} " + "\\\\", "\\midrule",
        *_combined_rows(delta, metric_col, show_std, args.layout, show_zero_std),
        "\\midrule", f"\\multicolumn{{{num_cols}}}{{l}}{{\\textit{{Full updates}}}} " + "\\\\", "\\midrule",
        *_combined_rows(full, metric_col, show_std, args.layout, show_zero_std),
        "\\bottomrule", "\\end{tabular}", "}",
        "\\par\\scriptsize Parentheses report sample standard deviations across seeds."
        if show_zero_std else
        "\\par\\scriptsize Parentheses report sample standard deviations across seeds (omitted where they round to 0.0).",
        "\\end{table}",
    ]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {out_path}")


def main() -> None:
    args = build_parser().parse_args()

    if args.combined:
        _write_combined(args)
        return
    if not args.run_sweep_name:
        raise SystemExit("--run-sweep-name is required unless --combined is used.")

    methods = args.methods.split(",") if args.methods else None

    summary = load_and_aggregate_runs(
        results_root=args.results_root,
        run_sweep_name=args.run_sweep_name,
        dataset=args.dataset,
        update_type=args.update_type,
        methods=methods,
        exclude_adaptive=args.exclude_adaptive,
    )

    ordered = pd.DataFrame({"method": [m for m in STATIC_METHOD_ORDER if m in summary["method"].values]})
    summary = ordered.merge(summary, on="method", how="left")

    has_encode = "mean_encode_time_s" in summary.columns
    has_decode = "mean_decode_time_s" in summary.columns

    summary["uplink_kib"] = summary["mean_uplink_bytes"] / 1024.0
    summary["downlink_kib"] = summary["mean_downlink_bytes"] / 1024.0
    summary["enc_ms"] = summary["mean_encode_time_s"] * 1000.0 if has_encode else float("nan")
    summary["dec_ms"] = summary["mean_decode_time_s"] * 1000.0 if has_decode else float("nan")

    if not has_encode:
        print("[warning] Encode time column not found; writing '--' for Enc. ms", file=sys.stderr)
    if not has_decode:
        print("[warning] Decode time column not found; writing '--' for Dec. ms", file=sys.stderr)

    metric_col, met_label, delta_label = _resolve_metric_col(summary, args.dataset)

    quant_metric = None
    quant_metric_std = 0.0
    if metric_col and "quantization" in summary["method"].values:
        val = summary.loc[summary["method"] == "quantization", metric_col]
        if not val.empty and not pd.isna(val.iloc[0]):
            quant_metric = float(val.iloc[0])
            std_col = metric_col.replace("mean_", "std_")
            std_val = summary.loc[summary["method"] == "quantization", std_col]
            if not std_val.empty and not pd.isna(std_val.iloc[0]):
                quant_metric_std = float(std_val.iloc[0])

    if metric_col and not quant_metric and "quantization" in summary["method"].values:
        print(f"[warning] metric column '{metric_col}' exists but quantization row has no value; all deltas will be '--'", file=sys.stderr)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_str = args.dataset or "run sweep"
    update_str = f" using {args.update_type} updates" if args.update_type else ""
    caption = f"Static compression performance and final model quality on {dataset_str}{update_str}."
    if not args.dataset:
        caption = f"Static compression performance and final model quality for run sweep \\texttt{{{args.run_sweep_name}}}."
    label_parts = [p for p in [args.run_sweep_name, args.dataset, args.update_type] if p]
    label = f"tab:{'-'.join(label_parts)}-static-compression"

    num_data_cols = 4 + (2 if metric_col else 0)
    col_spec = "l" + "r" * num_data_cols

    lines: list[str] = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\small")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")
    header = "Method & Uplink KiB / red. \\% & Downlink KiB / red. \\% & Enc. ms & Dec. ms"
    if metric_col:
        header += f" & {met_label} & {delta_label}"
    lines.append(header + " \\\\")
    lines.append("\\midrule")

    show_std = args.uncertainty in ("std", "std-all")
    show_zero_std = args.uncertainty == "std-all"
    std_decimals = 2 if show_zero_std else 1
    baseline = summary.loc[summary["method"] == "baseline"].iloc[0]

    for _, row in summary.iterrows():
        method = str(row["method"])
        display = METHOD_DISPLAY_NAMES.get(method, method)

        ukib = float(row["uplink_kib"])
        ured = float(row["uplink_reduction_percent"])
        dkib = float(row["downlink_kib"])
        dred = float(row["downlink_reduction_percent"])
        if show_std:
            ustd = float(row.get("std_uplink_bytes", 0.0)) / 1024.0
            dstd = float(row.get("std_downlink_bytes", 0.0)) / 1024.0
            bustd = float(baseline.get("std_uplink_bytes", 0.0)) / 1024.0
            bdstd = float(baseline.get("std_downlink_bytes", 0.0)) / 1024.0
            ured_std = _ratio_reduction_std(ukib, ustd, float(baseline["mean_uplink_bytes"]) / 1024.0, bustd)
            dred_std = _ratio_reduction_std(dkib, dstd, float(baseline["mean_downlink_bytes"]) / 1024.0, bdstd)
            uplink_cell = f"{_fmt_mean_std(ukib, ustd, std_decimals, omit_zero=not show_zero_std)}/{_fmt_mean_std(ured, ured_std, std_decimals, omit_zero=not show_zero_std)}"
            downlink_cell = f"{_fmt_mean_std(dkib, dstd, std_decimals, omit_zero=not show_zero_std)}/{_fmt_mean_std(dred, dred_std, std_decimals, omit_zero=not show_zero_std)}"
        else:
            uplink_cell = f"{ukib:.1f} / {ured:.1f}"
            downlink_cell = f"{dkib:.1f} / {dred:.1f}"

        if has_encode and not pd.isna(row.get("enc_ms")):
            enc_cell = _fmt_mean_std(float(row["enc_ms"]), float(row.get("std_encode_time_s", 0.0)) * 1000.0, std_decimals, omit_zero=not show_zero_std) if show_std else f"{float(row['enc_ms']):.1f}"
        else:
            enc_cell = "--"

        if has_decode and not pd.isna(row.get("dec_ms")):
            dec_cell = _fmt_mean_std(float(row["dec_ms"]), float(row.get("std_decode_time_s", 0.0)) * 1000.0, std_decimals, omit_zero=not show_zero_std) if show_std else f"{float(row['dec_ms']):.1f}"
        else:
            dec_cell = "--"

        cells = f"{display} & {uplink_cell} & {downlink_cell} & {enc_cell} & {dec_cell}"

        if metric_col:
            raw = row.get(metric_col)
            if not pd.isna(raw):
                metric_std = float(row.get(metric_col.replace("mean_", "std_"), 0.0))
                decimals = 3 if abs(float(raw)) < 1 else 2
                metric_cell = _fmt_mean_std(float(raw), metric_std, decimals, omit_zero=not show_zero_std) if show_std else _fmt_metric(float(raw), metric_col)
                if quant_metric is not None:
                    delta = float(raw) - quant_metric
                    delta_std = _difference_std(metric_std, quant_metric_std)
                    delta_cell = _fmt_mean_std(delta, delta_std, 2, signed=True, omit_zero=not show_zero_std) if show_std else _fmt_delta(delta)
                else:
                    delta_cell = "--"
            else:
                metric_cell = "--"
                delta_cell = "--"
            cells += f" & {metric_cell} & {delta_cell}"

        lines.append(cells + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if show_std:
        note = "Parentheses report sample standard deviations across seeds."
        if not show_zero_std:
            note = note[:-1] + " (omitted where they round to 0.0)."
        lines.append(f"\\par\\scriptsize {note}")
    lines.append("\\end{table}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
