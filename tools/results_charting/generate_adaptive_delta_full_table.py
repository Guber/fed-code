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
    load_run_metadata,
    load_training_results,
    normalize_columns,
    resolve_run_dirs,
)

FIXED_METHODS = ("golomb_rice", "exp_golomb", "leb2k")
ADAPTIVE_METHODS = (
    "adaptive_golomb_rice",
    "adaptive_exp_golomb",
    "adaptive_leb2k",
)
METHOD_ORDER = FIXED_METHODS + ADAPTIVE_METHODS
METHOD_NAMES = {
    "golomb_rice": "Golomb--Rice",
    "exp_golomb": "Exp--Golomb",
    "leb2k": "LEB2k",
    "adaptive_golomb_rice": "Adapt. Golomb--Rice",
    "adaptive_exp_golomb": "Adapt. Exp--Golomb",
    "adaptive_leb2k": "Adapt. LEB2k",
}
DATASET_NAMES = {"mnist": "MNIST", "cifar10": "CIFAR-10"}


def _parse_k_values(raw: str, option: str) -> dict[str, int]:
    try:
        values = [int(value.strip()) for value in raw.split(",")]
    except ValueError as exc:
        raise SystemExit(f"{option} must contain three comma-separated integers.") from exc
    if len(values) != len(FIXED_METHODS):
        raise SystemExit(f"{option} must contain values for Golomb--Rice, Exp--Golomb, LEB2k.")
    return dict(zip(FIXED_METHODS, values))


def _mean_std(values: pd.Series) -> tuple[float, float]:
    clean = values.dropna()
    if clean.empty:
        return float("nan"), float("nan")
    return float(clean.mean()), float(clean.std(ddof=1)) if len(clean) > 1 else 0.0


def _load_summary(
    results_root: Path,
    sweep_name: str,
    dataset: str,
    expected_runs: int,
) -> pd.DataFrame:
    records: list[dict] = []
    for run_dir in resolve_run_dirs(results_root, sweep_name):
        meta = load_run_metadata(run_dir)
        if meta is None or meta.get("dataset") != dataset:
            continue
        method = meta.get("method")
        if method not in set(METHOD_ORDER) | {"baseline"}:
            continue
        frame = load_training_results(run_dir)
        if frame is None or frame.empty:
            continue
        frame = normalize_columns(frame).sort_values("round")
        required = {"uplink_bytes", "downlink_bytes"}
        if not required.issubset(frame.columns):
            raise SystemExit(f"Missing {sorted(required)} in {run_dir}")
        records.append({
            "method": method,
            "k": meta.get("k"),
            "mean_uplink_bytes": float(frame["uplink_bytes"].mean()),
            "mean_downlink_bytes": float(frame["downlink_bytes"].mean()),
            "mean_encode_time_s": (
                float(frame["round_encode_time_s"].mean())
                if "round_encode_time_s" in frame.columns else float("nan")
            ),
            "mean_decode_time_s": (
                float(frame["round_decode_time_s"].mean())
                if "round_decode_time_s" in frame.columns else float("nan")
            ),
        })
    if not records:
        raise SystemExit(f"No matching coder-parameter runs found in {sweep_name}.")

    raw = pd.DataFrame(records)
    rows: list[dict] = []
    for (method, k), group in raw.groupby(["method", "k"], dropna=False, sort=False):
        row = {"method": method, "k": k, "num_runs": len(group)}
        for metric in (
            "mean_uplink_bytes",
            "mean_downlink_bytes",
            "mean_encode_time_s",
            "mean_decode_time_s",
        ):
            mean, std = _mean_std(group[metric])
            row[metric] = mean
            row[metric.replace("mean_", "std_")] = std
        rows.append(row)
    summary = pd.DataFrame(rows)

    if expected_runs:
        selected = summary[summary["method"].isin(set(METHOD_ORDER) | {"baseline"})]
        bad = selected[selected["num_runs"] != expected_runs]
        if not bad.empty:
            detail = ", ".join(
                f"{row.method}(k={row.k}): {int(row.num_runs)}"
                for row in bad.itertuples()
            )
            raise SystemExit(
                f"{dataset}: expected {expected_runs} runs per configuration; found {detail}."
            )
    return summary


def _fmt(
    mean: float, std: float, decimals: int = 1, *, omit_zero: bool = True
) -> str:
    text = f"{mean:.{decimals}f}"
    if math.isnan(std) or (omit_zero and round(std, decimals) == 0):
        return text
    return f"{text} ({std:.{decimals}f})"


def _ratio_std(value: float, value_std: float, baseline: float, baseline_std: float) -> float:
    if baseline == 0:
        return float("nan")
    return 100.0 * math.sqrt(
        (value_std / baseline) ** 2
        + (value * baseline_std / baseline ** 2) ** 2
    )


def _select_row(summary: pd.DataFrame, method: str, k: int | None) -> pd.Series:
    rows = summary[summary["method"] == method]
    if method in FIXED_METHODS:
        rows = rows[pd.to_numeric(rows["k"], errors="coerce") == k]
    if len(rows) != 1:
        available = sorted(pd.to_numeric(
            summary.loc[summary["method"] == method, "k"], errors="coerce"
        ).dropna().astype(int).unique())
        raise SystemExit(
            f"Expected one {method} row with k={k}; found {len(rows)} "
            f"(available k values: {available})."
        )
    return rows.iloc[0]


def _metric_cells(
    row: pd.Series,
    baseline: pd.Series,
    *,
    std_all: bool = False,
    size_unit: str = "kib",
    time_unit: str = "ms",
) -> list[str]:
    cells: list[str] = []
    size_divisor = 1024.0 ** (2 if size_unit == "mib" else 1)
    time_multiplier = 1.0 if time_unit == "s" else 1000.0
    for direction in ("uplink", "downlink"):
        mean = float(row[f"mean_{direction}_bytes"]) / size_divisor
        std = float(row[f"std_{direction}_bytes"]) / size_divisor
        baseline_mean = float(baseline[f"mean_{direction}_bytes"]) / size_divisor
        baseline_std = float(baseline[f"std_{direction}_bytes"]) / size_divisor
        reduction = 100.0 * (1.0 - mean / baseline_mean)
        reduction_std = _ratio_std(mean, std, baseline_mean, baseline_std)
        decimals = 2 if std_all else 1
        cells.append(
            f"{_fmt(mean, std, decimals, omit_zero=not std_all)}/"
            f"{_fmt(reduction, reduction_std, decimals, omit_zero=not std_all)}"
        )
    decimals = 2 if std_all else 1
    cells.append(_fmt(
        float(row["mean_encode_time_s"]) * time_multiplier,
        float(row["std_encode_time_s"]) * time_multiplier,
        decimals,
        omit_zero=not std_all,
    ))
    cells.append(_fmt(
        float(row["mean_decode_time_s"]) * time_multiplier,
        float(row["std_decode_time_s"]) * time_multiplier,
        decimals,
        omit_zero=not std_all,
    ))
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a fixed/adaptive integer-coding delta + full LaTeX table."
    )
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--delta-run", required=True)
    parser.add_argument("--full-run", required=True)
    parser.add_argument("--dataset", required=True, choices=("mnist", "cifar10"))
    parser.add_argument(
        "--delta-k", required=True,
        help="Golomb--Rice,Exp--Golomb,LEB2k k values, e.g. 0,0,1",
    )
    parser.add_argument(
        "--full-k", required=True,
        help="Golomb--Rice,Exp--Golomb,LEB2k k values, e.g. 4,4,4",
    )
    parser.add_argument("--expected-runs", type=int, default=5)
    parser.add_argument(
        "--uncertainty",
        choices=("std", "std-all"),
        default="std",
        help="Show sample standard deviations; std-all also prints values that round to zero.",
    )
    parser.add_argument(
        "--allow-missing-methods", action="store_true",
        help="Omit methods absent from either sweep instead of failing.",
    )
    parser.add_argument(
        "--layout", choices=("wide", "split"), default="wide",
        help="Use one wide table or vertically stacked delta/full sections.",
    )
    parser.add_argument("--size-unit", choices=("kib", "mib"), default="kib")
    parser.add_argument("--time-unit", choices=("ms", "s"), default="ms")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    delta_k = _parse_k_values(args.delta_k, "--delta-k")
    full_k = _parse_k_values(args.full_k, "--full-k")
    root = Path(args.results_root)
    delta = _load_summary(root, args.delta_run, args.dataset, args.expected_runs)
    full = _load_summary(root, args.full_run, args.dataset, args.expected_runs)
    delta_baseline = _select_row(delta, "baseline", None)
    full_baseline = _select_row(full, "baseline", None)

    display_dataset = DATASET_NAMES[args.dataset]
    caption_suffix = (
        " Values report means across five random seeds, with sample standard "
        "deviations in parentheses."
        if args.expected_runs == 5
        else ""
    )
    if args.layout == "split":
        size_label = "KiB" if args.size_unit == "kib" else "MiB"
        time_label = "ms" if args.time_unit == "ms" else "s"
        lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{{display_dataset} measurements for fixed-parameter and "
            f"adaptive-parameter integer coding with delta and full updates.{caption_suffix}}}",
            f"\\label{{tab:adaptive-delta-full-{args.dataset}-k-compression}}",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{4pt}",
        ]
        available_delta = set(delta["method"])
        available_full = set(full["method"])
        selected_methods = []
        for method in METHOD_ORDER:
            if args.allow_missing_methods and (
                method not in available_delta and method not in available_full
            ):
                print(f"[warning] omitting {method}: absent from both sweeps")
                continue
            selected_methods.append(method)

        for section_index, (title, summary, baseline, k_values) in enumerate((
            ("Delta updates", delta, delta_baseline, delta_k),
            ("Full updates", full, full_baseline, full_k),
        )):
            if section_index:
                lines.append("\\vspace{0.7em}")
            lines.extend([
                "\\begin{tabular}{@{}lcrrrrrr@{}}",
                "\\toprule",
                f"\\multicolumn{{8}}{{c}}{{\\textit{{{title}}}}} " + r"\\",
                "\\midrule",
                f"Method & Param. & Up ({size_label}) & Red. (\\%) & "
                f"Down ({size_label}) & Red. (\\%) & Enc. ({time_label}) & "
                f"Dec. ({time_label}) " + r"\\",
                "\\midrule",
            ])
            for index, method in enumerate(selected_methods):
                if index == len(FIXED_METHODS):
                    lines.append("\\midrule")
                k_value = k_values.get(method)
                if method not in set(summary["method"]):
                    print(f"[warning] {method} absent from {title.lower()}; using --")
                    metrics = ["--/--", "--/--", "--", "--"]
                else:
                    row = _select_row(summary, method, k_value)
                    metrics = _metric_cells(
                        row, baseline, std_all=args.uncertainty == "std-all",
                        size_unit=args.size_unit, time_unit=args.time_unit,
                    )
                up, up_reduction = metrics[0].split("/", 1)
                down, down_reduction = metrics[1].split("/", 1)
                if method in ("golomb_rice", "exp_golomb"):
                    k_text = f"$k={k_value}$"
                elif method == "leb2k":
                    k_text = f"$p={k_value}$"
                else:
                    k_text = "--"
                cells = [
                    METHOD_NAMES[method], k_text, up, up_reduction,
                    down, down_reduction, metrics[2], metrics[3],
                ]
                lines.append(" & ".join(cells) + " " + r"\\")
            lines.extend(["\\bottomrule", "\\end{tabular}"])

        five_runs = bool(
            (delta[delta["method"].isin(set(METHOD_ORDER) | {"baseline"})]["num_runs"] == 5).all()
            and (full[full["method"].isin(set(METHOD_ORDER) | {"baseline"})]["num_runs"] == 5).all()
        )
        note = (
            "Parentheses report sample standard deviations across the five runs."
            if five_runs and args.uncertainty == "std-all" else
            "Parentheses report sample standard deviations across the five runs "
            "(omitted where they round to 0.0)."
            if five_runs else
            "Parentheses report sample standard deviations across available runs "
            "(omitted where they round to 0.0)."
        )
        lines.extend([f"\\par\\scriptsize {note}", "\\end{table}"])
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[saved] {output}")
        return

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{display_dataset} measurements for fixed-parameter and "
        f"adaptive-parameter integer coding with delta and full updates.{caption_suffix}}}",
        f"\\label{{tab:adaptive-delta-full-{args.dataset}-k-compression}}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.3pt}",
        "\\begin{adjustbox}{width=\\linewidth}",
        "\\begin{tabular}{@{}cclrrrrrrrr@{}}",
        "\\toprule",
        "& & & \\multicolumn{4}{c}{\\textit{Delta updates}} & "
        "\\multicolumn{4}{c}{\\textit{Full updates}} \\\\",
        "\\cmidrule(lr){4-7}\\cmidrule(lr){8-11}",
        "$k_\\Delta$ & $k_{\\mathrm{full}}$ & Method "
        "& Up (KiB/red. \\%) & Down (KiB/red. \\%) & Enc. (ms) & Dec. (ms) "
        "& Up (KiB/red. \\%) & Down (KiB/red. \\%) & Enc. (ms) & Dec. (ms) \\\\",
        "\\midrule",
    ]
    for index, method in enumerate(METHOD_ORDER):
        if index == len(FIXED_METHODS):
            lines.append("\\midrule")
        dk = delta_k.get(method)
        fk = full_k.get(method)
        if args.allow_missing_methods and (
            method not in set(delta["method"]) or method not in set(full["method"])
        ):
            print(f"[warning] omitting {method}: absent from delta or full sweep")
            continue
        delta_row = _select_row(delta, method, dk)
        full_row = _select_row(full, method, fk)
        k_delta = str(dk) if method in FIXED_METHODS else "--"
        k_full = str(fk) if method in FIXED_METHODS else "--"
        cells = (
            [k_delta, k_full, METHOD_NAMES[method]]
            + _metric_cells(
                delta_row, delta_baseline, std_all=args.uncertainty == "std-all"
            )
            + _metric_cells(
                full_row, full_baseline, std_all=args.uncertainty == "std-all"
            )
        )
        lines.append(" & ".join(cells) + " \\\\")

    five_runs = bool(
        (delta[delta["method"].isin(set(METHOD_ORDER) | {"baseline"})]["num_runs"] == 5).all()
        and (full[full["method"].isin(set(METHOD_ORDER) | {"baseline"})]["num_runs"] == 5).all()
    )
    note = (
        "Parentheses report sample standard deviations across the five runs."
        if five_runs and args.uncertainty == "std-all" else
        "Parentheses report sample standard deviations across the five runs "
        "(omitted where they round to 0.0)."
        if five_runs else
        "Parentheses report sample standard deviations across available runs "
        "(omitted where they round to 0.0)."
    )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        f"\\par\\scriptsize {note}",
        "\\end{table}",
    ])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {output}")


if __name__ == "__main__":
    main()
