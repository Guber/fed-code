from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

METHOD_NAME_NORMALIZE = {
    "leb128": "leb2k",
}

STATIC_METHOD_ORDER = [
    "baseline",
    "quantization",
    "elias_gamma",
    "elias_delta",
    "golomb_rice",
    "exp_golomb",
    "leb2k",
    "huffman",
]

ADAPTIVE_METHODS = {
    "adaptive_golomb_rice",
    "adaptive_exp_golomb",
    "adaptive_leb2k",
}

METHOD_DISPLAY_NAMES = {
    "baseline": "Baseline",
    "quantization": "Quantization",
    "elias_gamma": "Elias gamma",
    "elias_delta": "Elias delta",
    "golomb_rice": "Golomb--Rice",
    "exp_golomb": "Exp--Golomb",
    "leb2k": "LEB2k",
    "huffman": "Huffman",
}

METHOD_STYLE = {
    "baseline": {"marker": "o", "color": "#1f77b4"},
    "quantization": {"marker": "s", "color": "#ff7f0e"},
    "elias_gamma": {"marker": "^", "color": "#2ca02c"},
    "elias_delta": {"marker": "v", "color": "#d62728"},
    "golomb_rice": {"marker": "D", "color": "#9467bd"},
    "exp_golomb": {"marker": "P", "color": "#8c564b"},
    "leb2k": {"marker": "X", "color": "#e377c2"},
    "huffman": {"marker": "*", "color": "#7f7f7f"},
}

CONFIG_FILENAMES = [
    "run_config.json",
    "config.json",
    "metadata.json",
    "run_metadata.json",
    "params.json",
    "args.json",
    "config.yaml",
    "config.yml",
    "metadata.yaml",
    "metadata.yml",
]

TRAINING_RESULT_FILENAMES_CSV = [
    "training_results.csv",
    "train_results.csv",
    "round_results.csv",
    "metrics.csv",
    "history.csv",
    "results.csv",
]

TRAINING_RESULT_FILENAMES_JSON = [
    "training_results.json",
    "train_results.json",
    "round_results.json",
    "metrics.json",
    "history.json",
    "results.json",
]

HEADERLESS_TRAINING_COLUMNS = [
    "Round",
    "Accuracy",
    "DownlinkCompressionRate",
    "UplinkCompressionRateAvg",
    "UplinkBytesAvg",
    "DownlinkBytes",
    "RoundTotalSeconds",
    "UplinkEncodeSecondsAvg",
    "UplinkDecodeSecondsAvg",
    "DownlinkEncodeSeconds",
    "accuracy",
    "loss",
    "perplexity",
]

COLUMN_MAP: dict[str, str | None] = {
    "Round": "round",
    "round": "round",
    "communication_round": "round",
    "round_idx": "round",
    "epoch": "epoch",
    "Accuracy": "accuracy",
    "accuracy": "accuracy",
    "test_accuracy": "accuracy",
    "global_accuracy": "accuracy",
    "val_accuracy": "accuracy",
    "final_accuracy": "accuracy",
    "UplinkBytesAvg": "uplink_bytes",
    "UplinkBytes": "uplink_bytes",
    "uplink_bytes": "uplink_bytes",
    "mean_uplink_bytes": "uplink_bytes",
    "client_to_server_bytes": "uplink_bytes",
    "upload_bytes": "uplink_bytes",
    "compressed_uplink_bytes": "uplink_bytes",
    "uplink_payload_bytes": "uplink_bytes",
    "DownlinkBytes": "downlink_bytes",
    "downlink_bytes": "downlink_bytes",
    "mean_downlink_bytes": "downlink_bytes",
    "server_to_client_bytes": "downlink_bytes",
    "download_bytes": "downlink_bytes",
    "compressed_downlink_bytes": "downlink_bytes",
    "downlink_payload_bytes": "downlink_bytes",
    "UplinkEncodeSecondsAvg": "round_encode_time_s",
    "round_encode_time_s": "round_encode_time_s",
    "encode_time_s": "round_encode_time_s",
    "compression_encode_time_s": "round_encode_time_s",
    "mean_round_encode_time_s": "round_encode_time_s",
    "total_encode_time_s": "round_encode_time_s",
    "UplinkDecodeSecondsAvg": "round_decode_time_s",
    "round_decode_time_s": "round_decode_time_s",
    "decode_time_s": "round_decode_time_s",
    "compression_decode_time_s": "round_decode_time_s",
    "mean_round_decode_time_s": "round_decode_time_s",
    "total_decode_time_s": "round_decode_time_s",
    "RoundTotalSeconds": None,
    "DownlinkCompressionRate": None,
    "UplinkCompressionRateAvg": None,
    "DownlinkEncodeSeconds": "downlink_encode_time_s",
    "downlink_encode_seconds": "downlink_encode_time_s",
    "loss": "loss",
    "test_loss": "loss",
    "val_loss": "loss",
    "average_loss": "loss",
    "perplexity": "perplexity",
    "test_perplexity": "perplexity",
    "val_perplexity": "perplexity",
}


def _csv_has_header(path: Path) -> bool:
    first_line = path.read_text(encoding="utf-8").splitlines()[0] if path.stat().st_size > 0 else ""
    if not first_line:
        return False
    first_val = first_line.split(",")[0].strip()
    try:
        int(first_val)
        return False
    except ValueError:
        return True


def discover_run_dirs(results_root: Path, run_sweep_name: str) -> list[Path]:
    results_root = Path(results_root)
    found: list[Path] = []
    _discover_recursive(results_root, run_sweep_name, found)
    return sorted(found)


def resolve_run_dirs(results_root: str | Path, run_sweep_name: str) -> list[Path]:
    """Resolve the exact runs in a timestamped sweep, falling back to metadata discovery."""
    results_root = Path(results_root)
    sweep_dir = results_root.parent / "run_sweep" / run_sweep_name
    sweep_csv = sweep_dir / "sweep_results.csv"
    sweep_state = sweep_dir / "sweep_state.json"
    if not sweep_csv.is_file():
        # In-progress/resumable sweeps may only have sweep_state.json. Its run
        # list is still the authoritative membership record and avoids matching
        # only the first run whose name begins with the sweep timestamp.
        if sweep_state.is_file():
            try:
                state = json.loads(sweep_state.read_text(encoding="utf-8"))
                recorded = {
                    Path(str(run["run_dir"]).strip())
                    for run in state.get("runs", [])
                    if isinstance(run, dict) and run.get("run_dir")
                }
                run_dirs = sorted(path for path in recorded if path.is_dir())
                if run_dirs:
                    return run_dirs
            except Exception as exc:
                raise SystemExit(f"Could not read sweep state {sweep_state}: {exc}") from exc
        return discover_run_dirs(results_root, run_sweep_name)

    sweep_manifest = pd.read_csv(sweep_csv, encoding="utf-8")
    if "run_dirs" not in sweep_manifest.columns:
        raise SystemExit(f"Sweep manifest has no run_dirs column: {sweep_csv}")
    recorded = {
        Path(item.strip())
        for cell in sweep_manifest["run_dirs"].dropna()
        for item in str(cell).split(";")
        if item.strip()
    }
    run_dirs = sorted(path for path in recorded if path.is_dir())
    if not run_dirs:
        raise SystemExit(f"No recorded run folders from {sweep_csv} exist.")
    return run_dirs


def _discover_recursive(directory: Path, run_sweep_name: str, found: list[Path], depth: int = 0) -> None:
    if depth > 15:
        return
    for entry in sorted(directory.iterdir()):
        if not entry.is_dir():
            continue
        meta = load_run_metadata(entry)
        if meta is not None:
            if _matches_sweep(meta, run_sweep_name):
                found.append(entry)
        else:
            _discover_recursive(entry, run_sweep_name, found, depth + 1)


def _matches_sweep(meta: dict, run_sweep_name: str) -> bool:
    if meta.get("run_sweep_name") == run_sweep_name:
        return True
    run_name = meta.get("run_name", "")
    if run_name and run_sweep_name in run_name:
        return True
    return False


def _try_load_json_config(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return None


def _try_load_yaml_config(path: Path) -> dict | None:
    try:
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return None


def load_run_metadata(run_dir: Path) -> dict[str, Any] | None:
    for fname in CONFIG_FILENAMES:
        path = run_dir / fname
        if not path.exists():
            continue
        data = None
        if fname.endswith((".yaml", ".yml")):
            data = _try_load_yaml_config(path)
        else:
            data = _try_load_json_config(path)
        if data is not None:
            return _normalize_metadata(data, run_dir)
    return None


def _normalize_metadata(data: dict, run_dir: Path) -> dict[str, Any]:
    method = (
        data.get("method")
        or data.get("compression_method")
        or data.get("coder")
        or ""
    )
    method = METHOD_NAME_NORMALIZE.get(method, method)
    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "run_sweep_name": data.get("run_sweep_name", ""),
        "run_name": data.get("run_name", ""),
        "dataset": data.get("dataset", ""),
        "method": method,
        "update_type": data.get("update_type", ""),
        "seed": data.get("seed", None),
        "k": data.get("k", None),
        "delta_scale": data.get("delta_scale", None),
        "num_bits": data.get("num_bits", None),
        "target_zero_frac": data.get("target_zero_frac", None),
    }


def _validate_training_columns(df: pd.DataFrame) -> None:
    required = {"round", "uplink_bytes", "downlink_bytes"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Required columns missing after normalization: {missing}")


def load_training_results(run_dir: Path) -> pd.DataFrame | None:
    for fname in TRAINING_RESULT_FILENAMES_CSV:
        path = run_dir / fname
        if not path.exists():
            continue
        try:
            if _csv_has_header(path):
                df = pd.read_csv(path, encoding="utf-8")
            else:
                df = read_headerless_training_csv(path)
            df["source_file"] = str(path)
            return df
        except Exception:
            continue

    for fname in TRAINING_RESULT_FILENAMES_JSON:
        path = run_dir / fname
        if not path.exists():
            continue
        try:
            df = _load_training_json(path)
            if df is not None:
                df["source_file"] = str(path)
                return df
        except Exception:
            continue

    return None


def read_headerless_training_csv(path: Path) -> pd.DataFrame:
    num_cols = HEADERLESS_TRAINING_COLUMNS
    df = pd.read_csv(path, header=None, names=num_cols, encoding="utf-8")
    return df


def _load_training_json(path: Path) -> pd.DataFrame | None:
    content = path.read_text(encoding="utf-8")
    data = json.loads(content)
    if isinstance(data, list):
        return pd.DataFrame(data)
    if isinstance(data, dict):
        for key in ("rounds", "data", "results", "metrics", "history"):
            if key in data and isinstance(data[key], list):
                return pd.DataFrame(data[key])
    return None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {c: COLUMN_MAP[c] for c in df.columns if c in COLUMN_MAP and COLUMN_MAP[c] is not None}
    df = df.rename(columns=rename)
    dedup = ~df.columns.duplicated(keep="first")
    return df.loc[:, dedup]


def per_run_aggregation(df: pd.DataFrame) -> pd.DataFrame:
    _validate_training_columns(df)
    has_encode = "round_encode_time_s" in df.columns
    has_decode = "round_decode_time_s" in df.columns
    has_dl_encode = "downlink_encode_time_s" in df.columns
    has_accuracy = "accuracy" in df.columns
    has_loss = "loss" in df.columns
    has_perplexity = "perplexity" in df.columns

    def _agg(grp: pd.DataFrame) -> dict[str, Any]:
        grp_sorted = grp.sort_values("round")
        result: dict[str, Any] = {
            "run_id": grp["run_id"].iloc[0],
            "dataset": grp["dataset"].iloc[0],
            "method": grp["method"].iloc[0],
            "update_type": grp["update_type"].iloc[0],
            "mean_uplink_bytes": float(grp_sorted["uplink_bytes"].mean()),
            "mean_downlink_bytes": float(grp_sorted["downlink_bytes"].mean()),
        }
        if has_accuracy:
            result["final_accuracy"] = float(grp_sorted["accuracy"].iloc[-1])
        if has_loss:
            result["final_loss"] = float(grp_sorted["loss"].iloc[-1])
        if has_perplexity:
            result["final_perplexity"] = float(grp_sorted["perplexity"].iloc[-1])
        if has_encode:
            result["mean_encode_time_s"] = float(grp_sorted["round_encode_time_s"].mean())
        if has_decode:
            result["mean_decode_time_s"] = float(grp_sorted["round_decode_time_s"].mean())
        if has_dl_encode:
            result["mean_downlink_encode_time_s"] = float(grp_sorted["downlink_encode_time_s"].mean())
        return result

    return pd.DataFrame([_agg(grp) for _, grp in df.groupby("run_id", sort=False)])


def _mean_std(values: pd.Series) -> tuple[float, float]:
    clean = values.dropna()
    if clean.empty:
        return float("nan"), float("nan")
    mu = float(clean.mean())
    if len(clean) >= 2:
        std = float(clean.std(ddof=1))
    else:
        std = 0.0
    return mu, std


def per_method_aggregation(per_run_df: pd.DataFrame) -> pd.DataFrame:
    has_encode = "mean_encode_time_s" in per_run_df.columns
    has_decode = "mean_decode_time_s" in per_run_df.columns
    has_dl_encode = "mean_downlink_encode_time_s" in per_run_df.columns
    has_accuracy = "final_accuracy" in per_run_df.columns
    has_loss = "final_loss" in per_run_df.columns
    has_perplexity = "final_perplexity" in per_run_df.columns

    rows: list[dict[str, Any]] = []
    for method in STATIC_METHOD_ORDER:
        subset = per_run_df[per_run_df["method"] == method]
        if subset.empty:
            continue
        mu_ub, std_ub = _mean_std(subset["mean_uplink_bytes"])
        mu_db, std_db = _mean_std(subset["mean_downlink_bytes"])
        row: dict[str, Any] = {
            "method": method,
            "num_runs": len(subset),
            "mean_uplink_bytes": mu_ub,
            "std_uplink_bytes": std_ub,
            "mean_downlink_bytes": mu_db,
            "std_downlink_bytes": std_db,
        }
        if has_accuracy:
            mu_acc, std_acc = _mean_std(subset["final_accuracy"])
            row["mean_final_accuracy"] = mu_acc
            row["std_final_accuracy"] = std_acc
        if has_loss:
            mu_l, std_l = _mean_std(subset["final_loss"])
            row["mean_final_loss"] = mu_l
            row["std_final_loss"] = std_l
        if has_perplexity:
            mu_p, std_p = _mean_std(subset["final_perplexity"])
            row["mean_final_perplexity"] = mu_p
            row["std_final_perplexity"] = std_p
        if has_encode:
            mu_enc, std_enc = _mean_std(subset["mean_encode_time_s"])
            row["mean_encode_time_s"] = mu_enc
            row["std_encode_time_s"] = std_enc
        if has_decode:
            mu_dec, std_dec = _mean_std(subset["mean_decode_time_s"])
            row["mean_decode_time_s"] = mu_dec
            row["std_decode_time_s"] = std_dec
        if has_dl_encode:
            mu_dl_enc, std_dl_enc = _mean_std(subset["mean_downlink_encode_time_s"])
            row["mean_downlink_encode_time_s"] = mu_dl_enc
            row["std_downlink_encode_time_s"] = std_dl_enc
        rows.append(row)

    return pd.DataFrame(rows)


def compute_compression_pct(per_method_df: pd.DataFrame) -> pd.DataFrame:
    baseline = per_method_df[per_method_df["method"] == "baseline"]
    if baseline.empty:
        raise SystemExit("No baseline method found. Cannot compute compression percentages.")
    baseline_uplink = float(baseline["mean_uplink_bytes"].iloc[0])
    baseline_downlink = float(baseline["mean_downlink_bytes"].iloc[0])

    df = per_method_df.copy()
    df["uplink_reduction_percent"] = 100.0 * (1.0 - df["mean_uplink_bytes"] / baseline_uplink)
    df["downlink_reduction_percent"] = 100.0 * (1.0 - df["mean_downlink_bytes"] / baseline_downlink)
    total_raw = baseline_uplink + baseline_downlink
    total_compressed = df["mean_uplink_bytes"] + df["mean_downlink_bytes"]
    df["total_communication_reduction_percent"] = 100.0 * (1.0 - total_compressed / total_raw)
    df["average_communication_reduction_percent"] = (
        df["uplink_reduction_percent"] + df["downlink_reduction_percent"]
    ) / 2.0
    return df


def load_and_aggregate_runs(
    results_root: str | Path,
    run_sweep_name: str,
    dataset: str | None = None,
    update_type: str | None = None,
    methods: list[str] | None = None,
    exclude_adaptive: bool = True,
) -> pd.DataFrame:
    results_root = Path(results_root)
    if not results_root.is_dir():
        raise SystemExit(f"Results root not found: {results_root}")

    # Timestamped sweep folders contain the authoritative list of constituent
    # runs.  Prefer it when present because multiple sweeps may intentionally
    # share the same run_sweep_name (for example, a corrected rerun).
    run_dirs = resolve_run_dirs(results_root, run_sweep_name)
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
        raise SystemExit("No training results loaded from matched run folders. Check training_results.csv availability.")

    df = pd.concat(all_frames, ignore_index=True)

    df = normalize_columns(df)

    if dataset:
        df = df[df["dataset"] == dataset]
    if update_type:
        df = df[df["update_type"] == update_type]
    if exclude_adaptive:
        df = df[~df["method"].isin(ADAPTIVE_METHODS)]
    if methods:
        df = df[df["method"].isin(methods)]

    if df.empty:
        raise SystemExit("No runs remaining after filtering.")

    per_run = per_run_aggregation(df)
    if per_run.empty:
        raise SystemExit("Per-run aggregation produced empty result.")

    per_method = per_method_aggregation(per_run)
    if per_method.empty:
        raise SystemExit("No methods with complete data after aggregation.")

    per_method = compute_compression_pct(per_method)
    return per_method
