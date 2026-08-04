import csv
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

import matplotlib.pyplot as plt
import torch


DEFAULT_HEADERS = [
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
]

_EXTRA_METRIC_HEADERS: Set[str] = set()

LEAF_STAT_HEADERS = [
    "client_id",
    "round_number",
    "hierarchy",
    "num_samples",
    "accuracy",
    "loss",
    "perplexity",
    "flops_estimate",
]

LEAF_SYS_HEADERS = [
    "round_number",
    "server_bytes_written",
    "server_bytes_read",
    "client_bytes_written",
    "client_bytes_read",
    "compute_seconds",
    "flops_estimate",
]


def create_directory(run_name: Optional[str] = None) -> str:
    """
    Creates a unique run directory and initializes a CSV file.

    Output location:
      results/runs/YYYY-MM-DD_HH-MM-SS   (or results/runs/<run_name>)
    If the directory already exists, appends a numeric suffix (_1, _2, etc.)
    """
    global _EXTRA_METRIC_HEADERS
    _EXTRA_METRIC_HEADERS = set()
    directory_name = run_name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    full_path = os.path.join("results", "runs", directory_name)

    if os.path.exists(full_path):
        base_name = directory_name
        counter = 1
        while os.path.exists(full_path):
            directory_name = f"{base_name}_{counter}"
            full_path = os.path.join("results", "runs", directory_name)
            counter += 1

    os.makedirs(full_path, exist_ok=True)

    csv_path = os.path.join(full_path, "training_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(DEFAULT_HEADERS)

    return full_path


def ensure_run_directory(run_name: Optional[str] = None, resume_from: Optional[str] = None) -> str:
    """
    Either create a fresh run directory or reuse an existing one for resume mode.
    """
    global _EXTRA_METRIC_HEADERS

    if resume_from:
        full_path = resume_from
        if not os.path.isdir(full_path):
            raise FileNotFoundError(f"Resume folder does not exist: {full_path}")

        csv_path = os.path.join(full_path, "training_results.csv")
        if not os.path.exists(csv_path):
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(DEFAULT_HEADERS)
        else:
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header:
                    extra_cols = [h for h in header if h not in DEFAULT_HEADERS]
                    _EXTRA_METRIC_HEADERS = set(extra_cols)

        return full_path

    return create_directory(run_name=run_name)


def save_run_config(path: str, config: Dict[str, Any], filename: str = "run_config.json") -> None:
    config_path = os.path.join(path, filename)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)


def save_round_result(
    round_num: int,
    accuracy: float,
    accuracy_per_round: List[float],
    downlink_compression_rate: float,
    path: str,
    *,
    uplink_compression_rate_avg: Optional[float] = None,
    uplink_bytes_avg: Optional[float] = None,
    downlink_bytes: Optional[int] = None,
    plot_title: Optional[str] = None,
    round_total_s: Optional[float] = None,
    uplink_encode_s_avg: Optional[float] = None,
    uplink_decode_s_avg: Optional[float] = None,
    downlink_encode_s: Optional[float] = None,
    extra_metrics: Optional[Dict[str, float]] = None,
) -> None:
    global _EXTRA_METRIC_HEADERS

    csv_path = os.path.join(path, "training_results.csv")

    new_extra_keys = set()
    if extra_metrics:
        for k, v in extra_metrics.items():
            if k not in DEFAULT_HEADERS and k not in _EXTRA_METRIC_HEADERS and v is not None:
                new_extra_keys.add(k)

    if new_extra_keys:
        header_path = csv_path
        if os.path.exists(header_path):
            with open(header_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                current_header = next(reader, None)
        else:
            current_header = list(DEFAULT_HEADERS)

        if current_header:
            all_keys = list(current_header) + sorted(new_extra_keys)
            _EXTRA_METRIC_HEADERS.update(new_extra_keys)
            with open(header_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(all_keys)

    header = DEFAULT_HEADERS + sorted(_EXTRA_METRIC_HEADERS)
    row_dict: Dict[str, Any] = {
        "Round": round_num,
        "Accuracy": accuracy,
        "DownlinkCompressionRate": downlink_compression_rate,
        "UplinkCompressionRateAvg": uplink_compression_rate_avg if uplink_compression_rate_avg is not None else "",
        "UplinkBytesAvg": uplink_bytes_avg if uplink_bytes_avg is not None else "",
        "DownlinkBytes": downlink_bytes if downlink_bytes is not None else "",
        "RoundTotalSeconds": round_total_s if round_total_s is not None else "",
        "UplinkEncodeSecondsAvg": uplink_encode_s_avg if uplink_encode_s_avg is not None else "",
        "UplinkDecodeSecondsAvg": uplink_decode_s_avg if uplink_decode_s_avg is not None else "",
        "DownlinkEncodeSeconds": downlink_encode_s if downlink_encode_s is not None else "",
    }

    for k in _EXTRA_METRIC_HEADERS:
        if extra_metrics and k in extra_metrics:
            row_dict[k] = extra_metrics[k]
        else:
            row_dict[k] = ""

    row = [row_dict.get(h, "") for h in header]

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)

    plt.figure(figsize=(10, 6))
    rounds = list(range(1, len(accuracy_per_round) + 1))

    extra_metric_names = []
    if extra_metrics:
        excluded = {"accuracy", "total_samples"}
        extra_metric_names = [k for k in extra_metrics.keys() if k not in excluded and extra_metrics[k] is not None]

    if extra_metric_names:
        csv_metric_values: Dict[str, List[float]] = {name: [] for name in extra_metric_names}
        
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                for name in extra_metric_names:
                    val = row.get(name, "")
                    if val and val.strip():
                        try:
                            csv_metric_values[name].append(float(val))
                        except ValueError:
                            pass

        for metric_name in extra_metric_names:
            values = csv_metric_values[metric_name]
            if values:
                plt.plot(range(1, len(values) + 1), values, marker="o", label=metric_name)

        if accuracy_per_round:
            plt.plot(rounds, accuracy_per_round, marker="s", label="accuracy", linewidth=2)

        plt.xlabel("Round")
        plt.ylabel("Value")
        plt.title(plot_title or "Federated Learning Metrics")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plot_path = os.path.join(path, "metrics_plot.svg")
    else:
        plt.plot(rounds, accuracy_per_round, marker="o")
        plt.xlabel("Round")
        plt.ylabel("Accuracy")
        plt.title(plot_title or "Federated Learning Accuracy")
        plt.grid(True)
        plt.tight_layout()

        plot_path = os.path.join(path, "accuracy_plot.svg")

    plt.savefig(plot_path, format="svg", bbox_inches="tight")
    plt.close()


def checkpoint_dir(run_path: str) -> str:
    path = os.path.join(run_path, "checkpoints")
    os.makedirs(path, exist_ok=True)
    return path


def save_simulation_checkpoint(run_path: str, checkpoint: Dict[str, Any]) -> str:
    ckpt_dir = checkpoint_dir(run_path)
    completed_round = int(checkpoint["completed_round"])

    round_path = os.path.join(ckpt_dir, f"round_{completed_round:04d}.pt")
    latest_path = os.path.join(run_path, "latest_checkpoint.pt")

    torch.save(checkpoint, round_path)
    torch.save(checkpoint, latest_path)

    return round_path


def load_latest_simulation_checkpoint(run_path: str) -> Dict[str, Any]:
    latest_path = os.path.join(run_path, "latest_checkpoint.pt")
    if not os.path.exists(latest_path):
        raise FileNotFoundError(f"No latest checkpoint found in: {run_path}")
    return torch.load(latest_path, map_location="cpu")


def append_resume_metadata(run_path: str, resumed_from_round: int, run_config: Optional[Dict[str, Any]] = None) -> None:
    info = {
        "resumed": True,
        "resumed_from_round": int(resumed_from_round),
        "timestamp": datetime.now().isoformat(),
    }
    if run_config is not None:
        info["resume_run_config"] = run_config

    info_path = os.path.join(run_path, "resume_info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, sort_keys=True)


def init_leaf_stat_metrics(path: str) -> str:
    csv_path = os.path.join(path, "stat_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LEAF_STAT_HEADERS)
    return csv_path


def save_leaf_stat_metrics_row(csv_path: str, row: Dict[str, Any]) -> None:
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            row.get("client_id", ""),
            row.get("round_number", ""),
            row.get("hierarchy", ""),
            row.get("num_samples", ""),
            row.get("accuracy", ""),
            row.get("loss", ""),
            row.get("perplexity", ""),
            row.get("flops_estimate", ""),
        ])


def init_leaf_sys_metrics(path: str) -> str:
    csv_path = os.path.join(path, "sys_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LEAF_SYS_HEADERS)
    return csv_path


def save_leaf_sys_metrics_row(csv_path: str, row: Dict[str, Any]) -> None:
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            row.get("round_number", ""),
            row.get("server_bytes_written", ""),
            row.get("server_bytes_read", ""),
            row.get("client_bytes_written", ""),
            row.get("client_bytes_read", ""),
            row.get("compute_seconds", ""),
            row.get("flops_estimate", ""),
        ])