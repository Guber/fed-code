# result_utils.py
import os
import csv
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt


DEFAULT_HEADERS = [
    "Round",
    "Accuracy",
    "DownlinkCompressionRate",
    # Optional columns (may be empty if not provided):
    "UplinkCompressionRateAvg",
    "UplinkBytesAvg",
    "DownlinkBytes",
    # NEW (timing):
    "RoundTotalSeconds",
    "UplinkEncodeSecondsAvg",
    "UplinkDecodeSecondsAvg",
    "DownlinkEncodeSeconds",
]


def create_directory(run_name: Optional[str] = None) -> str:
    """
    Creates a unique run directory and initializes a CSV file.
    Returns the path to the run directory.

    Output location:
      results/runs/YYYY-MM-DD_HH-MM-SS   (or results/runs/<run_name>)
    """
    directory_name = run_name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # results/runs/<timestamp>
    full_path = os.path.join("results", "runs", directory_name)
    os.makedirs(full_path, exist_ok=False)

    csv_path = os.path.join(full_path, "training_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(DEFAULT_HEADERS)

    return full_path


def save_run_config(path: str, config: Dict[str, Any]) -> None:
    """
    Saves run-level metadata (CLI args, method, dataset, etc.) into run_config.json.
    """
    config_path = os.path.join(path, "run_config.json")
    with open(config_path, "w") as f:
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
) -> None:
    """
    Appends a row to training_results.csv and saves a plot of accuracy across rounds.

    Backwards compatible: existing callers can pass only the first 5 args.
    """
    csv_path = os.path.join(path, "training_results.csv")

    row = [
        round_num,
        accuracy,
        downlink_compression_rate,
        uplink_compression_rate_avg if uplink_compression_rate_avg is not None else "",
        uplink_bytes_avg if uplink_bytes_avg is not None else "",
        downlink_bytes if downlink_bytes is not None else "",
        round_total_s if round_total_s is not None else "",
        uplink_encode_s_avg if uplink_encode_s_avg is not None else "",
        uplink_decode_s_avg if uplink_decode_s_avg is not None else "",
        downlink_encode_s if downlink_encode_s is not None else "",
    ]

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)

    # Plot accuracy trend
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(accuracy_per_round) + 1), accuracy_per_round, marker="o", label="Accuracy")
    plt.xlabel("Round")
    plt.ylabel("Accuracy (%)")
    plt.title(plot_title or "Federated Learning: Accuracy over Rounds")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    file_name = f"round_{round_num}_graph.jpg"
    plt.savefig(os.path.join(path, file_name))
    plt.close()
