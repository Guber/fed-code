"""
LEAF-compatible plotting scripts for federated learning results.

Provides:
- Boxplot: accuracy vs client samples
- Scatter: bytes vs compute
- Summary table generator

Usage:
    python -m scripts.leaf_plotting --stat results/runs/.../stat_metrics.csv
    python -m scripts.leaf_plotting --sys results/runs/.../sys_metrics.csv
    python -m scripts.leaf_plotting --run results/runs/...
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_accuracy_vs_samples(stat_csv_path: str, output_path: Optional[str] = None) -> str:
    """
    Create boxplot of accuracy vs number of samples per client.

    Args:
        stat_csv_path: Path to stat_metrics.csv
        output_path: Optional output path. If None, uses same dir as input

    Returns:
        Path to saved plot
    """
    if not os.path.exists(stat_csv_path):
        raise FileNotFoundError(f"stat_metrics.csv not found: {stat_csv_path}")

    client_data: dict = {}
    with open(stat_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row["client_id"]
            if cid not in client_data:
                client_data[cid] = {"samples": [], "accuracies": []}
            client_data[cid]["samples"].append(int(row["num_samples"]))
            client_data[cid]["accuracies"].append(float(row["accuracy"]))

    unique_samples = sorted(set(d["samples"][0] for d in client_data.values()))

    fig, ax = plt.subplots(figsize=(10, 6))

    data_by_samples = {s: [] for s in unique_samples}
    for cid, data in client_data.items():
        s = data["samples"][0]
        data_by_samples[s].extend(data["accuracies"])

    plot_data = [data_by_samples[s] for s in unique_samples]

    bp = ax.boxplot(plot_data, labels=[str(s) for s in unique_samples], patch_artist=True)

    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(unique_samples)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

    ax.set_xlabel("Number of Samples", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Client Accuracy vs Number of Samples", fontsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is None:
        output_path = os.path.join(os.path.dirname(stat_csv_path), "accuracy_vs_clients.svg")
    plt.savefig(output_path, format="svg", dpi=150)
    plt.close()

    print(f"[plot] Saved accuracy vs samples to: {output_path}")
    return output_path


def plot_bytes_vs_compute(sys_csv_path: str, output_path: Optional[str] = None) -> str:
    """
    Create scatter plot of bytes transferred vs compute time (or FLOPs).

    Args:
        sys_csv_path: Path to sys_metrics.csv
        output_path: Optional output path

    Returns:
        Path to saved plot
    """
    if not os.path.exists(sys_csv_path):
        raise FileNotFoundError(f"sys_metrics.csv not found: {sys_csv_path}")

    rounds = []
    total_bytes = []
    compute_seconds = []
    flops = []

    with open(sys_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rounds.append(int(row["round_number"]))
            total_bytes.append(
                int(row["client_bytes_written"]) + int(row["client_bytes_read"])
            )
            compute_seconds.append(float(row["compute_seconds"]))
            flops_val = row.get("flops_estimate", "")
            flops.append(float(flops_val) if flops_val and flops_val != "" else 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.scatter(rounds, [b / 1e6 for b in total_bytes], c="steelblue", s=80, alpha=0.7)
    ax1.set_xlabel("Round", fontsize=12)
    ax1.set_ylabel("Total Bytes Transferred (MB)", fontsize=12)
    ax1.set_title("Bytes vs Round", fontsize=14)
    ax1.grid(True, alpha=0.3)

    ax2.scatter(rounds, compute_seconds, c="darkorange", s=80, alpha=0.7)
    ax2.set_xlabel("Round", fontsize=12)
    ax2.set_ylabel("Compute Time (seconds)", fontsize=12)
    ax2.set_title("Compute vs Round", fontsize=14)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is None:
        output_path = os.path.join(os.path.dirname(sys_csv_path), "bytes_vs_compute.svg")
    plt.savefig(output_path, format="svg", dpi=150)
    plt.close()

    print(f"[plot] Saved bytes vs compute to: {output_path}")
    return output_path


def generate_summary_table(run_dir: str) -> str:
    """
    Generate summary table for a run directory.

    Args:
        run_dir: Path to run directory

    Returns:
        Summary text
    """
    run_path = Path(run_dir)
    if not run_path.is_dir():
        raise NotADirectoryError(f"Run directory not found: {run_dir}")

    config_path = run_path / "run_config.json"
    stat_path = run_path / "stat_metrics.csv"
    sys_path = run_path / "sys_metrics.csv"
    train_path = run_path / "training_results.csv"

    summary_lines = []
    summary_lines.append("=" * 60)
    summary_lines.append("FEDERATED LEARNING RUN SUMMARY")
    summary_lines.append("=" * 60)

    import json
    if config_path.exists():
        with open(config_path, "r") as f:
            config = json.load(f)
        summary_lines.append(f"\nDataset: {config.get('dataset', 'N/A')}")
        summary_lines.append(f"Model: {config.get('model', 'N/A')}")
        summary_lines.append(f"Compression: {config.get('compression_method', 'N/A')}")
        summary_lines.append(f"Update Type: {config.get('update_type', 'N/A')}")
        summary_lines.append(f"Clients: {config.get('num_clients', 'N/A')}")
        summary_lines.append(f"Rounds: {config.get('num_rounds', 'N/A')}")
        summary_lines.append(f"Epochs: {config.get('epochs', 'N/A')}")

        if config.get("leaf_root"):
            summary_lines.append(f"\nLEAF Metadata:")
            summary_lines.append(f"  leaf_root: {config.get('leaf_root')}")
            if config.get("leaf_num_users"):
                summary_lines.append(f"  total_users: {config.get('leaf_num_users')}")
            summary_lines.append(f"  client_frac: {config.get('leaf_client_frac', 'N/A')}")
            if config.get("leaf_max_clients"):
                summary_lines.append(f"  max_clients: {config.get('leaf_max_clients')}")

    if train_path.exists():
        accuracies = []
        with open(train_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("Accuracy"):
                    accuracies.append(float(row["Accuracy"]))
        if accuracies:
            summary_lines.append(f"\nFinal Accuracy: {accuracies[-1]:.2f}%")
            summary_lines.append(f"Max Accuracy: {max(accuracies):.2f}%")

    if stat_path.exists():
        client_ids = set()
        total_clients = 0
        with open(stat_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                client_ids.add(row["client_id"])
                total_clients += 1
        summary_lines.append(f"\nPer-client metrics logged: {len(client_ids)} clients")

    if sys_path.exists():
        total_bytes = 0
        total_flops = 0.0
        with open(sys_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_bytes += int(row.get("client_bytes_written", 0))
                flops_val = row.get("flops_estimate", "")
                if flops_val and flops_val != "":
                    total_flops += float(flops_val)
        summary_lines.append(f"Total bytes transferred: {total_bytes / 1e6:.2f} MB")
        if total_flops > 0:
            summary_lines.append(f"Total FLOPs: {total_flops:.2e}")

    summary_lines.append("\n" + "=" * 60)

    summary_text = "\n".join(summary_lines)
    print(summary_text)

    summary_out_path = run_path / "summary.txt"
    with open(summary_out_path, "w") as f:
        f.write(summary_text)
    print(f"\n[summary] Saved to: {summary_out_path}")

    return summary_text


def main():
    parser = argparse.ArgumentParser(
        description="LEAF-compatible plotting tools for federated learning results"
    )
    parser.add_argument(
        "--stat",
        type=str,
        help="Path to stat_metrics.csv for accuracy boxplot",
    )
    parser.add_argument(
        "--sys",
        type=str,
        help="Path to sys_metrics.csv for bytes/compute scatter",
    )
    parser.add_argument(
        "--run",
        type=str,
        help="Path to run directory to generate full summary",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-plot all outputs in the run directory",
    )

    args = parser.parse_args()

    if args.auto and args.run:
        run_path = Path(args.run)
        stat_path = run_path / "stat_metrics.csv"
        sys_path = run_path / "sys_metrics.csv"

        if stat_path.exists():
            plot_accuracy_vs_samples(str(stat_path))
        if sys_path.exists():
            plot_bytes_vs_compute(str(sys_path))

        generate_summary_table(args.run)
        return

    if args.stat:
        plot_accuracy_vs_samples(args.stat)
    elif args.sys:
        plot_bytes_vs_compute(args.sys)
    elif args.run:
        generate_summary_table(args.run)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()