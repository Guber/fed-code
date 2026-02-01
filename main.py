# main.py
from __future__ import annotations

import argparse
from typing import Any, Dict

from data_utils import load_mnist_data, load_cifar_data, create_client_data
from fl_compression.registry import get_compression_method
from train_utils import BasicTraining, TrainingConfig
from federated_utils import FederatedLearningSimulation
from models.registry import default_model_for_dataset, validate_model_for_dataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Federated Learning Simulation")

    # ============================================================
    # Core simulation control
    # ============================================================
    parser.add_argument("--num_clients", type=int, default=5, help="Number of clients (default: 5)")
    parser.add_argument("--num_rounds", type=int, default=10, help="Number of training rounds (default: 10)")

    # ============================================================
    # Dataset & model selection
    # ============================================================
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["mnist", "cifar10"],
        default="mnist",
        help="Dataset to use (default: mnist)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model id to use (e.g. improved_mlp, cnn_mnist, vgg11_gn). If omitted, uses dataset default.",
    )

    # ============================================================
    # Update semantics
    # ============================================================
    parser.add_argument(
        "--update_type",
        type=str,
        choices=["full", "delta"],
        default="full",
        help="What clients transmit: full weights or weight deltas (default: full)",
    )
    parser.add_argument(
        "--downlink_protocol",
        type=str,
        choices=["auto", "full", "delta"],
        default="auto",
        help=(
            "What the server broadcasts each round. "
            "auto = legacy behavior (full if update_type=full, delta if update_type=delta). "
            "full = broadcast new global params. "
            "delta = broadcast avg delta update."
        ),
    )

    # ============================================================
    # Compression selection
    # ============================================================
    parser.add_argument(
        "--compression_method",
        type=str,
        choices=[
            "quantization",
            "elias_gamma",
            "elias_delta",
            "golomb_rice",
            "adaptive_golomb_rice",
            "leb128",
            "adaptive_leb128",
            "huffman",
            "baseline",
            "exp_golomb",
            "adaptive_exp_golomb",
        ],
        default="quantization",
        help="Compression method to use (default: quantization)",
    )

    # ============================================================
    # Quantization / integer coding
    # ============================================================
    parser.add_argument("--num_bits", type=int, default=8, help="Bit-width for integer quantization (default: 8)")
    parser.add_argument(
        "--delta_scale",
        type=float,
        default=0.01,
        help="Quantization step for DELTA updates in integer coders (MNIST-safe)",
    )

    # ============================================================
    # Method-specific parameters
    # ============================================================
    parser.add_argument(
        "--k",
        type=int,
        default=7,
        help=(
            "Primary integer-coder parameter. "
            "Used as k for Golomb / Exp-Golomb coders (and init_k for adaptive variants), "
            "and as payload bit-width for LEB128 / varint. "
            "Default: 7"
        ),
    )
    parser.add_argument(
        "--smoothing",
        type=int,
        default=12,
        help=(
            "EMA smoothing window for adaptive integer coders (adaptive_golomb_rice, adaptive_exp_golomb). "
            "Higher = slower adaptation (default: 12)."
        ),
    )

    # ============================================================
    # Training hyperparameters
    # ============================================================
    parser.add_argument("--epochs", type=int, default=5, help="Local epochs per client per round (default: 5)")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate (default: 0.01)")
    parser.add_argument("--batch_size", type=int, default=32, help="Train batch size per client (default: 32)")
    parser.add_argument("--eval_batch_size", type=int, default=1000, help="Evaluation batch size (default: 1000)")
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adam"], help="Optimizer (default: sgd)")
    parser.add_argument("--momentum", type=float, default=0.0, help="SGD momentum (default: 0.0)")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay (default: 0.0)")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=[None, "cpu", "cuda"],
        help="Force device (cpu/cuda). Default: auto",
    )

    # ============================================================
    # Update post-processing strategies (delta-only)
    # ============================================================
    parser.add_argument(
        "--update_strategy",
        type=str,
        choices=["dense", "sparse_threshold", "topk"],
        default="dense",
        help="How to post-process delta updates before compression (default: dense).",
    )
    parser.add_argument(
        "--sparse_threshold",
        type=float,
        default=0.0,
        help="Threshold tau for sparse_threshold: keep |delta| >= tau (default: 0.0).",
    )
    parser.add_argument(
        "--topk_k",
        type=int,
        default=0,
        help="Top-K count for topk strategy. If 0, uses --topk_frac (default: 0).",
    )
    parser.add_argument(
        "--topk_frac",
        type=float,
        default=0.0,
        help="Top-K fraction for topk strategy (0..1). Used if --topk_k=0 (default: 0.0).",
    )

    # ============================================================
    # Adaptive delta-scale (single unified switch)
    # ============================================================
    parser.add_argument(
        "--adaptive_scale_mode",
        type=str,
        choices=["none", "zero_frac", "zero_frac_drift", "zero_frac_drift_coder"],
        default="none",
        help="Per-client adaptive delta_scale mode (default: none).",
    )
    parser.add_argument(
        "--target_zero_frac",
        type=float,
        default=0.90,
        help="Target fraction of zeros after delta quantization rounding (default: 0.90).",
    )
    parser.add_argument(
        "--delta_scale_min",
        type=float,
        default=1e-5,
        help="Lower clamp for adaptive delta_scale (default: 1e-5).",
    )
    parser.add_argument(
        "--delta_scale_max",
        type=float,
        default=1.0,
        help="Upper clamp for adaptive delta_scale (default: 1.0).",
    )
    parser.add_argument(
        "--adapt_rate",
        type=float,
        default=0.2,
        help="EMA rate for adapting delta_scale (0..1), higher adapts faster (default: 0.2).",
    )

    # ============================================================
    # Drift prior knobs (used in *_drift* modes)
    # ============================================================
    parser.add_argument(
        "--drift_alpha",
        type=float,
        default=1.0,
        help="scale_drift = drift_alpha * drift_rms (default: 1.0)",
    )
    parser.add_argument(
        "--drift_lambda",
        type=float,
        default=0.25,
        help="Blend weight for drift prior (0..1), default: 0.25",
    )

    # ============================================================
    # Coder-aware adaptive search knobs (used in *_coder mode)
    # ============================================================
    parser.add_argument(
        "--coder_aware_multipliers",
        type=str,
        default="0.7,0.85,1.0,1.15,1.3",
        help="Comma-separated multipliers around current scale to try (default: 0.7,0.85,1.0,1.15,1.3)",
    )
    parser.add_argument(
        "--coder_aware_zero_margin",
        type=float,
        default=0.05,
        help="Allow z_est up to target_zero_frac + margin during coder-aware search (default: 0.05)",
    )
    parser.add_argument(
        "--coder_aware_sample_frac",
        type=float,
        default=0.05,
        help="Fraction of quantized entries sampled for coder-aware bit estimation (default: 0.05).",
    )
    parser.add_argument(
        "--coder_aware_max_samples",
        type=int,
        default=250000,
        help="Hard cap on sampled quantized entries for coder-aware estimation (default: 250000).",
    )

    # ============================================================
    # Execution-context constraints (OPTIONAL; default disabled)
    # ============================================================
    parser.add_argument(
        "--uplink_byte_budget",
        type=int,
        default=0,
        help="Optional uplink byte budget (per-client payload). 0 disables. Candidates exceeding are rejected.",
    )
    parser.add_argument(
        "--max_uplink_encode_time_ms",
        type=float,
        default=0.0,
        help="Optional max uplink encode time in ms (per-client). 0 disables. Candidates exceeding are rejected.",
    )

    # ============================================================
    # Optional data collection
    # ============================================================
    parser.add_argument(
        "--collect_deltas",
        action="store_true",
        help="Collect quantized delta samples (x and u) during training and dump into the run folder.",
    )

    return parser


def create_compression(args: argparse.Namespace):
    name = args.compression_method
    delta_mode = (args.update_type == "delta")

    # Common kwargs used by most methods
    common = dict(
        num_bits=args.num_bits,
        delta_mode=delta_mode,
        delta_scale=args.delta_scale,
    )

    extras_by_method = {
        "golomb_rice": {"k": args.k},
        "adaptive_golomb_rice": {},
        "exp_golomb": {"k": args.k},
        "adaptive_exp_golomb": {},
        "leb128": {"k": args.k},
    }

    common_interface = {
        "quantization",
        "elias_gamma",
        "elias_delta",
        "huffman",
        "adaptive_leb128",
        "leb128",
        "golomb_rice",
        "adaptive_golomb_rice",
        "exp_golomb",
        "adaptive_exp_golomb",
        "baseline",
    }

    if name in common_interface:
        extras = extras_by_method.get(name, {})
        return get_compression_method(name, **common, **extras)

    return get_compression_method(name)


def main():
    args = build_arg_parser().parse_args()

    if args.dataset == "cifar10":
        train_data, test_data = load_cifar_data()
    else:
        train_data, test_data = load_mnist_data()

    client_data = create_client_data(train_data, args.num_clients)

    compression_method = create_compression(args)

    training_method = BasicTraining(
        TrainingConfig(
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            batch_size_eval=args.eval_batch_size,
            optimizer=args.optimizer,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            device=args.device,
        )
    )

    # Keep run_config as the single source of truth for experiment metadata.
    run_config: Dict[str, Any] = vars(args)
    run_config["collect_deltas"] = bool(args.collect_deltas)

    # Single source of truth: adaptive_scale_mode
    run_config["adaptive_compression"] = (run_config.get("adaptive_scale_mode", "none") != "none")

    # Resolve model id (defaults unchanged)
    model_id = (args.model or "").strip()
    if not model_id:
        model_id = default_model_for_dataset(args.dataset)

    # Validate dataset–model compatibility with clear error
    validate_model_for_dataset(model_id, args.dataset)

    # Store resolved model key in run_config (important for run_config.json)
    run_config["model"] = model_id

    sim = FederatedLearningSimulation(
        num_rounds=args.num_rounds,
        num_clients=args.num_clients,
        client_data=client_data,
        test_data=test_data,
        compression=compression_method,
        training=training_method,
        dataset=args.dataset,
        update_type=args.update_type,
        run_config=run_config,
        downlink_protocol=args.downlink_protocol,
    )

    sim.run()


if __name__ == "__main__":
    main()
