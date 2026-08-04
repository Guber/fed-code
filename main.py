from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional

from data_utils import load_mnist_data, load_cifar_data
from fl_compression.registry import get_compression_method
from train_utils import BasicTraining, TrainingConfig
from federated_utils import FederatedLearningSimulation
from models.registry import default_model_for_dataset, validate_model_for_dataset
from models.tasks import get_task_spec


LEAF_PRESETS = {
    "leaf:shakespeare": {
        "model": "stacked_lstm_shakespeare",
        "pool_size": 118,
        "num_clients": 10,
        "lr": 0.8,
        "epochs": 1,
        "batch_size": 5,
    },
    "leaf:sent140": {
        "model": "bag_of_words_logreg",
        "leaf_root": "./data/leaf",
        "pool_size_frac": 0.2,
        "num_clients": 20,
        "lr": 0.01,
        "epochs": 2,
        "batch_size": 32,
    },
    "leaf:femnist": {
        "model": "cnn_femnist",
        "pool_size_frac": 0.05,
        "num_clients": 10,
        "lr": 4e-3,
        "epochs": 1,
        "batch_size": 32,
    },
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Federated Learning Simulation")

    # ============================================================
    # Core simulation control
    # ============================================================
    parser.add_argument("--num_clients", type=int, default=5, help="Number of clients (default: 5). For LEAF datasets, caps the number of users selected from preprocessed data.")
    parser.add_argument("--num_rounds", type=int, default=10, help="Number of training rounds (default: 10)")
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Optional fixed run folder name under results/runs/. Useful for tests or manual organization.",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to an existing results/runs/<run_name> folder to resume from.",
    )
    parser.add_argument(
        "--checkpoint_every",
        type=int,
        default=10,
        help="Save a resumable checkpoint every N rounds (default: 10).",
    )

    # ============================================================
    # Dataset & model selection
    # ============================================================
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["mnist", "cifar10", "leaf:femnist", "leaf:sent140", "leaf:shakespeare"],
        default="mnist",
        help="Dataset to use.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model id to use. If omitted, uses dataset default.",
    )

    # LEAF-specific dataset selection
    parser.add_argument(
        "--leaf_root",
        type=str,
        default=None,
        help="Root directory containing LEAF preprocessed datasets.",
    )
    parser.add_argument(
        "--client_frac",
        type=float,
        default=1.0,
        help="Fraction of native LEAF users to keep (deterministic via --seed).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Global seed used for reproducible LEAF user subsampling and IID data partitioning.",
    )
    parser.add_argument(
        "--client_pool_size",
        type=int,
        default=None,
        help="Number of clients in the pool for LEAF datasets (enables per-round sampling when pool > num_clients). Shakespeare preset: 118.",
    )
    parser.add_argument(
        "--pool_size_frac",
        type=float,
        default=None,
        help="Fraction of LEAF users to include in the pool. FEMNIST preset: 0.05 (5%%). Overrides --client_pool_size if both set.",
    )
    parser.add_argument(
        "--min_train_samples_per_user",
        type=int,
        default=3,
        help="Minimum train samples per user for LEAF datasets (default: 3).",
    )
    parser.add_argument(
        "--min_test_samples_per_user",
        type=int,
        default=1,
        help="Minimum test samples per user for LEAF datasets (default: 1).",
    )
    parser.add_argument(
        "--leaf_stat_test_frac",
        type=float,
        default=0.0,
        help="Fraction of each client's data to use for per-client test eval (0=disabled, 0.2=20%%). Enables stat_metrics.csv for non-LEAF datasets.",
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
            "leb2k",
            "adaptive_leb2k",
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
    parser.add_argument("--class_weights", type=str, default=None, help="Class weights for loss (e.g., '1.0,1.5' for class 0,1 respectively). Default: None (balanced)")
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
        default="0.25,0.4,0.55,0.7,0.85,1.0,1.15,1.3,1.6,2.0,2.5,3.0",
        help="Comma-separated multipliers around current scale to try (default: 0.25,0.4,0.55,0.7,0.85,1.0,1.15,1.3,1.6,2.0,2.5,3.0)",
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
    parser.add_argument(
        "--auto_plot",
        action="store_true",
        help="Automatically generate plots and summary after training completes.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose per-client logging during training.",
    )
    parser.add_argument(
        "--debug_eval",
        action="store_true",
        help="Enable evaluation diagnostics (target/pred distributions, confusion matrix).",
    )
    parser.add_argument(
        "--debug_adaptive",
        action="store_true",
        help="Enable debug logging for adaptive compression (scale, k, bits per round).",
    )

    return parser


def create_compression(args: argparse.Namespace):
    name = args.compression_method
    delta_mode = (args.update_type == "delta")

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
        "leb2k": {"k": args.k},
    }

    common_interface = {
        "quantization",
        "elias_gamma",
        "elias_delta",
        "huffman",
        "leb2k",
        "adaptive_leb2k",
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


def _load_dataset_and_clients(args: argparse.Namespace):
    task_spec = get_task_spec(args.dataset)

    if args.dataset.startswith("leaf:") and not args.leaf_root:
        raise ValueError(
            f"--leaf_root is required when using a LEAF dataset such as '{args.dataset}'."
        )

    pool_size = args.client_pool_size
    pool_size_frac = args.pool_size_frac

    if args.dataset.startswith("leaf:"):
        result = task_spec.build_client_datasets(
            train_data=None,
            test_data=None,
            num_clients=args.num_clients,
            client_frac=args.client_frac,
            seed=args.seed,
            leaf_root=args.leaf_root,
            leaf_stat_test_frac=args.leaf_stat_test_frac,
            pool_size=pool_size,
            pool_size_frac=pool_size_frac,
            min_train_samples=args.min_train_samples_per_user,
            min_test_samples=args.min_test_samples_per_user,
            model=args.model,
        )
    else:
        train_data, test_data = task_spec.load_data()
        result = task_spec.build_client_datasets(
            train_data=train_data,
            test_data=test_data,
            num_clients=args.num_clients,
            client_frac=1.0,
            seed=args.seed,
            leaf_stat_test_frac=args.leaf_stat_test_frac,
        )

    return None, result["test_dataset"], result["train_client_datasets"], result["client_ids"], result.get("test_client_datasets"), result.get("client_hierarchies"), result.get("leaf_num_users")


def _apply_leaf_presets(args: argparse.Namespace) -> argparse.Namespace:
    dataset = args.dataset
    if dataset not in LEAF_PRESETS:
        return args

    preset = LEAF_PRESETS[dataset]
    new_args = argparse.Namespace(**vars(args))

    if args.model is None and "model" in preset:
        new_args.model = preset["model"]

    if args.client_pool_size is None and "pool_size" in preset:
        new_args.client_pool_size = preset["pool_size"]

    if args.pool_size_frac is None and "pool_size_frac" in preset:
        new_args.pool_size_frac = preset["pool_size_frac"]

    if args.lr == 0.01 and "lr" in preset:
        new_args.lr = preset["lr"]

    if args.epochs == 5 and "epochs" in preset:
        new_args.epochs = preset["epochs"]

    if args.batch_size == 32 and "batch_size" in preset:
        new_args.batch_size = preset["batch_size"]

    if args.num_clients == 5 and "num_clients" in preset:
        new_args.num_clients = preset["num_clients"]

    if args.leaf_root is None and "leaf_root" in preset:
        new_args.leaf_root = preset["leaf_root"]

    return new_args


def main():
    args = build_arg_parser().parse_args()

    args = _apply_leaf_presets(args)

    import random
    import numpy as np
    import torch

    seed = args.seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    print(f"[INFO] Deterministic mode enabled (seed={seed})")

    if args.class_weights is not None:
        args.class_weights = [float(x.strip()) for x in args.class_weights.split(",")]

    _train_data, test_data, client_data, client_ids, test_client_datasets, client_hierarchies, leaf_num_users = _load_dataset_and_clients(args)

    if args.dataset.startswith("leaf:"):
        print(f"\n{'='*60}")
        print(f"LEAF Dataset Summary: {args.dataset}")
        print(f"{'='*60}")
        print(f"Total available LEAF users: {leaf_num_users}")
        print(f"Selected pool size: {len(client_data)}")
        print(f"Clients per round: {args.num_clients}")
        
        train_samples = sum(len(d) for d in client_data)
        test_samples = len(test_data) if test_data else 0
        print(f"Total train samples: {train_samples}")
        print(f"Total test samples: {test_samples}")
        
        train_sizes = sorted([len(d) for d in client_data])
        print(f"Train samples per client: min={train_sizes[0]}, median={train_sizes[len(train_sizes)//2]}, max={train_sizes[-1]}")
        
        if args.dataset == "leaf:sent140" and test_data:
            from torch.utils.data import ConcatDataset
            label_counts = {0: 0, 1: 0}
            if isinstance(test_data, ConcatDataset):
                for ds in test_data.datasets:
                    for i in range(len(ds)):
                        _, label = ds[i]
                        label_counts[label] += 1
            print(f"Test label distribution: {label_counts}")
        
        print(f"{'='*60}\n")

    if args.dataset.startswith("leaf:") and args.client_pool_size is not None:
        actual_users = len(client_data)
        if actual_users < args.client_pool_size:
            print(
                f"\n[WARNING] Requested Shakespeare pool_size={args.client_pool_size}, "
                f"but only {actual_users} users available in data.\n"
                f"Hint: Re-run setup with --full_dataset to get all 1129 Shakespeare users:\n"
                f"  python scripts/setup_leaf.py --dataset shakespeare --leaf_root ./data/leaf --full_dataset\n"
            )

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
            class_weights=args.class_weights,
            device=args.device,
        )
    )

    run_config: Dict[str, Any] = vars(args)
    run_config["collect_deltas"] = bool(args.collect_deltas)
    run_config["adaptive_compression"] = (run_config.get("adaptive_scale_mode", "none") != "none")
    run_config["verbose_clients"] = bool(args.verbose)
    run_config["num_clients"] = int(args.num_clients)
    run_config["client_pool_size"] = args.client_pool_size
    run_config["pool_size_frac"] = args.pool_size_frac
    run_config["deterministic"] = True
    if client_ids is not None:
        run_config["client_ids"] = list(client_ids)
    if args.dataset.startswith("leaf:") and args.leaf_root:
        run_config["leaf_root"] = args.leaf_root
    if leaf_num_users:
        run_config["leaf_num_users"] = leaf_num_users

    model_id = (args.model or "").strip()
    if not model_id:
        model_id = default_model_for_dataset(args.dataset)

    validate_model_for_dataset(model_id, args.dataset)
    run_config["model"] = model_id

    client_pool_size = args.client_pool_size
    if client_pool_size is None:
        client_pool_size = len(client_data)

    sim = FederatedLearningSimulation(
        num_rounds=args.num_rounds,
        num_clients=int(args.num_clients),
        client_data=client_data,
        test_data=test_data,
        compression=compression_method,
        training=training_method,
        dataset=args.dataset,
        update_type=args.update_type,
        run_config=run_config,
        downlink_protocol=args.downlink_protocol,
        resume_from=args.resume_from,
        client_ids=client_ids,
        test_client_datasets=test_client_datasets,
        client_hierarchies=client_hierarchies,
        client_pool_size=client_pool_size,
        debug_eval=args.debug_eval,
        debug_adaptive=args.debug_adaptive,
    )

    sim.run()

    if args.auto_plot:
        run_path = sim.run_dir
        import sys as auto_sys
        auto_sys.argv = ["leaf_plotting", "--auto", "--run", run_path]
        import scripts.leaf_plotting as leaf_plotting
        leaf_plotting.main()


if __name__ == "__main__":
    main()
