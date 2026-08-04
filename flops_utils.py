"""
FLOPs estimation utilities for federated learning.

Provides model FLOPs calculation using ptflops library, with fallback
for unsupported architectures.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn


def get_model_input_size(model: nn.Module) -> Tuple[int, ...]:
    """
    Determine appropriate input size for FLOPs estimation based on model.

    Returns:
        Tuple of input dimensions (C, H, W) or (seq_len, vocab_size) for NLP models.
    """
    model_name = model.__class__.__name__.lower()

    if "lstm" in model_name or "rnn" in model_name:
        return (1, 25, 100)
    if "cnn" in model_name or "femnist" in model_name:
        return (1, 28, 28)
    if "mnist" in model_name:
        return (1, 28, 28)
    if "cifar" in model_name or "resnet" in model_name:
        return (3, 32, 32)
    if "sent140" in model_name:
        return (1, 25, 100)

    return (1, 28, 28)


def estimate_model_flops(
    model: nn.Module,
    input_size: Optional[Tuple[int, ...]] = None,
    device: str = "cpu",
) -> Optional[float]:
    """
    Estimate FLOPs per forward pass for a PyTorch model.

    Args:
        model: PyTorch model
        input_size: Input tensor shape (C, H, W) or (B, seq_len, embed_dim)
        device: Device to run estimation on

    Returns:
        FLOPs per forward pass, or None if estimation fails
    """
    try:
        from ptflops import get_model_complexity_info
    except ImportError:
        return None

    if input_size is None:
        input_size = get_model_input_size(model)

    model = model.to(device)
    model.eval()

    try:
        if len(input_size) == 3:
            input_res = (input_size[1], input_size[2])
            with get_model_complexity_info(
                model,
                input_res=input_res,
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False,
            ) as flops:
                return float(flops)
        else:
            return None
    except Exception:
        return None


def calculate_client_flops(
    model_flops: float,
    num_samples: int,
    batch_size: int,
    epochs: int,
) -> float:
    """
    Calculate total FLOPs for a client's local training.

    Args:
        model_flops: FLOPs per forward pass
        num_samples: Number of training samples
        batch_size: Batch size
        epochs: Number of local epochs

    Returns:
        Total FLOPs for client training
    """
    num_batches = max(1, num_samples // batch_size)
    total_flops = model_flops * num_batches * epochs * 2
    return total_flops


def get_model_flops_with_fallback(
    model: nn.Module,
    device: str = "cpu",
    known_flops: Optional[dict] = None,
) -> float:
    """
    Get model FLOPs with fallback to known values.

    Args:
        model: PyTorch model
        device: Device to run on
        known_flops: Dict of model_name -> flops for fallback

    Returns:
        FLOPs per forward pass
    """
    flops = estimate_model_flops(model, device=device)

    if flops is not None:
        return flops

    if known_flops is None:
        known_flops = {
            "SimpleCNN": 620000,
            "CNN_Femnist": 157000,
            "StackedLSTM": 2500000,
            "StackedLSTMShakespeare": 1800000,
            "BagOfWordsLogReg": 40000,
        }

    model_name = model.__class__.__name__
    return known_flops.get(model_name, 1000000)