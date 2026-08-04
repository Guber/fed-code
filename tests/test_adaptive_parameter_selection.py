import pickle

import pytest
import torch

from federated_utils import (
    _quantized_values_u_for_compression,
    _quantized_values_u_from_update,
    _select_adaptive_integer_parameter,
)
from fl_compression.methods.adaptive_exp_golomb_method import AdaptiveExpGolombMethod
from fl_compression.methods.adaptive_golomb_rice_method import AdaptiveGolombRiceMethod
from fl_compression.methods.adaptive_leb2k_method import AdaptiveLeb2kMethod


def test_delta_selector_uses_same_fixed_scale_stream_as_encoder() -> None:
    update = {"weight": torch.tensor([-0.02, -0.01, 0.0, 0.01, 0.02])}
    codec = AdaptiveGolombRiceMethod(
        num_bits=8, delta_mode=True, delta_scale=0.01
    )

    exact = _quantized_values_u_for_compression(codec, update)
    legacy_fixed_scale = _quantized_values_u_from_update(
        update, delta_scale=0.01, num_bits=8
    )

    assert exact == legacy_fixed_scale


def test_full_rice_selector_uses_symmetric_stream_and_can_choose_k7() -> None:
    # Symmetric quantization maps these extrema to -127/+127.  Their zigzag
    # values require k=7, which the old fixed-scale proxy/search could miss.
    update = {"weight": torch.tensor([-1.0, 1.0]).repeat(128)}
    codec = AdaptiveGolombRiceMethod(num_bits=8, delta_mode=False)

    assert codec.k_max == 7
    assert _select_adaptive_integer_parameter(codec, update) == 7

    payload = pickle.loads(codec.compress(update))
    assert payload["meta"]["k_current"] == 7


@pytest.mark.parametrize(
    "codec, metadata_key",
    [
        (AdaptiveExpGolombMethod(num_bits=8, delta_mode=False), "k_current"),
        (AdaptiveLeb2kMethod(num_bits=8, delta_mode=False), "varint_payload_bits_current"),
    ],
)
def test_selected_parameter_is_used_for_same_full_payload(codec, metadata_key) -> None:
    update = {"weight": torch.linspace(-1.0, 1.0, 257)}
    selected = _select_adaptive_integer_parameter(codec, update)
    payload = pickle.loads(codec.compress(update))

    assert selected is not None
    assert payload["meta"][metadata_key] == selected
