# Federated Learning with Communication Compression

This repository contains a **research-oriented federated learning (FL) simulation framework** focused on **communication efficiency**.  
It is designed for **research-level experimentation** with quantization, entropy coding, delta updates, adaptive compression, and **model–dataset exploration**, while producing **reproducible, paper-ready results**.

The framework emphasizes:
- **Exact control** over what is transmitted (full parameters vs. deltas)
- **Transparent accounting** of transmitted bits and bytes
- **Theory vs. empirical validation** of entropy coders on real FL updates
- **Explicit model selection and reproducibility** via a model registry

---

## Core ideas

- **Delta-based FL**: clients transmit parameter updates instead of full models
- **Quantization + entropy coding**: realistic uplink compression pipelines
- **Empirical validation**: measure real update distributions from MNIST/CIFAR
- **Theory comparison**: expected bits under Laplace models vs. measured distributions
- **Model registry**: explicit, validated mapping between datasets and models

---

## Repository structure

```
.
├── fl_compression/           # Compression framework (quantization, coders, methods)
│   ├── registry.py           # Method registry + factory (public API)
│   ├── bitstream.py
│   ├── mappings.py
│   ├── quant.py
│   ├── tensor_codec.py
│   ├── coders/
│   └── methods/
├── federated_utils.py        # FL simulation loop + delta logic
├── models/                   # Dataset-specific models + registry
│   ├── mnist.py              # MNIST models (MLP, CNN)
│   ├── cifar.py              # CIFAR-10 VGG models (GroupNorm)
│   ├── registry.py           # Model registry + validation
│   └── __init__.py
├── models.py                 # Backwards-compatible shim (temporary)
├── train_utils.py
├── data_utils.py
├── result_utils.py
├── main.py                   # Experiment CLI entrypoint
├── run_sweep.py              # Batch experiment runner (supports model sweeps)
├── tools/
├── tests/                    # Pytest-based validation
└── README.md
```

---

## Model registry (NEW)

Models are selected via **stable string identifiers**, validated against datasets, and stored in `run_config.json` for full reproducibility.

### Available models

| Model ID        | Dataset   | Description |
|-----------------|-----------|-------------|
| `improved_mlp`  | MNIST     | Improved MLP with LayerNorm + Dropout (**default for MNIST**) |
| `cnn_mnist`     | MNIST     | Simple CNN for MNIST |
| `vgg11_gn`      | CIFAR-10  | VGG11 with GroupNorm (**default for CIFAR-10**) |

### Defaults

- **MNIST → `improved_mlp`**
- **CIFAR-10 → `vgg11_gn`**

Defaults are applied automatically if `--model` is omitted.

### CLI usage

```bash
python main.py   --dataset mnist   --model cnn_mnist   --update_type delta   --compression_method leb128
```

If an incompatible model–dataset pair is selected, execution fails early with a clear error.

---

## Public compression API

All compression methods are accessed through a **stable registry API**:

```python
from fl_compression.registry import get_compression_method

method = get_compression_method("leb128", num_bits=8, delta_mode=True)
payload = method.compress(state_dict)
state_dict_recovered = method.decompress(payload)
```

---

## Supported compression methods

### Baselines
- **baseline** – raw pickle serialization (no compression)
- **quantization**
- **torch_quantization**
- **ternary**

### Integer entropy coders
- **elias_gamma**
- **elias_delta**
- **golomb_rice**
- **adaptive_golomb_rice**
- **exp_golomb**
- **adaptive_exp_golomb**
- **leb128**
- **adaptive_leb128** (adaptive varint payload selection)
- **huffman**

### Wrapper
- **lzma**

All integer coders support **delta mode** using fixed-scale quantization.

---

## Running experiments

Basic example:

```bash
python main.py   --dataset mnist   --update_type delta   --compression_method leb128   --delta_scale 0.02
```

### Sweeping models

```bash
python run_sweep.py   --datasets mnist   --models improved_mlp cnn_mnist
```

If `--models` is omitted, dataset defaults are used.

---

## Testing

Run:

```bash
pytest -q
```

Tests validate:
- model registry correctness
- forward-pass shape sanity for all models
- dataset–model compatibility
- compression round-trip correctness

---

## Research notes

- Delta distributions are approximately Laplace near zero
- Adaptive Exp-Golomb and varint tuning exploit empirical deviations
- Explicit model control avoids confounding compression results
 Adaptive varint (LEB128) payload selection dynamically chooses the bit-width minimizing expected code length based on observed update statistics.
- 
---

## License / usage

This codebase is intended for **research and educational use**.
