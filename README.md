# Federated Learning with Communication Compression

This repository contains a **research-oriented federated learning (FL) simulation framework** focused on **communication efficiency**.  
It is designed for **research-level experimentation** with quantization, entropy coding, delta updates, adaptive compression, and **model–dataset exploration**, while producing **reproducible, paper-ready results**.

For an end-to-end demonstration of the framework—including the complete
five-seed MNIST, CIFAR-10, FEMNIST, and Sent140 experiment sequence and the
commands used to generate the journal tables and figures—see the
[full journal experiment reproduction guide](paper_experiments_reproduction.md).

The framework emphasizes:
- **Exact control** over what is transmitted (full parameters vs. deltas)
- **Transparent accounting** of transmitted bits and bytes
- **Theory vs. empirical validation** of entropy coders on real FL updates
- **Explicit model selection and reproducibility** via a model registry
- **Resumable simulations** via per-round checkpoints

---

## Core ideas

- **Delta-based FL**: clients transmit parameter updates instead of full models
- **Quantization + entropy coding**: realistic uplink compression pipelines
- **Empirical validation**: measure real update distributions from MNIST/CIFAR
- **Theory comparison**: expected bits under Laplace models vs. measured distributions
- **TaskSpec abstraction**: explicit task definitions with `build_client_datasets()`, `loss_fn()`, `metrics_fn()`
- **Model registry**: explicit, validated mapping between datasets and models
- **Checkpointed execution**: long simulations can be stopped and resumed later

---

## Repository structure

```text
.
├── fl_compression/           # Compression framework (quantization, coders, methods)
│   ├── registry.py           # Method registry + factory (public API)
│   ├── bitstream.py
│   ├── mappings.py
│   ├── quant.py
│   ├── tensor_codec.py
│   ├── coders/
│   └── methods/
├── federated_utils.py        # FL simulation loop + delta logic + resume/checkpoint handling
├── models/                   # Dataset-specific models + registry
│   ├── mnist.py              # MNIST models (MLP, CNN)
│   ├── cifar.py              # CIFAR-10 VGG models (GroupNorm)
│   ├── registry.py           # Model registry + validation
│   ├── tasks/                # Task specifications (TaskSpec abstraction)
│   │   ├── base.py           # Abstract TaskSpec base class
│   │   ├── image_classification.py  # MNIST/CIFAR task spec
│   │   └── leaf_femnist.py   # LEAF FEMNIST task spec
│   └── __init__.py
├── models.py                 # Backwards-compatible shim (temporary)
├── train_utils.py
├── data_utils.py
├── result_utils.py           # Results, plots, CSVs, checkpoint save/load helpers
├── main.py                   # Experiment CLI entrypoint
├── run_sweep.py              # Batch experiment runner (supports model sweeps)
├── tools/
├── tests/                    # Pytest-based validation
└── README.md
```

---

## Model registry

Models are selected via **stable string identifiers**, validated against datasets, and stored in `run_config.json` for full reproducibility.

### Available models

| Model ID                  | Dataset        | Description |
|---------------------------|----------------|-------------|
| `improved_mlp`            | MNIST          | Improved MLP with LayerNorm + Dropout (**default for MNIST**) |
| `cnn_mnist`               | MNIST          | Simple CNN for MNIST |
| `cnn_femnist`             | LEAF FEMNIST   | CNN for LEAF FEMNIST (62 classes, **default for leaf:femnist**) |
| `stacked_lstm_shakespeare` | LEAF Shakespeare | Stacked LSTM for next-character prediction (80 classes, **default for leaf:shakespeare**) |
| `stacked_lstm_sent140`    | LEAF sent140   | Stacked LSTM for Twitter sentiment (2 classes, **default for leaf:sent140**) |
| `vgg11_gn`                | CIFAR-10       | VGG11 with GroupNorm (**default for CIFAR-10**) |

### Defaults

- **MNIST → `improved_mlp`**
- **CIFAR-10 → `vgg11_gn`**
- **LEAF FEMNIST → `cnn_femnist`**
- **LEAF Shakespeare → `stacked_lstm_shakespeare`**
- **LEAF sent140 → `stacked_lstm_sent140`**

Defaults are applied automatically if `--model` is omitted.

### CLI usage

```bash
python main.py \
  --dataset mnist \
  --model cnn_mnist \
  --update_type delta \
  --compression_method leb128
```

If an incompatible model–dataset pair is selected, execution fails early with a clear error.

---

## TaskSpec abstraction

The framework uses **TaskSpec** to abstract dataset-specific logic. Each task provides:
- `build_client_datasets()` - Create per-client data partitions
- `collate_fn()` - Batch collation for DataLoader
- `loss_fn()` - Loss computation
- `metrics_fn()` - Evaluation metrics (e.g., accuracy)

### Available tasks

| Task ID           | Description |
|-------------------|-------------|
| `mnist`           | MNIST digit classification (10 classes) |
| `cifar10`         | CIFAR-10 image classification (10 classes) |
| `leaf:femnist`    | LEAF FEMNIST character classification (62 classes) |
| `leaf:shakespeare` | LEAF Shakespeare next-character prediction (80 classes) |
| `leaf:sent140`    | LEAF sent140 Twitter sentiment (2 classes) |

### Programmatic usage

```python
from models.tasks import get_task_spec

task = get_task_spec("mnist")
train_data, test_data = task.load_data()
result = task.build_client_datasets(train_data, test_data, num_clients=10)

client_data = result["train_client_datasets"]
test_dataset = result["test_dataset"]
client_ids = result["client_ids"]
```

### CLI usage

The CLI automatically uses TaskSpec based on `--dataset`:

```bash
python main.py --dataset mnist --num_clients 10
python main.py --dataset cifar10 --num_clients 5
python main.py --dataset leaf:femnist --leaf_root ./data/leaf --max_clients 20
```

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
- **adaptive_varint** – adaptive varint payload selection (per-block optimization)
- **adaptive_leb128** – DEPRECATED, alias for adaptive_varint
- **huffman**

### Wrapper
- **lzma**

All integer coders support **delta mode** using fixed-scale quantization.

---

## Running experiments

Basic example:

```bash
python main.py \
  --dataset mnist \
  --update_type delta \
  --compression_method leb128 \
  --delta_scale 0.02
```

### Explicit model selection

```bash
python main.py \
  --dataset mnist \
  --model improved_mlp \
  --update_type delta \
  --compression_method exp_golomb \
  --k 2
```

### Fixed run name

Use `--run_name` when you want a predictable output folder name instead of an auto-generated timestamp:

```bash
python main.py \
  --run_name mnist_leb128_test \
  --dataset mnist \
  --update_type delta \
  --compression_method leb128
```

This creates:

```text
results/runs/mnist_leb128_test/
```

### Periodic checkpointing

Simulations now support resumable execution.  
Use `--checkpoint_every` to control how often a checkpoint is written:

```bash
python main.py \
  --dataset mnist \
  --update_type delta \
  --compression_method leb128 \
  --checkpoint_every 1
```

Default is:

```text
--checkpoint_every 1
```

which means a resumable checkpoint is saved after every round.

---

## Resuming a simulation

To continue a previously started run, point `--resume_from` to an existing run folder:

```bash
python main.py \
  --resume_from results/runs/mnist_leb128_test \
  --num_rounds 20
```

Behavior:
- the latest checkpoint from that run folder is loaded
- the saved global model state is restored
- metric history is restored
- adaptive per-client state is restored
- the simulation continues from the next unfinished round

### Important note about `--num_rounds`

`--num_rounds` always means the **total intended number of rounds**, not “how many extra rounds to run”.

Example:
- first run with `--num_rounds 5`
- later resume with `--num_rounds 20`

The resumed run continues from round 6 and stops after round 20.

---

## What is stored in a checkpoint

Each checkpoint stores the minimum state needed to resume the FL simulation consistently, including:
- completed round index
- global model weights
- accuracy history
- uplink compression history
- downlink compression history
- per-client adaptive delta-scale state
- per-client observed uplink encode-cost state
- resolved run configuration metadata

This is sufficient because each round rebuilds local client training from the current global model, so client optimizer state is not required for the current simulation design.

---

## Run folder contents

A typical run folder now looks like this:

```text
results/runs/<run_name>/
├── run_config.json
├── training_results.csv
├── accuracy_plot.png
├── latest_checkpoint.pt
├── resume_info.json              # only created after a resumed run
├── resume_run_config.json        # only created after a resumed run
├── checkpoints/
│   ├── round_0001.pt
│   ├── round_0002.pt
│   └── ...
├── uplink_codeword_stats_round_1.json
├── uplink_constraints_round_1.json   # only if constraint options are enabled
└── ...
```

---

## Sweeping models

```bash
python run_sweep.py \
  --datasets mnist \
  --models improved_mlp cnn_mnist
```

If `--models` is omitted, dataset defaults are used.

---

## LEAF Datasets

This framework supports LEAF benchmark datasets via **TaskSpec**:
- `leaf:femnist` – handwritten character classification (62 classes)
- `leaf:shakespeare` – next-character prediction on Shakespeare (80 classes)
- `leaf:sent140` – Twitter sentiment analysis (2 classes)

### One-time setup

LEAF datasets must be preprocessed from the official [LEAF repository](https://github.com/TalwalkarLab/leaf). Run the setup script once:

```bash
python scripts/setup_leaf.py --dataset femnist --leaf_root ./data/leaf
python scripts/setup_leaf.py --dataset shakespeare --leaf_root ./data/leaf
python scripts/setup_leaf.py --dataset sent140 --leaf_root ./data/leaf
```

This will:
1. Clone the LEAF repository (if not present)
2. Run the preprocessing script for the requested dataset
3. If official preprocessing fails for FEMNIST, automatically falls back to an internal Python converter that reads raw NIST SD19 data and generates LEAF-compatible JSON shards
4. Move the output to `./data/leaf/<dataset>/data/`

The setup is **idempotent** – running again is safe if data already exists.

### Full Dataset vs Sampled Subset

By default, LEAF preprocessing samples a subset of users to reduce dataset size:

| Dataset | Default Sampling | Full Dataset (--full_dataset) |
|---------|-----------------|-------------------------------|
| Shakespeare | ~5% (~56 users) | 100% (1129 users) |
| FEMNIST | 20% (~200-300 users) | 100% |
| Sent140 | 20% | 100% |

To get the **full Shakespeare dataset** (1129 users):

```bash
python scripts/setup_leaf.py --dataset shakespeare --leaf_root ./data/leaf --full_dataset
```

> **Note**: The Shakespeare LEAF convergence preset uses a **118-device subsample** (matching the LEAF paper's experimental configuration), not all 1129 users. Use `--client_pool_size 118` to match the paper exactly.

### Training with LEAF

```bash
python main.py \
  --dataset leaf:femnist \
  --leaf_root ./data/leaf \
  --update_type delta \
  --compression_method leb128 \
  --num_rounds 10 \
  --epochs 5
```

### LEAF Convergence Presets

This framework provides **LEAF-style presets** for each LEAF dataset. These presets mirror the experimental configurations described in the LEAF paper and are designed for reproducibility. Preset values are automatically applied when using LEAF datasets (unless explicitly overridden).

> **Note**: Presets are overridable - any parameter can be specified on the command line to override the preset.

#### Shakespeare (LEAF-style Convergence Setup)

LEAF reports **1,129 total Shakespeare users**. The preset uses a **118-device subsample** with **10 clients per round**:

```bash
python main.py \
  --dataset leaf:shakespeare \
  --leaf_root ./data/leaf \
  --compression_method baseline \
  --num_rounds 20 \
  --num_clients 10 \
  --lr 0.8 \
  --epochs 1 \
  --batch_size 5
```

This configuration aligns with the LEAF paper's Shakespeare convergence experiment (Appendix B):
- Pool size: 118 users
- Clients per round: 10
- Learning rate: 0.8
- Sequence length: 80
- Model: stacked LSTM (256 hidden, 8-dim embedding)

#### Sent140 (LEAF-style Setup)

The preset uses **bag-of-words logistic regression** with parameters from the LEAF paper:

```bash
python main.py  --dataset leaf:sent140  --leaf_root ./data/leaf  --compression_method baseline  --num_rounds 20  --lr 3e-4  --epochs 1
```

#### FEMNIST (LEAF-style Setup)

> **Note**: FEMNIST has multiple valid experimental configurations in the LEAF paper. This preset represents **one specific choice** (Section 4.X setup with 5% pool sampling and 10 clients per round), not a universal constant.

```bash
python main.py --dataset leaf:femnist --leaf_root ./data/leaf --num_rounds 20 --pool_size_frac 0.05 --num_clients 10 --lr 4e-3 --epochs 1
```

#### Client Pool and Per-Round Sampling

The framework distinguishes between:
- **Client pool size**: Total number of LEAF users loaded (via `--client_pool_size` or `--pool_size_frac`)
- **Clients per round**: Number of users sampled each training round (via `--num_clients`)

When pool size > clients per round, the simulation **samples clients each round** (deterministic via `--seed`):

```bash
python main.py  --dataset leaf:shakespeare  --leaf_root ./data/leaf  --client_pool_size 118  --num_clients 10  --seed 42
```

Use `--seed` for reproducible per-round sampling. The same seed produces the same client samples across runs.

### Deterministic client selection

LEAF uses native users from the preprocessed data. Use `--seed` for reproducible subsampling:

```bash
python main.py \
  --dataset leaf:femnist \
  --leaf_root ./data/leaf \
  --client_frac 0.3 \
  --seed 42
```

- `--client_frac` – fraction of LEAF users to use (default: 1.0 = all)
- `--max_clients` – optional cap on number of users
- `--seed` – deterministic selection across runs (also stored in run config)

### Determinism

Runs are deterministic by default given the same seed, but minor deviations may still occur due to hardware or CUDA kernel-level non-determinism.

Run:

```bash
pytest -q
```

Tests validate:
- model registry correctness
- forward-pass shape sanity for all models
- dataset–model compatibility
- compression round-trip correctness
- simulation resume correctness
- LEAF shard loading and merging
- deterministic client subsampling

### LEAF-specific tests

`tests/test_leaf.py` contains:

**Unit tests** (always run):
- Shard merge validation
- Malformed JSON handling
- Duplicate user detection
- Hierarchy preservation
- Deterministic user subsampling
- `--leaf_root` validation

**Integration tests** (skip if data missing):
- Real FEMNIST data loading from `./data/leaf/femnist/data/`

Run LEAF tests:

```bash
pytest -q tests/test_leaf.py
```

### Resume test

A dedicated test verifies that:
1. a simulation runs for one round and writes a checkpoint
2. the simulation is resumed from that checkpoint
3. the final result matches an uninterrupted run with the same deterministic setup

---

## Research notes

- TaskSpec abstraction provides clean separation between dataset handling and simulation logic
- Delta distributions are approximately Laplace near zero
- Adaptive Exp-Golomb and varint tuning exploit empirical deviations
- Explicit model control avoids confounding compression results
- Adaptive varint (LEB128) payload selection dynamically chooses the bit-width minimizing expected code length based on observed update statistics
- Resumable execution makes longer benchmark campaigns more practical and less fragile

---

## License / usage

This codebase is intended for **research and educational use**.

