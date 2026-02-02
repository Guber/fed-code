# FEDCODE – run_sweep.py Usage Examples (One‑Liners)

This document contains **ready‑to‑run one‑line commands** for `run_sweep.py`.
All examples:
- are single‑line shell commands
- include `--collect_deltas`
- are fully reproducible via `sweep_config.json`

---

## Method groups

**Static methods** (no internal adaptation):
`baseline quantization elias_gamma elias_delta golomb_rice exp_golomb leb128 huffman`

**Adaptive methods** (internal parameter adaptation):
`adaptive_golomb_rice adaptive_exp_golomb adaptive_leb128`

---

## 1. All static methods on MNIST

```bash
python run_sweep.py --device cuda --datasets mnist --methods baseline quantization elias_gamma elias_delta golomb_rice exp_golomb leb128 huffman --collect_deltas
```

---

## 2. All adaptive methods on MNIST

```bash
python run_sweep.py --datasets mnist --methods adaptive_golomb_rice adaptive_exp_golomb adaptive_leb128 --collect_deltas
```

---

## 3. All static methods on CIFAR‑10

```bash
python run_sweep.py --datasets cifar10 --methods baseline quantization elias_gamma elias_delta golomb_rice exp_golomb leb128 huffman --collect_deltas
```

---

## 4. All adaptive methods on CIFAR‑10

```bash
python run_sweep.py --datasets cifar10 --methods adaptive_golomb_rice adaptive_exp_golomb adaptive_leb128 --collect_deltas
```

---

## 5. Static parameter sweeps (separate calls)

### 5.1 Exp‑Golomb – sweep k (MNIST)

```bash
python run_sweep.py --datasets mnist --methods exp_golomb --k 0 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb --k 1 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb --k 2 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb --k 3 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb --k 4 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb --k 6 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb --k 8 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb --k 10 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb --k 12 --collect_deltas
```

### 5.2 Golomb‑Rice – sweep k (MNIST)

```bash
python run_sweep.py --datasets mnist --methods golomb_rice --k 0 --collect_deltas
python run_sweep.py --datasets mnist --methods golomb_rice --k 1 --collect_deltas
python run_sweep.py --datasets mnist --methods golomb_rice --k 2 --collect_deltas
python run_sweep.py --datasets mnist --methods golomb_rice --k 3 --collect_deltas
python run_sweep.py --datasets mnist --methods golomb_rice --k 4 --collect_deltas
python run_sweep.py --datasets mnist --methods golomb_rice --k 5 --collect_deltas
python run_sweep.py --datasets mnist --methods golomb_rice --k 6 --collect_deltas
python run_sweep.py --datasets mnist --methods golomb_rice --k 7 --collect_deltas
python run_sweep.py --datasets mnist --methods golomb_rice --k 8 --collect_deltas
```

### 5.3 LEB128 / varint payload sweep (MNIST)

```bash
python run_sweep.py --datasets mnist --methods leb128 --k 5 --collect_deltas
python run_sweep.py --datasets mnist --methods leb128 --k 6 --collect_deltas
python run_sweep.py --datasets mnist --methods leb128 --k 7 --collect_deltas
```

---

## 6. Adaptive experiments by mechanism

### 6.1 Adaptive codeword distribution

```bash
python run_sweep.py --datasets mnist --methods adaptive_exp_golomb adaptive_golomb_rice adaptive_leb128 --collect_deltas
```

---

### 6.2 Adaptivity based on model state (local/global)

```bash
python run_sweep.py --datasets mnist --methods golomb_rice exp_golomb leb128 elias_gamma elias_delta huffman --collect_deltas --extra_main_args --adaptive_scale_mode zero_frac
```

```bash
python run_sweep.py --datasets mnist --methods golomb_rice exp_golomb leb128 --collect_deltas --extra_main_args --adaptive_scale_mode zero_frac_drift
```

---

### 6.3 Adaptivity based on execution context (coder‑aware)

```bash
python run_sweep.py --datasets mnist --methods golomb_rice exp_golomb leb128 elias_gamma elias_delta huffman --collect_deltas --extra_main_args --adaptive_scale_mode zero_frac_drift_coder
```

```bash
python run_sweep.py --datasets mnist --methods golomb_rice exp_golomb leb128 --collect_deltas --extra_main_args --adaptive_scale_mode zero_frac_drift_coder --coder_aware_sample_frac 0.02 --coder_aware_max_samples 100000
```

---

## 7. Additional high‑value experiments

### 7.1 Adaptive smoothing sweep

```bash
python run_sweep.py --datasets mnist --methods adaptive_exp_golomb adaptive_golomb_rice --smoothing 3 --collect_deltas
python run_sweep.py --datasets mnist --methods adaptive_exp_golomb adaptive_golomb_rice --smoothing 6 --collect_deltas
python run_sweep.py --datasets mnist --methods adaptive_exp_golomb adaptive_golomb_rice --smoothing 12 --collect_deltas
python run_sweep.py --datasets mnist --methods adaptive_exp_golomb adaptive_golomb_rice --smoothing 24 --collect_deltas
```

---

### 7.2 Delta‑scale sensitivity

```bash
python run_sweep.py --datasets mnist --methods exp_golomb golomb_rice leb128 --delta_scale 0.0005 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb golomb_rice leb128 --delta_scale 0.001 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb golomb_rice leb128 --delta_scale 0.002 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb golomb_rice leb128 --delta_scale 0.005 --collect_deltas
python run_sweep.py --datasets mnist --methods exp_golomb golomb_rice leb128 --delta_scale 0.01 --collect_deltas
```

---

### 7.3 Time‑complexity profiling

```bash
python run_sweep.py --datasets cifar10 --methods baseline quantization golomb_rice adaptive_golomb_rice exp_golomb adaptive_exp_golomb leb128 adaptive_leb128 huffman --num_rounds 30 --epochs 1 --device cuda --collect_deltas
```

---

**Notes**
- Each command produces stacked plots, per‑metric plots, a time‑complexity plot, `sweep_results.csv`, and `sweep_config.json`.
- All commands are intentionally single‑line for easy copy‑paste into terminals, scripts, or experiment logs.

