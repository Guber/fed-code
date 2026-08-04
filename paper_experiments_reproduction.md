# Journal results reproduction

This guide follows the order of experiments, tables, and figures in the journal
Results section. Run every command from the repository root. Unless a command
states otherwise, experiments use seeds `1,2,3,4,5`, and generated artifacts
are written beneath `results/paper_tables/` or `results/paper_figures/`.

## Prerequisites

Before running these experiments, first follow the main [README](README.md) to
set up the project environment and install its Python dependencies. For the
FEMNIST and Sent140 experiments in Section 4, also complete the
[LEAF dataset setup](README.md#leaf-datasets) before starting any sweep. The
LEAF experiments expect preprocessed data beneath `./data/leaf` unless a
different `--leaf_root` is supplied.

Commands use `python` for portability. On Windows, replace it with
`.\.venv\Scripts\python.exe` when the virtual environment is not activated.
The selected interpreter must have the packages from `requirements.txt`
installed; figure generation specifically requires Matplotlib.

## 1. Static compression and communication reduction

### 1.1 Run the four static sweeps

MNIST delta updates (100 rounds):

```powershell
python tools/run_sweep.py --datasets mnist --methods baseline quantization elias_gamma elias_delta golomb_rice exp_golomb leb2k huffman --update_types delta --num_clients 5 --num_rounds 100 --epochs 1 --batch_size 128 --device cuda --num_bits 8 --delta_scale 0.01 --k 0 --seeds 1,2,3,4,5 --run_name journal_mnist_static_delta_100r_5seeds --collect_deltas --auto_plot
```

MNIST full updates (100 rounds, selected fixed parameter `k=3`):

```powershell
python tools/run_sweep.py --datasets mnist --methods baseline quantization elias_gamma elias_delta golomb_rice exp_golomb leb2k huffman --update_types full --num_clients 5 --num_rounds 100 --epochs 1 --batch_size 128 --device cuda --num_bits 8 --delta_scale 0.01 --k 3 --seeds 1,2,3,4,5 --run_name journal_mnist_static_full_k3_100r_5seeds --collect_deltas --auto_plot
```

CIFAR-10 delta updates (50 rounds):

```powershell
python tools/run_sweep.py --datasets cifar10 --methods baseline quantization elias_gamma elias_delta golomb_rice exp_golomb leb2k huffman --update_types delta --num_clients 5 --num_rounds 50 --epochs 5 --batch_size 5 --device cuda --num_bits 8 --delta_scale 0.01 --k 0 --seeds 1,2,3,4,5 --run_name journal_cifar10_static_delta_50r_5seeds --collect_deltas --auto_plot
```

CIFAR-10 full updates (50 rounds, selected fixed parameter `k=7`):

```powershell
python tools/run_sweep.py --datasets cifar10 --methods baseline quantization elias_gamma elias_delta golomb_rice exp_golomb leb2k huffman --update_types full --num_clients 5 --num_rounds 50 --epochs 5 --batch_size 5 --device cuda --num_bits 8 --delta_scale 0.01 --k 7 --seeds 1,2,3,4,5 --run_name journal_cifar10_static_full_k7_50r_5seeds --collect_deltas --auto_plot
```

The manuscript currently uses these reference sweeps:

- MNIST delta: `2026-06-08_21-50-37_journal_mnist_all_static_adaptive_100r_5seeds_delta`
- MNIST full: `2026-06-10_10-34-57_journal_mnist_all_static_adaptive_100r_5seeds_full`
- CIFAR-10 delta: `2026-06-12_10-11-37_journal_cifar_all_static_adaptive_50r_5seeds_delta`
- CIFAR-10 full: `2026-06-20_23-11-54_journal_cifar_all_static_adaptive_50r_5seeds_full`

### 1.2 Generate the static tables

These commands produce Tables
`tab:static-compression-mnist-delta-full` and
`tab:static-compression-cifar10-delta-full`.

```powershell
python tools/results_charting/generate_static_compression_table.py --results-root results/runs --delta-run 2026-06-08_21-50-37_journal_mnist_all_static_adaptive_100r_5seeds_delta --full-run 2026-06-10_10-34-57_journal_mnist_all_static_adaptive_100r_5seeds_full --combined --dataset mnist --uncertainty std-all --layout wide --output results/paper_tables/static_mnist_delta_full_std.tex
```

```powershell
python tools/results_charting/generate_static_compression_table.py --results-root results/runs --delta-run 2026-06-12_10-11-37_journal_cifar_all_static_adaptive_50r_5seeds_delta --full-run 2026-06-20_23-11-54_journal_cifar_all_static_adaptive_50r_5seeds_full --combined --dataset cifar10 --uncertainty std-all --layout wide --output results/paper_tables/static_cifar10_delta_full_std.tex
```

### 1.3 Generate the accuracy-over-rounds figure

These are the two panels of Figure `fig:accuracy-over-rounds-static`.

```powershell
python tools/results_charting/generate_accuracy_trajectories.py --results-root results/runs --delta-run 2026-06-08_21-50-37_journal_mnist_all_static_adaptive_100r_5seeds_delta --full-run 2026-06-10_10-34-57_journal_mnist_all_static_adaptive_100r_5seeds_full --dataset mnist --output results/paper_figures/mnist_accuracy_rounds.pdf
```

```powershell
python tools/results_charting/generate_accuracy_trajectories.py --results-root results/runs --delta-run 2026-06-12_10-11-37_journal_cifar_all_static_adaptive_50r_5seeds_delta --full-run 2026-06-20_23-11-54_journal_cifar_all_static_adaptive_50r_5seeds_full --dataset cifar10 --output results/paper_figures/cifar10_accuracy_rounds.pdf
```

### 1.4 Generate the static communication/runtime scatter figure

These are the two delta-update panels of Figure
`fig:scatter-reduction-static`.

```powershell
python tools/results_charting/generate_static_compression_scatter.py --results-root results/runs --run-sweep-name 2026-06-08_21-50-37_journal_mnist_all_static_adaptive_100r_5seeds_delta --dataset mnist --y-metric total_communication_reduction_percent --output results/paper_figures/pareto_mnist_delta.pdf
```

```powershell
python tools/results_charting/generate_static_compression_scatter.py --results-root results/runs --run-sweep-name 2026-06-12_10-11-37_journal_cifar_all_static_adaptive_50r_5seeds_delta --dataset cifar10 --y-metric total_communication_reduction_percent --output results/paper_figures/pareto_cifar10_delta.pdf
```

## 2. Delta-scale and encoded-representation measurements

### 2.1 Run the 8-bit versus 16-bit precision sweeps

```powershell
python tools/run_sweep.py --datasets mnist --methods quantization --update_types delta --num_clients 5 --num_rounds 20 --epochs 1 --batch_size 128 --device cuda --num_bits 8,16 --delta_scale 0.01 --k 7 --seeds 1,2,3,4,5 --run_name journal_mnist_quantization_bits_8_16_delta_20r_5seeds --collect_deltas --auto_plot
```

```powershell
python tools/run_sweep.py --datasets cifar10 --methods quantization --update_types delta --num_clients 5 --num_rounds 20 --epochs 5 --batch_size 5 --device cuda --num_bits 8,16 --delta_scale 0.0003 --k 7 --seeds 1,2,3,4,5 --run_name journal_cifar10_quantization_bits_8_16_delta_20r_5seeds --collect_deltas --auto_plot
```

Generate Table `tab:quantization-precision-mnist-cifar`:

```powershell
python tools/results_charting/generate_quantization_precision_table.py --results-root results/runs --mnist-run 2026-07-31_16-05-22_journal_mnist_quantization_bits_8_16_delta_20r_5seeds --cifar-run CIFAR10_PRECISION_SWEEP --expected-runs 5 --output results/paper_tables/quantization_precision_mnist_cifar.tex
```

Replace `CIFAR10_PRECISION_SWEEP` with the timestamped sweep produced by the
CIFAR-10 command.

### 2.2 Run the Huffman delta-scale sweeps

```powershell
python tools/run_sweep.py --datasets mnist --methods huffman --update_types delta --num_clients 5 --num_rounds 20 --epochs 1 --batch_size 128 --device cuda --num_bits 8 --delta_scale 0.0003,0.001,0.005,0.01,0.05,0.1 --k 7 --seeds 1,2,3,4,5 --run_name journal_mnist_huffman_delta_scale_20r_5seeds --collect_deltas --auto_plot
```

```powershell
python tools/run_sweep.py --datasets cifar10 --methods huffman --update_types delta --num_clients 5 --num_rounds 20 --epochs 5 --batch_size 5 --device cuda --num_bits 8 --delta_scale 0.0003,0.001,0.005,0.01,0.05,0.1 --k 7 --seeds 1,2,3,4,5 --run_name journal_cifar_huffman_delta_scale_20r_5seeds --collect_deltas --auto_plot
```

Reference sweeps are
`2026-08-01_08-30-32_journal_mnist_huffman_delta_scale_20r_5seeds` and
`2026-08-01_16-26-02_journal_cifar_huffman_delta_scale_20r_5seeds`.

Generate the two delta-scale tables and sensitivity panels:

```powershell
python tools/results_charting/generate_delta_scale_analysis.py --results-root results/runs --run-sweep-name 2026-08-01_08-30-32_journal_mnist_huffman_delta_scale_20r_5seeds --method huffman --dataset mnist --bits 8 --uncertainty std-all --output results/paper_figures/mnist_huffman_delta_scale_sensitivity.pdf --output-tex results/paper_tables/mnist_huffman_delta_scale_5seeds.tex
```

```powershell
python tools/results_charting/generate_delta_scale_analysis.py --results-root results/runs --run-sweep-name 2026-08-01_16-26-02_journal_cifar_huffman_delta_scale_20r_5seeds --method huffman --dataset cifar10 --bits 8 --uncertainty std-all --output results/paper_figures/cifar10_huffman_delta_scale_sensitivity.pdf --output-tex results/paper_tables/cifar10_huffman_delta_scale_5seeds.tex
```

These produce Tables
`tab:journal_mnist_huffman_bits_delta_scale_20r-delta-scale` and
`tab:journal_cifar_huffman_bits_delta_scale_20r-delta-scale`, plus panel (a)
of Figures `fig:mnist-delta-scale-and-hist` and
`fig:cifar-delta-scale-and-hist`.

### 2.3 Generate the fitted-distribution panels

Use the collected `s=0.01`, 8-bit delta samples. The analysis creates
`x_hist_fit_mnist.png` and `x_hist_fit_cifar10.png` in its timestamped output
directory. Copy the selected files to `results/paper_figures/` before building
the paper.

```powershell
python tools/analyze_delta_distribution.py --runs_dir results/runs --datasets mnist --delta_scale 0.01 --num_bits 8 --run_name_contains journal_mnist_huffman_delta_scale_20r_5seeds
```

```powershell
python tools/analyze_delta_distribution.py --runs_dir results/runs --datasets cifar10 --delta_scale 0.01 --num_bits 8 --run_name_contains journal_cifar_huffman_delta_scale_20r_5seeds
```

## 3. Adaptive compression measurements

### 3.1 Coder-parameter experiments

The delta sweeps use `k=0`; the runner normalizes LEB2k to `p=1`. The
full-update values must match the fixed parameters printed in the manuscript:
`k=3` on MNIST and `k=7` on CIFAR-10.

MNIST delta:

```powershell
python tools/run_sweep.py --datasets mnist --methods baseline golomb_rice exp_golomb leb2k adaptive_golomb_rice adaptive_exp_golomb adaptive_leb2k --update_types delta --num_clients 5 --num_rounds 100 --epochs 1 --batch_size 128 --device cuda --num_bits 8 --delta_scale 0.01 --k 0 --seeds 1,2,3,4,5 --run_name journal_mnist_coder_parameter_delta_100r_5seeds --collect_deltas --auto_plot
```

MNIST full:

```powershell
python tools/run_sweep.py --datasets mnist --methods baseline golomb_rice exp_golomb leb2k adaptive_golomb_rice adaptive_exp_golomb adaptive_leb2k --update_types full --num_clients 5 --num_rounds 100 --epochs 1 --batch_size 128 --device cuda --num_bits 8 --delta_scale 0.01 --k 3 --seeds 1,2,3,4,5 --run_name journal_mnist_coder_parameter_full_k3_100r_5seeds --collect_deltas --auto_plot
```

CIFAR-10 delta:

```powershell
python tools/run_sweep.py --datasets cifar10 --methods baseline golomb_rice exp_golomb leb2k adaptive_golomb_rice adaptive_exp_golomb adaptive_leb2k --update_types delta --num_clients 5 --num_rounds 50 --epochs 5 --batch_size 5 --device cuda --num_bits 8 --delta_scale 0.01 --k 0 --seeds 1,2,3,4,5 --run_name journal_cifar10_coder_parameter_delta_50r_5seeds --collect_deltas --auto_plot
```

CIFAR-10 full:

```powershell
python tools/run_sweep.py --datasets cifar10 --methods baseline golomb_rice exp_golomb leb2k adaptive_golomb_rice adaptive_exp_golomb adaptive_leb2k --update_types full --num_clients 5 --num_rounds 50 --epochs 5 --batch_size 5 --device cuda --num_bits 8 --delta_scale 0.01 --k 7 --seeds 1,2,3,4,5 --run_name journal_cifar10_coder_parameter_full_k7_50r_5seeds --collect_deltas --auto_plot
```

Generate Tables `tab:adaptive-delta-full-mnist-k-compression` and
`tab:adaptive-delta-full-cifar10-k-compression`:

```powershell
python tools/results_charting/generate_adaptive_delta_full_table.py --results-root results/runs --delta-run journal_mnist_coder_parameter_delta_100r_5seeds --full-run journal_mnist_coder_parameter_full_k3_100r_5seeds --dataset mnist --delta-k 0,0,1 --full-k 3,3,3 --expected-runs 5 --uncertainty std-all --output results/paper_tables/mnist_adaptive_delta_full_5seeds.tex
```

```powershell
python tools/results_charting/generate_adaptive_delta_full_table.py --results-root results/runs --delta-run journal_cifar10_coder_parameter_delta_50r_5seeds --full-run journal_cifar10_coder_parameter_full_k7_50r_5seeds --dataset cifar10 --delta-k 0,0,1 --full-k 7,7,7 --expected-runs 5 --uncertainty std-all --output results/paper_tables/cifar10_adaptive_delta_full_5seeds.tex
```

### 3.2 MNIST coder-aware adaptive delta scale

```powershell
python tools/run_sweep.py --datasets mnist --methods baseline quantization elias_gamma elias_delta golomb_rice exp_golomb leb2k huffman adaptive_golomb_rice adaptive_exp_golomb adaptive_leb2k --update_types delta --num_clients 5 --num_rounds 100 --epochs 1 --batch_size 128 --device cuda --num_bits 8 --delta_scale 0.005 --k 0 --adaptive_scale_mode zero_frac_drift_coder --target_zero_frac 0.80,0.94 --seeds 1,2,3,4,5 --run_name journal_mnist_all_methods_zfdc_zf08_094_100r_5seeds --collect_deltas --auto_plot
```

Generate Table `tab:mnist-adaptive-zero-fraction`:

```powershell
python tools/results_charting/generate_adaptive_analysis.py --type comparison_table --results-root results/runs --run-sweep-names 2026-07-06_21-58-59_journal_mnist_all_methods_zfdc_zf08_094_100r --dataset mnist --methods elias_gamma,elias_delta,golomb_rice,exp_golomb,leb2k,adaptive_golomb_rice,adaptive_exp_golomb,adaptive_leb2k,huffman --k-column --uncertainty std-all --output-tex results/paper_tables/mnist_zfdc_5seeds.tex
```

### 3.3 MNIST component ablation

The zero-fraction-only reference sweep is
`2026-07-06_09-48-32_journal_mnist_huffman_three_adaptive_modes_zf08094_100r_seeds_5`;
the complete-method sweep is the coder-aware sweep above. To reproduce the
zero-fraction-only side:

```powershell
python tools/run_sweep.py --datasets mnist --methods huffman --update_types delta --num_clients 5 --num_rounds 100 --epochs 1 --batch_size 128 --device cuda --num_bits 8 --delta_scale 0.005 --k 0 --adaptive_scale_mode zero_frac --target_zero_frac 0.80,0.94 --seeds 1,2,3,4,5 --run_name journal_mnist_huffman_zero_frac_zf080_094_100r_5seeds --collect_deltas --auto_plot
```

Generate the source rows for Table `tab:mnist-five-seed-component-ablation`:

```powershell
python tools/results_charting/generate_adaptive_analysis.py --type comparison_table --results-root results/runs --run-sweep-names 2026-07-06_09-48-32_journal_mnist_huffman_three_adaptive_modes_zf08094_100r_seeds_5,2026-07-06_21-58-59_journal_mnist_all_methods_zfdc_zf08_094_100r --dataset mnist --methods huffman --uncertainty std-all --output-tex results/paper_tables/mnist_component_ablation_5seeds.tex
```

Generate Figures `fig:adaptive-zero-fraction-rounds` and
`fig:adaptive-mnist-scatter`:

```powershell
python tools/results_charting/generate_adaptive_analysis.py --type parameter_rounds --results-root results/runs --run-sweep-names 2026-07-06_21-58-59_journal_mnist_all_methods_zfdc_zf08_094_100r --dataset mnist --output results/paper_figures/adaptive_param_rounds.pdf
```

The command writes `adaptive_param_rounds_k.pdf` and
`adaptive_param_rounds_zero_fraction.pdf`.

```powershell
python tools/results_charting/generate_adaptive_analysis.py --type scatter --results-root results/runs --run-sweep-names 2026-07-06_21-58-59_journal_mnist_all_methods_zfdc_zf08_094_100r --dataset mnist --output results/paper_figures/adaptive_mnist_scatter.pdf
```

### 3.4 CIFAR-10 coder-aware adaptive delta scale

The manuscript combines the five-seed `z_f=0.80,0.94` sweep
`2026-07-16_22-05-02_journal_cifar10_all_methods_zfdc_zf08_094_50r_5seeds`
with the separate `z_f=0.96` experiment. Reproduce the latter with:

```powershell
python tools/run_sweep.py --datasets cifar10 --methods elias_gamma elias_delta golomb_rice exp_golomb leb2k huffman --update_types delta --num_clients 5 --num_rounds 50 --epochs 5 --batch_size 5 --device cuda --num_bits 8 --delta_scale 0.01 --k 0 --adaptive_scale_mode zero_frac_drift_coder --target_zero_frac 0.96 --seeds 1,2,3,4,5 --run_name journal_cifar10_all_delta_zfdc_zf096_50r_5seeds --collect_deltas --auto_plot
```

Generate Table `tab:cifar10-adaptive-zero-fraction` after replacing
`CIFAR10_ZF096_SWEEP` with its timestamped output directory:

```powershell
python tools/results_charting/generate_adaptive_analysis.py --type comparison_table --results-root results/runs --run-sweep-names 2026-07-16_22-05-02_journal_cifar10_all_methods_zfdc_zf08_094_50r_5seeds,CIFAR10_ZF096_SWEEP --baseline-sweep-name 2026-06-12_10-11-37_journal_cifar_all_static_adaptive_50r_5seeds_delta --dataset cifar10 --methods elias_gamma,elias_delta,golomb_rice,exp_golomb,leb2k,huffman --k-column --uncertainty std-all --output-tex results/paper_tables/cifar10_zfdc_5seeds_std.tex
```

## 4. Federated benchmark evaluation on LEAF datasets

### 4.1 FEMNIST

The manuscript table combines these existing 100-round sweeps:

- static: `2026-06-01_16-31-27_journal_femnist_baseline_methods_100r_final`
- adaptive `z_f=0.94`: `2026-06-01_17-03-05_journal_femnist_zfd_08094_100r`
- adaptive `z_f=0.96`: `2026-06-01_18-35-09_journal_femnist_zfd_09698_100r`

Generate Table `tab:femnist-static-zf094-096-loss`:

```powershell
python tools/results_charting/generate_adaptive_analysis.py --type comparison_table --results-root results/runs --run-sweep-names 2026-06-01_16-31-27_journal_femnist_baseline_methods_100r_final,2026-06-01_17-03-05_journal_femnist_zfd_08094_100r,2026-06-01_18-35-09_journal_femnist_zfd_09698_100r --dataset femnist --methods baseline,quantization,elias_gamma,elias_delta,golomb_rice,exp_golomb,leb2k,huffman --uncertainty std-all --output-tex results/paper_tables/femnist_static_zf094_096_loss.tex
```

### 4.2 Sent140

The manuscript table combines:

- static: `2026-07-31_18-38-48_journal_sent140_regular_delta_100r_5seeds`
- adaptive: `2026-07-31_22-56-35_journal_sent140_all_methods_zfdc_zf094_096_100r_5seeds`

Generate Table `tab:sent140-adaptive-zero-fraction`:

```powershell
python tools/results_charting/generate_adaptive_analysis.py --type comparison_table --results-root results/runs --run-sweep-names 2026-07-31_18-38-48_journal_sent140_regular_delta_100r_5seeds,2026-07-31_22-56-35_journal_sent140_all_methods_zfdc_zf094_096_100r_5seeds --dataset sent140 --methods baseline,quantization,elias_gamma,elias_delta,golomb_rice,exp_golomb,leb2k,huffman --uncertainty std-all --output-tex results/paper_tables/sent140_adaptive_zero_fraction.tex
```

## 5. Using newly reproduced sweeps

Every `run_sweep.py` invocation creates a timestamped directory beneath
`results/run_sweep/`. After reproducing an experiment, replace the historical
reference name in the corresponding generation command with the new directory
name. Always point a table generator at one authoritative five-seed sweep per
configuration; do not combine old and new seed runs that share a logical run
name.
