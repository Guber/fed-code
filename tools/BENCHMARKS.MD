# BENCHMARKS

This repository includes two complementary performance measurement tracks:

1) **End-to-end FL runtime timing** (recorded during normal `main.py` runs)
2) **Codec microbenchmarks** (isolated encode/decode cost via `tools/bench_codec_cost.py`)

The goal is to understand the thesis trade-off:

> **Compression ratio vs compute overhead**  
> (bandwidth savings vs CPU/GPU time spent encoding/decoding)

---

## 1) End-to-end FL runtime timing

During federated simulations, we log per-round timing in the same CSV as accuracy/bytes:

- `RoundTotalSeconds`: total wall-clock seconds spent per round
- `UplinkEncodeSecondsAvg`: average per-client encode time (compress)
- `UplinkDecodeSecondsAvg`: average per-client decode time (decompress)
- `DownlinkEncodeSeconds`: time to encode the downlink payload

These are *end-to-end* costs that include the actual training/aggregation flow and represent the “real” effect of compression overhead on total runtime.

### Why log both?
- A method can be extremely bandwidth-efficient but increase round runtime due to heavy encode/decode.
- Another method may compress less but be fast enough to win end-to-end.

---

## 2) Codec microbenchmarks (isolated encode/decode)

The microbenchmark isolates codec costs independent of FL scheduling/overhead.

### Script
`tools/bench_codec_cost.py`

### What it measures
For each (dataset, update_type, method):

- **compress()** time and **decompress()** time
- **aggregate payload** (whole update dict)
- optionally **per-tensor** timing

It also records:
- `payload_bytes` (compressed)
- `baseline_bytes` (pickle size)
- `compression_rate_pct`

### Outputs
Runs are written to:

`benchmarks/<timestamp>_codec_cost/`

Containing:
- `codec_cost.csv` (mean/median/p95 seconds)
- `run_config.json` (device, repeats, payload source, etc.)

### Example usage

Benchmark selected methods:
```bash
python tools/bench_codec_cost.py \
  --datasets mnist cifar10 \
  --update_types full delta \
  --methods baseline leb128 golomb_rice exp_golomb adaptive_exp_golomb \
  --device cpu \
  --repeats 50 --warmup 10 \
  --train_subset 512 --epochs 1
