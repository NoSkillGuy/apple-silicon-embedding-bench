# Apple Silicon embedding benchmark

Local benchmark for comparing **inference speed** (not accuracy) of small Hugging Face embedding models on **macOS with Apple Silicon**. Uses **PyTorch** with **MPS (Metal)** when available, otherwise **CPU**.

## What it measures

For each model (loaded once per run):

- **Single-request latency**: one embedding per `encode()` call (batch size 1), over the full fixed dataset — **average**, **p50**, **p95**, **p99** (milliseconds).
- **Batched throughput**: full passes over the same dataset at batch sizes you choose (default **1, 8, 32**) — **embeddings/sec**, **tokens/sec** (tokenizer-based, after truncation).
- **Memory**: peak **RSS** of the process during the run (megabytes, via `psutil`).
- **Warmup**: 5 iterations by default (configurable) before any timed section.

Inputs are **truncated per model** to each model’s `max_seq_length` so short-context models (e.g. 512 tokens) stay valid on long samples.

## Requirements

- **macOS** on **Apple Silicon** (M1/M2/M3/M4 series) for meaningful MPS results (Intel Macs will use CPU).
- **Python 3.10+** recommended.
- Enough disk space for model weights (hundreds of MB to a few GB depending on models).
- **Network** on first run to download models from the Hugging Face Hub (fully local after cache).

## Setup

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# For PyTorch + MLX comparison (recommended full benchmark):
pip install -r requirements-mlx.txt
```

### Hugging Face access

Some checkpoints are **gated** (e.g. `google/embeddinggemma-300m`). You must:

1. Accept the model’s license on its Hugging Face model page.
2. Authenticate so downloads work. The standard approach is an environment variable:

```bash
export HF_TOKEN="hf_..."   # your Hugging Face access token
```

The Hub libraries read `HF_TOKEN` automatically; you do **not** need to change the benchmark code.

If a model fails with **403** or **gated repo**, fix access first, then re-run.

### Model cache (download once, reuse on every run)

Weights are **not** re-downloaded on every benchmark run. The first time a model is needed, Hugging Face libraries fetch it into the **Hub cache**; later runs load from disk.

- **Default cache root:** `~/.cache/huggingface/` (override with **`HF_HOME`**; hub blobs live under **`HF_HUB_CACHE`**, usually `HF_HOME/hub`).
- **This repo** calls [`cache_env.ensure_hub_cache()`](embedding_bench/cache_env.py) before any Hub loads so **PyTorch** and **MLX** use the same cache layout when env vars are unset.
- You will still see short **metadata** checks online unless you use **`HF_HUB_OFFLINE=1`** / **`TRANSFORMERS_OFFLINE=1`** (only after everything is cached).

## How to run

### Full benchmark: PyTorch + MLX (recommended)

From the repo root, use **`runner.py`** with the **`compare`** subcommand to run **all** registered models on **both** runtimes and compare:

```bash
source .venv/bin/activate
pip install -r requirements.txt -r requirements-mlx.txt
python runner.py compare
```

Same as `python -m embedding_bench.cli.compare` (see `python runner.py compare --help`). It will:

1. Build the fixed synthetic dataset (220 items).
2. For each model: **PyTorch** benchmark → **MLX** benchmark (when an MLX Hub repo exists).
3. Print a table with a **Runtime** column and write **`results_compare.json`** + **`benchmark_compare.log`**.

**Note:** First run can take a long time (downloads + sequential models). **`nomic_v2`** has no MLX port; the MLX row is skipped (empty cells) while PyTorch can still succeed.

### PyTorch only (no MLX deps)

```bash
python runner.py
# equivalent: python runner.py torch
```

Writes **`results.json`** and **`benchmark.log`**. Same dataset and metrics, single runtime.

### Common options

| Command | Effect |
|--------|--------|
| `python runner.py --models bge_small,e5_small` | Only those models (comma-separated **keys**; see table below). |
| `python runner.py --batch-size 8` | Batched throughput **only** for batch size **8** (overrides `--batch-sizes`). Single-request latency still runs over all items. |
| `python runner.py --batch-sizes 1,8,32` | Explicit batch sizes for throughput (default is `1,8,32`). |
| `python runner.py --table-throughput-batch 32` | Which batch size drives the **Throughput** column in the printed table (default **8**). |
| `python runner.py --device cpu` | Force **CPU** (default is **mps** if available, else **cpu**). |
| `python runner.py --warmup 10` | Change warmup iterations (default **5**). |
| `python runner.py --output my_results.json` | Write JSON somewhere else. |
| `python runner.py --log-file my.log` | Change the text log path. |
| `python runner.py --json-include-batch-times` | Include per-batch time arrays in `results.json` (larger file). |

### Examples

Quick comparison of two small models:

```bash
python runner.py --models bge_small,e5_small
```

Throughput sweep only at batch 8 (faster JSON if you trim batch sizes):

```bash
python runner.py --batch-size 8
```

Force CPU for reproducibility or debugging:

```bash
python runner.py --device cpu --models bge_small
```

### PyTorch vs MLX

Implementation lives in **`embedding_bench/cli/compare.py`**, invoked as **`python runner.py compare`**. MLX uses **`mlx`** + **`mlx-embeddings`** and **mlx-community** checkpoints (not the same stack as PyTorch MPS).

Useful flags: `--skip-torch` (MLX only), `--skip-mlx` (PyTorch only), `--models`, `--batch-sizes`, `--output` (default **`results_compare.json`**), `--table-throughput-batch`.

**MLX Hub mapping** (see [`embedding_bench/models/mlx_registry.py`](embedding_bench/models/mlx_registry.py)):

| Key | MLX Hub repo used |
|-----|-------------------|
| `embeddinggemma` | `mlx-community/embeddinggemma-300m-bf16` |
| `bge_small` | `mlx-community/bge-small-en-v1.5-bf16` |
| `e5_small` | `mlx-community/multilingual-e5-small-mlx` (not `intfloat/e5-small-v2`; JSON includes `mlx_note`) |
| `nomic_v2` | *None* — no MLX port for v2 MoE; the MLX section is skipped |

**Fairness notes:** MLX weights are often **bf16**; PyTorch may run **fp32** on MPS. Timing uses `torch.mps.synchronize()` for PyTorch and `mx.eval()` on embeddings for MLX. RSS memory is comparable; absolute numbers still depend on both runtimes.

### Sample run and observations

The table below is from **one** `python runner.py compare` on **Apple Silicon** with **PyTorch MPS** and **MLX**, using the default **220-item** dataset, batch sizes **1, 8, 32**, **warmup 5**, and the printed **throughput** column at **batch 8**. **Your numbers will differ** with chip, thermals, OS, and library versions.

| Model | Runtime | Latency avg (ms) | p95 (ms) | Throughput (emb/s) | Tokens/s | Params | Note |
|-------|---------|------------------|----------|---------------------|----------|--------|------|
| EmbeddingGemma | pytorch_mps | 165.1 | 694.1 | 9.5 | 1675 | 307.6M | |
| EmbeddingGemma | mlx | 39.7 | 277.7 | 23.4 | 4112 | 307.6M | |
| BGE-small | pytorch_mps | 20.5 | 49.9 | 115.0 | 9235 | 33.4M | |
| BGE-small | mlx | 10.7 | 47.4 | 161.7 | 12984 | 33.4M | |
| E5-small | pytorch_mps | 18.3 | 49.9 | 127.9 | 10502 | 33.4M | |
| E5-small | mlx | 11.0 | 45.5 | 150.4 | 13665 | 117.7M | Different Hub checkpoint (see `mlx_note` in JSON) |
| Nomic | pytorch_mps | 313.4 | 460.3 | 7.5 | 694 | 475.3M | |
| Nomic | mlx | — | — | — | — | — | No MLX port in this benchmark |

**Observations from that run:**

- **MLX vs PyTorch (MPS)** on the same row family: wherever both runtimes ran, **MLX showed higher throughput** and **lower average single-request latency** than PyTorch MPS on this dataset and settings. This is **one machine** and **not** a guarantee for all workloads or future library releases.
- **EmbeddingGemma** (~307.6M params on both sides here): large gap in latency and throughput between MPS and MLX in this snapshot.
- **BGE-small**: Same logical small-English BGE family for both stacks (MLX is bf16); MLX led on throughput in this run.
- **E5-small**: PyTorch uses **`intfloat/e5-small-v2`** (~33.4M). MLX uses **`mlx-community/multilingual-e5-small-mlx`** (~117.7M)—a **different** checkpoint, so the two rows compare **runtimes** on *related* E5-style models, not identical weights. Use the PyTorch row for the canonical English **e5-small-v2** numbers.
- **Nomic v2 (MoE)**: Only PyTorch ran; **no MLX checkpoint** is registered, so the MLX line stays empty (see [`embedding_bench/models/mlx_registry.py`](embedding_bench/models/mlx_registry.py)).
- **Memory (peak RSS in that run)**: **Nomic** PyTorch was highest (~4.1 GB). **BGE** / **E5** PyTorch sat around **~0.7–0.9 GB**; **E5** MLX ~**1.7 GB**. **EmbeddingGemma** ~**1.1 GB** (PyTorch) vs ~**1.6 GB** (MLX). Exact values are in **`results_compare.json`** per run.

**Fastest in that run (throughput at batch 8):** PyTorch **E5-small** (~128 emb/s); MLX **BGE-small** (~162 emb/s).

## Registered models (keys)

Use these strings with `--models`:

| Key | Hugging Face id | Notes |
|-----|-----------------|--------|
| `embeddinggemma` | `google/embeddinggemma-300m` | Gated; requires HF access + `HF_TOKEN`. |
| `bge_small` | `BAAI/bge-small-en-v1.5` | |
| `e5_small` | `intfloat/e5-small-v2` | Uses `query:` / `passage:` prefixes by item type. |
| `nomic_v2` | `nomic-ai/nomic-embed-text-v2-moe` | Uses `search_query:` / `search_document:` prefixes; needs **`einops`** (in `requirements.txt`). |

To add more models, extend `MODEL_REGISTRY` in [`embedding_bench/models/registry.py`](embedding_bench/models/registry.py) (new `key`, `hf_model_id`, `display_name`, and optional `formatter`).

## Output files

### `results.json`

Contains:

- **`generated_at_utc`**, **`device`**, **`batch_sizes`**, **`table_throughput_batch`**
- **`fastest_model_by_throughput`** and **`fastest_embeddings_per_sec`** (among successful runs, using the table’s throughput batch size)
- **`models`**: per-model blocks with `single_request` stats, `batches` per batch size, `memory_mb_peak`, and `error` if load or run failed

By default, **`batch_times_ms`** arrays are omitted from JSON to keep the file small; use **`--json-include-batch-times`** to keep them.

### `benchmark.log`

Human-readable lines (timestamps, device, errors, hints).

### Printed table

Typical columns:

- **Params**: total weight count for the loaded checkpoint (PyTorch vs MLX may differ slightly, e.g. format); also stored as **`num_parameters`** in JSON.
- **Latency / p95**: from **single-request** runs (batch size 1) over all dataset items.
- **Throughput / Tokens/s**: from the **batched** pass at **`--table-throughput-batch`** (default **8**), unless that size was not run (then another available size is used).
- **Memory**: peak RSS observed during that model’s benchmark.

The script also prints which model had the **highest throughput** (at the table batch size) among successful runs.

## Project layout

Python code lives under the **`embedding_bench/`** package. Root **`runner.py`** dispatches to the PyTorch-only CLI or the compare CLI (`torch` / `compare` subcommands; default with no subcommand is PyTorch-only).

```
embedding_bench/
  __init__.py
  cache_env.py              # HF_HOME / HF_HUB_CACHE defaults
  formatting.py             # Compact param counts for tables
  dataset.py                # Synthetic benchmark corpus
  models/
    registry.py             # PyTorch Hub ids, ModelSpec, format_inputs, load_model
    mlx_registry.py         # MLX Hub ids per key
  bench/
    torch.py                # PyTorch timing / throughput
    mlx.py                  # MLX timing / throughput
  cli/
    runner.py               # PyTorch-only CLI implementation
    compare.py              # PyTorch + MLX comparison CLI implementation
runner.py                   # Entry: `torch` (default) or `compare`
```

| Entry | Command (equivalent) |
|-------|----------------------|
| Full compare | `python runner.py compare` / `python -m embedding_bench.cli.compare` |
| PyTorch only | `python runner.py` / `python runner.py torch` / `python -m embedding_bench.cli.runner` |

| File | Purpose |
|------|---------|
| `requirements.txt` | Core Python dependencies |
| `requirements-mlx.txt` | Optional MLX stack for comparison runs |

## Troubleshooting

- **403 on gated models (e.g. EmbeddingGemma)**: (1) Open the model on Hugging Face and **accept the license**. (2) Use a token that can read gated repos: if you use a **fine-grained** token, turn on **“Access to public gated repositories”** under [token settings](https://huggingface.co/settings/tokens), or use a **classic** token with read access. Then set **`HF_TOKEN`** (or `hf auth login`).
- **Couldn’t connect / not in cached files**: You’re offline, blocked from `huggingface.co`, or the model was never downloaded. Use a working network (check VPN/firewall/proxy), or pre-download while online. To run without EmbeddingGemma: `python runner.py --models bge_small,e5_small,nomic_v2`.
- **`No module named 'einops'`**: `pip install einops` (already listed in `requirements.txt`).
- **Out of memory**: Run fewer models (`--models ...`), smaller batch sizes, or `--device cpu` (sometimes trades speed for peak memory).
- **Very slow first run**: Normal — downloads and compilation/warmup. Later runs use the Hugging Face cache under `~/.cache/huggingface/`.
- **MPS vs CPU**: If you need to compare with published CPU numbers, use `--device cpu` explicitly.

## License

This repository is licensed under the [MIT License](LICENSE). Downloaded model weights remain under their respective Hugging Face model licenses.
