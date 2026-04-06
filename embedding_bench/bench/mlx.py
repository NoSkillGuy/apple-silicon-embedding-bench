"""MLX (mlx-embeddings) timing and throughput."""

from __future__ import annotations

import embedding_bench.cache_env as cache_env

cache_env.ensure_hub_cache()

import gc
import time
from typing import Any

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_embeddings import generate

from embedding_bench.bench.torch import BenchmarkResult, _percentile_ms, _rss_mb, result_to_dict
from embedding_bench.dataset import TextItem, iter_batches
from embedding_bench.models.mlx_registry import MLXModelEntry, get_mlx_entry
from embedding_bench.models.registry import ModelSpec, format_inputs


def _mlx_sync(tensor: mx.array | None) -> None:
    if tensor is not None:
        mx.eval(tensor)


def count_mlx_parameters(model: Any) -> int:
    """Total weight elements in an MLX module (nested `parameters()` tree)."""
    total = 0
    for _, v in tree_flatten(model.parameters()):
        if isinstance(v, mx.array):
            total += int(v.size)
    return total


def _max_seq_mlx(model: Any, entry: MLXModelEntry) -> int:
    c = model.config
    if hasattr(c, "max_position_embeddings"):
        return min(int(c.max_position_embeddings), entry.default_max_length)
    return entry.default_max_length


def _underlying_tokenizer(processor: Any) -> Any:
    tok = getattr(processor, "_tokenizer", processor)
    return tok


def truncate_texts_mlx(processor: Any, texts: list[str], max_len: int) -> list[str]:
    tok = _underlying_tokenizer(processor)
    out: list[str] = []
    for t in texts:
        ids = tok.encode(t, add_special_tokens=True, truncation=True, max_length=max_len)
        out.append(tok.decode(ids, skip_special_tokens=True))
    return out


def count_tokens_mlx(processor: Any, texts: list[str], max_len: int) -> int:
    tok = _underlying_tokenizer(processor)
    total = 0
    for t in texts:
        total += len(tok.encode(t, add_special_tokens=True, truncation=True, max_length=max_len))
    return total


def mlx_forward(
    model: Any,
    processor: Any,
    texts: list[str],
    max_length: int,
) -> Any:
    """Run embedding forward; syncs MLX compute for timing."""
    mt = getattr(model.config, "model_type", None)
    if mt == "gemma3_text":
        inputs = processor(
            texts,
            return_tensors="mlx",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        out = model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
        _mlx_sync(out.text_embeds)
        return out

    out = generate(
        model,
        processor,
        texts=texts,
        max_length=max_length,
        padding=True,
        truncation=True,
    )
    _mlx_sync(out.text_embeds)
    return out


def warmup_mlx(
    model: Any,
    processor: Any,
    spec: ModelSpec,
    items: list[TextItem],
    max_length: int,
    iterations: int = 5,
) -> None:
    if not items:
        return
    rng = np.random.default_rng(0)
    for _ in range(iterations):
        batch = [items[i] for i in rng.integers(0, len(items), size=min(8, len(items)))]
        texts = truncate_texts_mlx(processor, format_inputs(spec, batch), max_length)
        mlx_forward(model, processor, texts, max_length=max_length)


def measure_single_request_latencies_mlx(
    model: Any,
    processor: Any,
    spec: ModelSpec,
    items: list[TextItem],
    max_length: int,
) -> tuple[list[float], int]:
    latencies: list[float] = []
    texts_plain = truncate_texts_mlx(processor, format_inputs(spec, items), max_length)
    total_tokens = count_tokens_mlx(processor, texts_plain, max_length)

    for t in texts_plain:
        t0 = time.perf_counter()
        mlx_forward(model, processor, [t], max_length=max_length)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    return latencies, total_tokens


def measure_batched_throughput_mlx(
    model: Any,
    processor: Any,
    spec: ModelSpec,
    items: list[TextItem],
    batch_size: int,
    max_length: int,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    batches = list(iter_batches(items, batch_size))
    if not batches:
        return {
            "batch_size": batch_size,
            "batches": 0,
            "embeddings": 0,
            "total_time_s": 0.0,
            "embeddings_per_sec": 0.0,
            "tokens": 0,
            "tokens_per_sec": 0.0,
            "batch_times_ms": [],
        }

    batch_times_ms: list[float] = []
    total_tokens = 0
    total_embeddings = 0

    for batch in batches:
        texts = truncate_texts_mlx(processor, format_inputs(spec, batch), max_length)
        total_tokens += count_tokens_mlx(processor, texts, max_length)
        total_embeddings += len(texts)
        t0 = time.perf_counter()
        mlx_forward(model, processor, texts, max_length=max_length)
        t1 = time.perf_counter()
        batch_times_ms.append((t1 - t0) * 1000.0)

    total_time_s = sum(batch_times_ms) / 1000.0
    embeddings_per_sec = total_embeddings / total_time_s if total_time_s > 0 else 0.0
    tokens_per_sec = total_tokens / total_time_s if total_time_s > 0 else 0.0

    return {
        "batch_size": batch_size,
        "batches": len(batches),
        "embeddings": total_embeddings,
        "total_time_s": total_time_s,
        "embeddings_per_sec": embeddings_per_sec,
        "tokens": total_tokens,
        "tokens_per_sec": tokens_per_sec,
        "batch_times_ms": batch_times_ms,
        "batch_latency_avg_ms": float(np.mean(batch_times_ms)) if batch_times_ms else float("nan"),
        "batch_latency_p95_ms": _percentile_ms(batch_times_ms, 95.0),
    }


def run_model_benchmark_mlx(
    spec: ModelSpec,
    items: list[TextItem],
    batch_sizes: list[int],
    warmup_iterations: int = 5,
) -> tuple[BenchmarkResult, MLXModelEntry | None]:
    """Returns (result, mlx_entry or None if skipped before load)."""
    entry = get_mlx_entry(spec.key)
    if entry is None:
        return (
            BenchmarkResult(
                spec_key=spec.key,
                device="mlx",
                memory_mb_after_load=_rss_mb(),
                memory_mb_peak=_rss_mb(),
                warmup_iterations=warmup_iterations,
                num_parameters=None,
                error=(
                    "No MLX checkpoint for this model in this benchmark "
                    "(see `MLX_REGISTRY` in `embedding_bench/models/mlx_registry.py`)."
                ),
            ),
            None,
        )

    rss0 = _rss_mb()
    gc.collect()
    mx.clear_cache()

    try:
        from mlx_embeddings import load

        model, processor = load(entry.hf_repo)
    except Exception as e:
        return (
            BenchmarkResult(
                spec_key=spec.key,
                device="mlx",
                memory_mb_after_load=_rss_mb(),
                memory_mb_peak=_rss_mb(),
                warmup_iterations=warmup_iterations,
                num_parameters=None,
                error=str(e),
            ),
            entry,
        )

    n_params = count_mlx_parameters(model)
    max_len = _max_seq_mlx(model, entry)
    rss1 = _rss_mb()
    peak = max(rss0, rss1)

    warmup_mlx(model, processor, spec, items, max_length=max_len, iterations=warmup_iterations)
    gc.collect()
    mx.clear_cache()
    peak = max(peak, _rss_mb())

    latencies, tokens_single_pass = measure_single_request_latencies_mlx(
        model, processor, spec, items, max_length=max_len
    )
    peak = max(peak, _rss_mb())

    single = {
        "samples": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else float("nan"),
        "p50_latency_ms": _percentile_ms(latencies, 50.0),
        "p95_latency_ms": _percentile_ms(latencies, 95.0),
        "p99_latency_ms": _percentile_ms(latencies, 99.0),
        "tokens_counted": tokens_single_pass,
        "approx_tokens_per_sec_single_stream": (
            tokens_single_pass / (sum(latencies) / 1000.0) if latencies and sum(latencies) > 0 else 0.0
        ),
        "max_length_used": max_len,
        "mlx_hf_repo": entry.hf_repo,
    }

    batches: dict[int, dict[str, Any]] = {}
    for bs in batch_sizes:
        gc.collect()
        mx.clear_cache()
        batches[bs] = measure_batched_throughput_mlx(
            model, processor, spec, items, bs, max_length=max_len
        )
        peak = max(peak, _rss_mb())

    del model, processor
    gc.collect()
    mx.clear_cache()

    return (
        BenchmarkResult(
            spec_key=spec.key,
            device="mlx",
            memory_mb_after_load=rss1,
            memory_mb_peak=peak,
            warmup_iterations=warmup_iterations,
            num_parameters=n_params,
            single_request=single,
            batches=batches,
            error=None,
        ),
        entry,
    )


def result_mlx_to_dict(
    r: BenchmarkResult,
    entry: MLXModelEntry | None,
) -> dict[str, Any]:
    d = result_to_dict(r)
    d["runtime"] = "mlx"
    if entry is not None:
        d["mlx_hf_repo"] = entry.hf_repo
        if entry.mlx_note:
            d["mlx_note"] = entry.mlx_note
    return d
