"""PyTorch (sentence-transformers) timing, throughput, and memory."""

from __future__ import annotations

import embedding_bench.cache_env as cache_env

cache_env.ensure_hub_cache()

import gc
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import psutil
import torch
from sentence_transformers import SentenceTransformer

from embedding_bench.dataset import TextItem, iter_batches
from embedding_bench.models.registry import ModelSpec, format_inputs, load_model, resolve_device


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**2)


def _percentile_ms(samples: list[float], q: float) -> float:
    if not samples:
        return float("nan")
    return float(np.percentile(np.asarray(samples, dtype=np.float64), q))


def count_torch_parameters(model: SentenceTransformer) -> int:
    """Total trainable+non-trainable weights in the underlying ST model."""
    return int(sum(p.numel() for p in model.parameters()))


def truncate_texts(model: SentenceTransformer, texts: list[str]) -> list[str]:
    """Truncate to the model's max sequence length (fair + avoids tokenizer overflow)."""
    tok = model.tokenizer
    max_len = model.max_seq_length
    out: list[str] = []
    for t in texts:
        ids = tok.encode(t, add_special_tokens=True, truncation=True, max_length=max_len)
        out.append(tok.decode(ids, skip_special_tokens=True))
    return out


def count_tokens(model: SentenceTransformer, texts: list[str]) -> int:
    tok = model.tokenizer
    max_len = model.max_seq_length
    total = 0
    for t in texts:
        total += len(tok.encode(t, add_special_tokens=True, truncation=True, max_length=max_len))
    return total


def warmup(
    model: SentenceTransformer,
    spec: ModelSpec,
    items: list[TextItem],
    iterations: int = 5,
) -> None:
    if not items:
        return
    rng = np.random.default_rng(0)
    for _ in range(iterations):
        batch = [items[i] for i in rng.integers(0, len(items), size=min(8, len(items)))]
        texts = truncate_texts(model, format_inputs(spec, batch))
        model.encode(
            texts,
            batch_size=len(texts),
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def measure_single_request_latencies(
    model: SentenceTransformer,
    spec: ModelSpec,
    items: list[TextItem],
) -> tuple[list[float], int]:
    """One embedding per call (batch of strings length 1). Returns (latencies_ms, total_tokens)."""
    latencies: list[float] = []
    texts_plain = truncate_texts(model, format_inputs(spec, items))
    total_tokens = count_tokens(model, texts_plain)

    for t in texts_plain:
        t0 = time.perf_counter()
        model.encode(
            [t],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    return latencies, total_tokens


def measure_batched_throughput(
    model: SentenceTransformer,
    spec: ModelSpec,
    items: list[TextItem],
    batch_size: int,
) -> dict[str, Any]:
    """Full pass over `items` in fixed batch_size; returns throughput and token stats."""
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
        texts = truncate_texts(model, format_inputs(spec, batch))
        total_tokens += count_tokens(model, texts)
        total_embeddings += len(texts)
        t0 = time.perf_counter()
        model.encode(
            texts,
            batch_size=len(texts),
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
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


@dataclass
class BenchmarkResult:
    spec_key: str
    device: str
    memory_mb_after_load: float
    memory_mb_peak: float
    warmup_iterations: int
    num_parameters: int | None = None
    single_request: dict[str, Any] = field(default_factory=dict)
    batches: dict[int, dict[str, Any]] = field(default_factory=dict)
    error: str | None = None


def run_model_benchmark(
    spec: ModelSpec,
    items: list[TextItem],
    device: str | None,
    batch_sizes: list[int],
    warmup_iterations: int = 5,
) -> BenchmarkResult:
    rss0 = _rss_mb()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    try:
        model = load_model(spec, device=device)
    except Exception as e:
        return BenchmarkResult(
            spec_key=spec.key,
            device=resolve_device(device),
            memory_mb_after_load=_rss_mb(),
            memory_mb_peak=_rss_mb(),
            warmup_iterations=warmup_iterations,
            num_parameters=None,
            error=str(e),
        )

    n_params = count_torch_parameters(model)
    actual_device = str(model.device)
    rss1 = _rss_mb()
    peak = max(rss0, rss1)

    warmup(model, spec, items, iterations=warmup_iterations)
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    peak = max(peak, _rss_mb())

    latencies, tokens_single_pass = measure_single_request_latencies(model, spec, items)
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
    }

    batches: dict[int, dict[str, Any]] = {}
    for bs in batch_sizes:
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        batches[bs] = measure_batched_throughput(model, spec, items, bs)
        peak = max(peak, _rss_mb())

    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return BenchmarkResult(
        spec_key=spec.key,
        device=actual_device,
        memory_mb_after_load=rss1,
        memory_mb_peak=peak,
        warmup_iterations=warmup_iterations,
        num_parameters=n_params,
        single_request=single,
        batches=batches,
        error=None,
    )


def result_to_dict(r: BenchmarkResult) -> dict[str, Any]:
    return {
        "spec_key": r.spec_key,
        "device": r.device,
        "memory_mb_after_load": r.memory_mb_after_load,
        "memory_mb_peak": r.memory_mb_peak,
        "warmup_iterations": r.warmup_iterations,
        "num_parameters": r.num_parameters,
        "single_request": r.single_request,
        "batches": {str(k): v for k, v in r.batches.items()},
        "error": r.error,
    }
