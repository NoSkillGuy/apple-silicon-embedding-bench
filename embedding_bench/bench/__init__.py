"""Benchmark drivers: PyTorch (sentence-transformers) and MLX (mlx-embeddings)."""

from embedding_bench.bench.mlx import result_mlx_to_dict, run_model_benchmark_mlx
from embedding_bench.bench.torch import (
    BenchmarkResult,
    result_to_dict,
    run_model_benchmark,
)

__all__ = [
    "BenchmarkResult",
    "result_mlx_to_dict",
    "result_to_dict",
    "run_model_benchmark",
    "run_model_benchmark_mlx",
]
