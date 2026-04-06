"""Model specs, PyTorch Hub ids, and MLX Hub mapping."""

from embedding_bench.models.mlx_registry import (
    MLXModelEntry,
    MLX_REGISTRY,
    get_mlx_entry,
)
from embedding_bench.models.registry import (
    MODEL_REGISTRY,
    ModelSpec,
    format_inputs,
    get_spec_by_key,
    load_model,
    resolve_device,
)

__all__ = [
    "MODEL_REGISTRY",
    "MLX_REGISTRY",
    "MLXModelEntry",
    "ModelSpec",
    "format_inputs",
    "get_mlx_entry",
    "get_spec_by_key",
    "load_model",
    "resolve_device",
]
