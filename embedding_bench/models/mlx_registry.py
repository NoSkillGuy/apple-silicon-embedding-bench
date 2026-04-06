"""MLX Hub registry (mlx-community checkpoints) paired with logical model keys."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MLXModelEntry:
    """Maps a `ModelSpec.key` to an MLX-format Hugging Face repo."""

    hf_repo: str
    default_max_length: int = 512
    # Explains when the MLX checkpoint is not the same as the PyTorch `hf_model_id`.
    mlx_note: str | None = None


# Keys must match `ModelSpec.key` in `registry.py`.
MLX_REGISTRY: dict[str, MLXModelEntry | None] = {
    "embeddinggemma": MLXModelEntry(
        "mlx-community/embeddinggemma-300m-bf16",
        default_max_length=2048,
    ),
    "bge_small": MLXModelEntry(
        "mlx-community/bge-small-en-v1.5-bf16",
        default_max_length=512,
    ),
    "e5_small": MLXModelEntry(
        "mlx-community/multilingual-e5-small-mlx",
        default_max_length=512,
        mlx_note=(
            "MLX uses `mlx-community/multilingual-e5-small-mlx`, not `intfloat/e5-small-v2`. "
            "Compare the PyTorch row for the exact English E5-small-v2 checkpoint."
        ),
    ),
    # No public MLX conversion for the MoE v2 architecture in this benchmark.
    "nomic_v2": None,
}


def get_mlx_entry(spec_key: str) -> MLXModelEntry | None:
    if spec_key not in MLX_REGISTRY:
        raise KeyError(f"Unknown model key: {spec_key}")
    return MLX_REGISTRY[spec_key]
