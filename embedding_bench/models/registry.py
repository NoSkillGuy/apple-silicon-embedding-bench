"""Model registry and loading for sentence-transformers on CPU/MPS.

Add a new entry to `MODEL_REGISTRY` with a unique `key`, Hugging Face `hf_model_id`,
`display_name`, and a `formatter` that maps `TextItem` → model-specific input text
(e.g. E5/Nomic task prefixes). Loading uses `trust_remote_code=True` for Hub custom code.
"""

from __future__ import annotations

import embedding_bench.cache_env as cache_env

cache_env.ensure_hub_cache()

from dataclasses import dataclass
from typing import Callable

import torch
from sentence_transformers import SentenceTransformer

from embedding_bench.dataset import TextItem, TextKind


def resolve_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass(frozen=True)
class ModelSpec:
    """Extend the registry with new Hugging Face ids without changing benchmark code."""

    key: str
    hf_model_id: str
    display_name: str
    formatter: Callable[[TextItem], str]


def _plain(item: TextItem) -> str:
    return item.text


def _e5_format(item: TextItem) -> str:
    # E5 is trained with query/passage prefixes for retrieval.
    prefix = "query: " if item.kind == TextKind.QUERY else "passage: "
    return prefix + item.text


def _nomic_format(item: TextItem) -> str:
    # Nomic v2 uses task prefixes for asymmetric retrieval.
    if item.kind == TextKind.QUERY:
        return "search_query: " + item.text
    return "search_document: " + item.text


MODEL_REGISTRY: list[ModelSpec] = [
    ModelSpec(
        key="embeddinggemma",
        hf_model_id="google/embeddinggemma-300m",
        display_name="EmbeddingGemma",
        formatter=_plain,
    ),
    ModelSpec(
        key="bge_small",
        hf_model_id="BAAI/bge-small-en-v1.5",
        display_name="BGE-small",
        formatter=_plain,
    ),
    ModelSpec(
        key="e5_small",
        hf_model_id="intfloat/e5-small-v2",
        display_name="E5-small",
        formatter=_e5_format,
    ),
    ModelSpec(
        key="nomic_v2",
        hf_model_id="nomic-ai/nomic-embed-text-v2-moe",
        display_name="Nomic",
        formatter=_nomic_format,
    ),
]


def get_spec_by_key(key: str) -> ModelSpec:
    for spec in MODEL_REGISTRY:
        if spec.key == key:
            return spec
    raise KeyError(f"Unknown model key: {key}")


def format_inputs(spec: ModelSpec, items: list[TextItem]) -> list[str]:
    return [spec.formatter(it) for it in items]


def load_model(spec: ModelSpec, device: str | None = None) -> SentenceTransformer:
    dev = resolve_device(device)
    # trust_remote_code helps some Hub models (e.g. custom architectures).
    return SentenceTransformer(
        spec.hf_model_id,
        device=dev,
        trust_remote_code=True,
    )
