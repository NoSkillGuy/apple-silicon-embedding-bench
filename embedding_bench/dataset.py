"""Fixed synthetic dataset for fair cross-model embedding benchmarks."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Iterator, Sequence


class Category(str, Enum):
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


class TextKind(str, Enum):
    """How a sample should be formatted for models that distinguish queries vs passages."""

    QUERY = "query"
    PASSAGE = "passage"


@dataclass(frozen=True)
class TextItem:
    text: str
    category: Category
    kind: TextKind


# Deterministic seeds for reproducibility across runs and machines.
_DATASET_SEED = 42


def _rng() -> random.Random:
    return random.Random(_DATASET_SEED)


def _short_queries(n: int) -> list[TextItem]:
    rng = _rng()
    templates = [
        "What is {topic}?",
        "How does {a} relate to {b}?",
        "Explain {topic} in one sentence.",
        "Best practices for {topic}?",
        "Compare {a} and {b}.",
        "Why use {topic} on Apple Silicon?",
        "When should I prefer {a} over {b}?",
        "Define {topic} briefly.",
        "Is {topic} suitable for production?",
        "List risks of {topic}.",
    ]
    topics = [
        "MPS backend",
        "embedding latency",
        "batch inference",
        "vector search",
        "RAG pipelines",
        "tokenization",
        "quantization",
        "Metal performance",
        "memory bandwidth",
        "throughput tuning",
        "sentence-transformers",
        "approximate nearest neighbors",
        "semantic similarity",
        "hybrid retrieval",
        "chunking strategies",
        "embedding dimensionality",
        "cosine distance",
        "index rebuilds",
        "cold start",
        "warmup iterations",
    ]
    out: list[TextItem] = []
    for i in range(n):
        t = rng.choice(templates)
        a, b = rng.sample(topics, 2)
        topic = rng.choice(topics)
        text = t.format(a=a, b=b, topic=topic)
        out.append(TextItem(text=text.strip(), category=Category.SHORT, kind=TextKind.QUERY))
    return out


def _medium_paragraphs(n: int) -> list[TextItem]:
    rng = _rng()
    seeds = [
        "Retrieval systems combine dense embeddings with lexical signals to improve recall.",
        "On Apple Silicon, PyTorch can route compute to Metal when operators are supported.",
        "Benchmarks should fix inputs, batch sizes, and warmup to reduce variance.",
        "Smaller embedding models trade accuracy for speed and lower memory footprint.",
        "Token throughput depends on sequence length, batch size, and kernel efficiency.",
    ]
    out: list[TextItem] = []
    for i in range(n):
        parts = [rng.choice(seeds)]
        for _ in range(rng.randint(2, 4)):
            parts.append(rng.choice(seeds))
        text = " ".join(parts)
        out.append(TextItem(text=text.strip(), category=Category.MEDIUM, kind=TextKind.PASSAGE))
    return out


def _long_texts(n: int) -> list[TextItem]:
    """Roughly 500–1000 tokens: built from repeated medium units (measured later with model tokenizer)."""
    rng = _rng()
    unit = (
        "This paragraph discusses embedding benchmarks on local hardware. "
        "We measure latency, throughput, and memory to compare small models fairly. "
        "Consistent preprocessing and fixed datasets reduce apples-to-oranges mistakes. "
        "Apple Silicon provides a unified memory architecture that can help bandwidth-bound workloads. "
        "Metal Performance Shaders accelerate many tensor ops when shapes and dtypes align. "
    )
    out: list[TextItem] = []
    for i in range(n):
        repeats = rng.randint(18, 36)
        text = (unit * repeats).strip()
        out.append(TextItem(text=text, category=Category.LONG, kind=TextKind.PASSAGE))
    return out


def build_dataset() -> list[TextItem]:
    """100 short queries, 100 medium passages, 20 long passages (fixed)."""
    items: list[TextItem] = []
    items.extend(_short_queries(100))
    items.extend(_medium_paragraphs(100))
    items.extend(_long_texts(20))
    return items


def items_by_category(items: Sequence[TextItem]) -> dict[Category, list[TextItem]]:
    buckets: dict[Category, list[TextItem]] = {c: [] for c in Category}
    for it in items:
        buckets[it.category].append(it)
    return buckets


def flatten_texts(items: Sequence[TextItem]) -> list[str]:
    return [it.text for it in items]


def iter_batches(items: Sequence[TextItem], batch_size: int) -> Iterator[list[TextItem]]:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    batch: list[TextItem] = []
    for it in items:
        batch.append(it)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
