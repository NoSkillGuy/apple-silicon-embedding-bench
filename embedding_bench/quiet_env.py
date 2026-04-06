"""Reduce noisy but benign library output during benchmark CLI runs."""

from __future__ import annotations

import logging
import warnings


def configure_benchmark_console() -> None:
    """Hide expected Hugging Face load-report noise and optional Nomic speed hints."""
    logging.getLogger("transformers.utils.loading_report").setLevel(logging.ERROR)
    warnings.filterwarnings(
        "ignore",
        message=r"Install Nomic's megablocks fork for better speed:.*",
        category=UserWarning,
    )
