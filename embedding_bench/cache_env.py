"""Unify Hugging Face Hub cache environment variables.

Weights are stored under the Hub cache; after the first successful download,
subsequent runs load from disk and do not re-fetch blobs unless the revision
changes or the cache is cleared.

This module only sets variables that are unset, so user overrides (HF_HOME,
HF_HUB_CACHE) are respected.
"""

from __future__ import annotations

import os
from pathlib import Path

_CONFIGURED = False


def ensure_hub_cache() -> None:
    """Point HF_HOME / HF_HUB_CACHE at the standard location if not already set."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    if os.environ.get("HF_HUB_CACHE"):
        os.environ.setdefault("HF_HOME", str(Path(os.environ["HF_HUB_CACHE"]).parent))
        return

    if os.environ.get("HF_HOME"):
        root = Path(os.environ["HF_HOME"])
        os.environ.setdefault("HF_HUB_CACHE", str(root / "hub"))
        return

    default_root = Path.home() / ".cache" / "huggingface"
    os.environ.setdefault("HF_HOME", str(default_root))
    os.environ.setdefault("HF_HUB_CACHE", str(default_root / "hub"))
