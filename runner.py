#!/usr/bin/env python3
"""Single entry: PyTorch-only benchmark, or PyTorch + MLX comparison.

- ``python runner.py`` … same as ``python runner.py torch`` — PyTorch only (writes ``results.json``).
- ``python runner.py compare`` — PyTorch + MLX (writes ``results_compare.json``).

Implementation: ``embedding_bench.cli.runner`` and ``embedding_bench.cli.compare``.
"""

from __future__ import annotations

import sys

from embedding_bench.cli.compare import main as main_compare
from embedding_bench.cli.runner import main as main_torch


def main() -> int:
    argv = sys.argv[1:]
    if not argv:
        return main_torch(None)
    if argv[0] == "compare":
        return main_compare(argv[1:])
    if argv[0] == "torch":
        return main_torch(argv[1:])
    return main_torch(argv)


if __name__ == "__main__":
    raise SystemExit(main())
