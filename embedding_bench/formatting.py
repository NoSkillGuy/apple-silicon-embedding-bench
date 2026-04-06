"""Human-readable formatting for benchmark output."""

from __future__ import annotations


def format_parameter_count(n: int | None) -> str:
    """Compact parameter count for terminal tables (e.g. ``117.0M``)."""
    if n is None or n <= 0:
        return "—"
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)
