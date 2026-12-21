"""QuietZero reproducible benchmark harness."""

from __future__ import annotations

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark CLI without eagerly importing the runner module."""
    from .runner import main as _runner_main

    return _runner_main(argv)
