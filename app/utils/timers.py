"""Timing utilities."""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
import logging


@contextmanager
def log_timing(logger: logging.Logger, label: str):
    """Context manager for measuring and logging elapsed time."""
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        logger.debug("%s completed in %.3f sec", label, elapsed)
