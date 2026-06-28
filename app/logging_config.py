"""Logging configuration for the application."""

from __future__ import annotations

from pathlib import Path
import logging


def setup_logging(log_dir: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure root logger to write into console and file outputs."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "indexer.log"

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    logger = logging.getLogger("rag_indexer")
    logger.setLevel(level)
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    logger.propagate = False
    return logger
