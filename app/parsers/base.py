"""Base parser contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from app.models import ParseResult


class BaseParser(ABC):
    """Abstract document parser interface."""

    @abstractmethod
    def parse(self, file_path: Path) -> ParseResult:
        """Parse file and return normalized parse result."""
