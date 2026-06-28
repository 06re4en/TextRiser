"""Factory for selecting parser by file extension."""

from __future__ import annotations

from app.parsers.base import BaseParser
from app.parsers.docx_parser import DocxParser
from app.parsers.pdf_parser import PdfParser
from app.parsers.txt_parser import TxtParser


class ParserFactory:
    """Produces parser instances for supported extensions."""

    def __init__(self) -> None:
        """Initialize parser mapping."""
        self._mapping: dict[str, BaseParser] = {
            ".txt": TxtParser(),
            ".pdf": PdfParser(),
            ".docx": DocxParser(),
        }

    def get_parser(self, extension: str) -> BaseParser:
        """Return parser instance for extension."""
        ext = extension.lower()
        if ext not in self._mapping:
            raise ValueError(f"Unsupported file extension: {extension}")
        return self._mapping[ext]
