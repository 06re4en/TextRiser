from __future__ import annotations

from pathlib import Path

from docx import Document

from app.parsers.docx_parser import DocxParser


def test_docx_parser_reads_text(tmp_path: Path):
    file_path = tmp_path / "sample.docx"
    document = Document()
    document.add_paragraph("Hello")
    document.add_paragraph("DOCX")
    document.save(file_path)

    result = DocxParser().parse(file_path)

    assert result.status == "success"
    assert "Hello" in result.text
    assert "DOCX" in result.text


def test_docx_parser_returns_status(tmp_path: Path):
    file_path = tmp_path / "empty.docx"
    document = Document()
    document.save(file_path)

    result = DocxParser().parse(file_path)

    assert result.status == "success"
    assert result.parser_name == "DocxParser"
