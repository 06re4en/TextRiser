from __future__ import annotations

from pathlib import Path

from app.parsers.txt_parser import TxtParser


def test_txt_parser_reads_plain_text(tmp_path: Path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("line 1\nline 2", encoding="utf-8")

    result = TxtParser().parse(file_path)

    assert result.status == "success"
    assert result.text == "line 1\nline 2"
    assert result.parser_name == "TxtParser"


def test_txt_parser_handles_empty_file(tmp_path: Path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    result = TxtParser().parse(file_path)

    assert result.status == "success"
    assert result.text == ""
