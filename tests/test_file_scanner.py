from __future__ import annotations

from pathlib import Path

from app.discovery.file_scanner import FileScanner


def test_scanner_finds_only_supported_files(tmp_path: Path):
    (tmp_path / "a.txt").write_text("txt", encoding="utf-8")
    (tmp_path / "b.pdf").write_text("pdf", encoding="utf-8")
    (tmp_path / "c.docx").write_text("docx", encoding="utf-8")
    (tmp_path / "skip.md").write_text("md", encoding="utf-8")

    scanner = FileScanner((".txt", ".pdf", ".docx"))
    files = scanner.scan([tmp_path])

    extensions = sorted(file.extension for file in files)
    assert extensions == [".docx", ".pdf", ".txt"]


def test_scanner_returns_file_metadata(tmp_path: Path):
    sample = tmp_path / "sample.txt"
    sample.write_text("hello", encoding="utf-8")

    scanner = FileScanner((".txt",))
    files = scanner.scan([tmp_path])

    assert len(files) == 1
    file_info = files[0]
    assert file_info.file_path.is_absolute()
    assert file_info.file_name == "sample.txt"
    assert file_info.extension == ".txt"
    assert file_info.file_size == 5
    assert isinstance(file_info.modified_at, float)


def test_scanner_excludes_by_dir_name(tmp_path: Path):
    build_dir = tmp_path / "cmake-build-debug"
    build_dir.mkdir()
    (build_dir / "skip.txt").write_text("x", encoding="utf-8")
    keep = tmp_path / "keep.txt"
    keep.write_text("ok", encoding="utf-8")

    scanner = FileScanner((".txt",), excluded_dir_patterns=("cmake-build*",))
    files = scanner.scan([tmp_path])

    assert [item.file_name for item in files] == ["keep.txt"]


def test_scanner_excludes_by_full_dir_path(tmp_path: Path):
    private_dir = tmp_path / "docs" / "private"
    private_dir.mkdir(parents=True)
    (private_dir / "skip.txt").write_text("x", encoding="utf-8")
    keep = tmp_path / "docs" / "keep.txt"
    keep.write_text("ok", encoding="utf-8")

    scanner = FileScanner((".txt",), excluded_dir_patterns=(str(private_dir),))
    files = scanner.scan([tmp_path])

    assert [item.file_name for item in files] == ["keep.txt"]


def test_scanner_excludes_by_exact_file_name(tmp_path: Path):
    (tmp_path / "CMakeCache.txt").write_text("cache", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("notes", encoding="utf-8")

    scanner = FileScanner((".txt",), excluded_file_names=("CMakeCache.txt",))
    files = scanner.scan([tmp_path])

    assert [item.file_name for item in files] == ["notes.txt"]


def test_scanner_excludes_by_exact_file_path(tmp_path: Path):
    skip = tmp_path / "docs" / "skip.txt"
    skip.parent.mkdir()
    skip.write_text("skip", encoding="utf-8")
    keep = tmp_path / "docs" / "keep.txt"
    keep.write_text("keep", encoding="utf-8")

    scanner = FileScanner((".txt",), excluded_file_names=(str(skip),))
    files = scanner.scan([tmp_path])

    assert [item.file_name for item in files] == ["keep.txt"]


def test_scanner_excludes_by_glob(tmp_path: Path):
    (tmp_path / "compiler.log").write_text("log", encoding="utf-8")
    (tmp_path / "manual.txt").write_text("manual", encoding="utf-8")

    scanner = FileScanner((".txt", ".log"), excluded_file_globs=("*.log",))
    files = scanner.scan([tmp_path])

    assert [item.file_name for item in files] == ["manual.txt"]


def test_scanner_excludes_by_path_glob(tmp_path: Path):
    generated = tmp_path / "docs" / "generated" / "skip.txt"
    generated.parent.mkdir(parents=True)
    generated.write_text("skip", encoding="utf-8")
    keep = tmp_path / "docs" / "manual.txt"
    keep.write_text("manual", encoding="utf-8")

    scanner = FileScanner((".txt",), excluded_file_globs=("*/generated/*.txt",))
    files = scanner.scan([tmp_path])

    assert [item.file_name for item in files] == ["manual.txt"]


def test_scanner_excludes_too_large_txt(tmp_path: Path):
    (tmp_path / "big.txt").write_text("A" * 200, encoding="utf-8")
    (tmp_path / "small.txt").write_text("ok", encoding="utf-8")

    scanner = FileScanner((".txt",), txt_max_file_size_bytes=50)
    files = scanner.scan([tmp_path])

    assert [item.file_name for item in files] == ["small.txt"]


def test_scanner_excludes_vcpkg_and_ollama_like_dirs(tmp_path: Path):
    vcpkg_dir = tmp_path / "project" / "vcpkg-master" / "downloads"
    vcpkg_dir.mkdir(parents=True)
    (vcpkg_dir / "tool.txt").write_text("x", encoding="utf-8")
    ollama_dir = tmp_path / "tools" / ".ollama" / "models"
    ollama_dir.mkdir(parents=True)
    (ollama_dir / "model_card.txt").write_text("x", encoding="utf-8")
    keep = tmp_path / "docs" / "notes.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("ok", encoding="utf-8")

    scanner = FileScanner(
        (".txt",),
        excluded_dir_patterns=("vcpkg-master", "*vcpkg*", "ollama", "*ollama*", ".ollama"),
    )
    files = scanner.scan([tmp_path])

    assert [item.file_name for item in files] == ["notes.txt"]
