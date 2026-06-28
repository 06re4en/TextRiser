from __future__ import annotations

from pathlib import Path
import os

from docx import Document

from app.discovery.file_scanner import FileScanner
from app.embeddings.embedding_service import EmbeddingService
from app.indexing.content_filter import ContentFilter
from app.indexing.indexing_service import IndexingService
from app.parsers.parser_factory import ParserFactory
from app.preprocessing.chunker import TextChunker
from app.preprocessing.cleaner import TextCleaner
from app.vector_store.chroma_manager import ChromaManager

from tests.conftest import FakeEmbeddingModel


def _build_service(
    tmp_path: Path,
    sqlite_manager,
    test_logger,
    content_filter: ContentFilter | None = None,
    *,
    chunk_size: int = 100,
    chunk_overlap: int = 20,
    index_fingerprint: str | None = None,
    index_lock_path: Path | None = None,
    use_fast_mtime_check: bool = True,
):
    return IndexingService(
        scanner=FileScanner((".txt", ".pdf", ".docx")),
        parser_factory=ParserFactory(),
        cleaner=TextCleaner(),
        chunker=TextChunker(chunk_size, chunk_overlap),
        sqlite_manager=sqlite_manager,
        embedding_service=EmbeddingService(model_name="fake", model=FakeEmbeddingModel()),
        chroma_manager=ChromaManager(tmp_path / "chroma", "idx_test"),
        logger=test_logger,
        content_filter=content_filter,
        index_fingerprint=index_fingerprint,
        index_lock_path=index_lock_path,
        use_fast_mtime_check=use_fast_mtime_check,
    )


def _content_filter() -> ContentFilter:
    return ContentFilter(
        include_file_names=(),
        include_file_globs=(),
        min_text_length_for_index=200,
        min_alpha_ratio=0.40,
        max_line_length=500,
        max_long_line_ratio=0.30,
        max_log_line_ratio=0.30,
        max_path_token_ratio=0.20,
        max_repeated_line_ratio=0.50,
        min_natural_language_ratio=0.25,
        max_entropy_score=4.8,
        noise_score_threshold=4,
        min_non_empty_chars_hard=30,
        max_non_printable_ratio=0.10,
        max_replacement_char_ratio=0.03,
    )


def _natural_text() -> str:
    return "This document is for indexing and retrieval with clear natural language. " * 12


def _noise_text() -> str:
    return "\n".join(
        [f"2026-01-01 10:00:{i:02d} INFO C:\\build\\x64\\obj\\m{i}.obj -DDEBUG compile failed" for i in range(40)]
    )


def test_indexing_service_end_to_end(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    (docs_dir / "a.txt").write_text("hello world", encoding="utf-8")
    doc = Document()
    doc.add_paragraph("docx text")
    doc.save(docs_dir / "b.docx")

    service = _build_service(tmp_path, sqlite_manager, test_logger)
    summary = service.index_directories([docs_dir])

    assert summary["found"] == 2
    assert summary["indexed"] == 2
    assert summary["errors"] == 0


def test_indexing_service_skips_unchanged_files(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    file_path = docs_dir / "a.txt"
    file_path.write_text("same content", encoding="utf-8")

    service = _build_service(tmp_path, sqlite_manager, test_logger)
    first = service.index_directories([docs_dir])
    second = service.index_directories([docs_dir])

    assert first["indexed"] == 1
    assert second["skipped"] == 1
    assert second["indexed"] == 0


def test_indexing_service_force_reindex_processes_unchanged_files(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    file_path = docs_dir / "a.txt"
    file_path.write_text("same content", encoding="utf-8")

    service = _build_service(tmp_path, sqlite_manager, test_logger)
    first = service.index_directories([docs_dir])
    second = service.index_directories([docs_dir], force_reindex=True)

    assert first["indexed"] == 1
    assert second["indexed"] == 1
    assert second["skipped"] == 0


def test_indexing_service_continues_after_file_error(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    (docs_dir / "ok.txt").write_text("good", encoding="utf-8")
    (docs_dir / "bad.pdf").write_bytes(b"broken pdf")

    service = _build_service(tmp_path, sqlite_manager, test_logger)
    summary = service.index_directories([docs_dir])

    assert summary["found"] == 2
    assert summary["indexed"] == 1
    assert summary["errors"] == 1


def test_indexing_service_removes_deleted_files_from_stores(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    file_path = docs_dir / "a.txt"
    file_path.write_text("delete me later", encoding="utf-8")

    service = _build_service(tmp_path, sqlite_manager, test_logger)
    first = service.index_directories([docs_dir])
    assert first["indexed"] == 1
    assert len(sqlite_manager.list_documents()) == 1
    assert service.chroma_manager.get_collection_count() == 1

    file_path.unlink()
    second = service.index_directories([docs_dir])
    assert second["found"] == 0
    assert len(sqlite_manager.list_documents()) == 0
    assert service.chroma_manager.get_collection_count() == 0


def test_indexing_service_manual_clear_index(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.txt").write_text("to be cleared", encoding="utf-8")

    service = _build_service(tmp_path, sqlite_manager, test_logger)
    summary = service.index_directories([docs_dir])
    assert summary["indexed"] == 1
    assert len(sqlite_manager.list_documents()) == 1
    assert service.chroma_manager.get_collection_count() == 1

    service.clear_index()

    assert sqlite_manager.list_documents() == []
    assert service.chroma_manager.get_collection_count() == 0


def test_indexing_service_invalid_progress_every_raises(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.txt").write_text("content", encoding="utf-8")
    service = _build_service(tmp_path, sqlite_manager, test_logger)

    try:
        service.index_directories([docs_dir], progress_every=0)
    except ValueError as exc:
        assert "progress_every" in str(exc)
    else:
        raise AssertionError("ValueError expected for progress_every <= 0")


def test_indexing_service_progress_callback_receives_events(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.txt").write_text("content", encoding="utf-8")
    service = _build_service(tmp_path, sqlite_manager, test_logger)
    events: list[dict[str, object]] = []

    summary = service.index_directories([docs_dir], progress_every=1, progress_callback=events.append)

    assert summary["indexed"] == 1
    assert events[0]["phase"] == "started"
    assert any(event["phase"] == "scan_finished" for event in events)
    assert any(event["phase"] == "progress" for event in events)
    assert events[-1]["phase"] == "finished"


def test_indexing_service_progress_callback_error_does_not_break_indexing(
    tmp_path: Path,
    sqlite_manager,
    test_logger,
):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.txt").write_text("content", encoding="utf-8")
    service = _build_service(tmp_path, sqlite_manager, test_logger)

    def broken_callback(_payload):
        raise RuntimeError("callback failed")

    summary = service.index_directories([docs_dir], progress_callback=broken_callback)

    assert summary["indexed"] == 1
    assert summary["errors"] == 0


def test_indexing_service_skips_noise_text_with_reason(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    noise_file = docs_dir / "trace.txt"
    noise_file.write_text(_noise_text(), encoding="utf-8")

    service = _build_service(tmp_path, sqlite_manager, test_logger, content_filter=_content_filter())
    summary = service.index_directories([docs_dir])

    assert summary["found"] == 1
    assert summary["indexed"] == 0
    assert summary["skipped"] == 1


def test_indexing_service_reindexes_only_modified_file(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    for name in ("a.txt", "b.txt", "c.txt"):
        (docs_dir / name).write_text(f"{name} {_natural_text()}", encoding="utf-8")

    service = _build_service(tmp_path, sqlite_manager, test_logger)
    first = service.index_directories([docs_dir])
    (docs_dir / "b.txt").write_text("b changed " + _natural_text() + _natural_text(), encoding="utf-8")
    second = service.index_directories([docs_dir])

    assert first["indexed"] == 3
    assert second["indexed"] == 1
    assert second["modified"] == 1
    assert second["unchanged"] == 2


def test_indexing_service_mtime_changed_hash_same_is_unchanged(
    tmp_path: Path,
    sqlite_manager,
    test_logger,
):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    file_path = docs_dir / "a.txt"
    file_path.write_text(_natural_text(), encoding="utf-8")
    service = _build_service(tmp_path, sqlite_manager, test_logger)
    events: list[dict[str, object]] = []

    first = service.index_directories([docs_dir])
    new_time = file_path.stat().st_mtime + 10
    os.utime(file_path, (new_time, new_time))
    second = service.index_directories([docs_dir], progress_every=1, progress_callback=events.append)

    assert first["indexed"] == 1
    assert second["indexed"] == 0
    assert second["unchanged"] == 1
    assert any(event.get("reason") == "hash_unchanged" for event in events if event.get("phase") == "progress")


def test_indexing_service_content_filter_skip_cleans_stale_chunks_and_vectors(
    tmp_path: Path,
    sqlite_manager,
    test_logger,
):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    file_path = docs_dir / "trace.txt"
    file_path.write_text(_natural_text(), encoding="utf-8")
    service = _build_service(tmp_path, sqlite_manager, test_logger, content_filter=_content_filter())

    first = service.index_directories([docs_dir])
    document = sqlite_manager.get_document_by_path(str(file_path.resolve()))
    assert document is not None
    document_id = int(document["document_id"])
    assert first["indexed"] == 1
    assert sqlite_manager.count_chunks_by_document_id(document_id) > 0
    assert service.chroma_manager.count_document_chunks(document_id) > 0

    file_path.write_text(_noise_text(), encoding="utf-8")
    second = service.index_directories([docs_dir])
    document = sqlite_manager.get_document_by_id(document_id)

    assert second["indexed"] == 0
    assert second["skipped"] == 1
    assert second["content_skipped"] == 1
    assert document is not None
    assert document["parse_status"] == "skipped"
    assert document["index_status"] == "skipped"
    assert document["chunks_count"] == 0
    assert sqlite_manager.count_chunks_by_document_id(document_id) == 0
    assert sqlite_manager.get_document_metadata(document_id) is None
    with sqlite_manager._connect() as conn:
        fts_row = conn.execute("SELECT 1 FROM documents_fts WHERE document_id = ?", (document_id,)).fetchone()
    assert fts_row is None
    assert service.chroma_manager.count_document_chunks(document_id) == 0


def test_indexing_service_repairs_missing_chroma_vectors(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    file_path = docs_dir / "a.txt"
    file_path.write_text(_natural_text(), encoding="utf-8")
    service = _build_service(tmp_path, sqlite_manager, test_logger)

    first = service.index_directories([docs_dir])
    document = sqlite_manager.get_document_by_path(str(file_path.resolve()))
    assert first["indexed"] == 1
    assert document is not None
    document_id = int(document["document_id"])
    expected_vectors = service.chroma_manager.count_document_chunks(document_id)
    service.chroma_manager.delete_document_chunks(document_id)

    second = service.index_directories([docs_dir])

    assert second["repaired"] == 1
    assert second["indexed"] == 1
    assert service.chroma_manager.count_document_chunks(document_id) == expected_vectors


def test_indexing_service_repairs_missing_fts_row(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    file_path = docs_dir / "a.txt"
    file_path.write_text(_natural_text(), encoding="utf-8")
    service = _build_service(tmp_path, sqlite_manager, test_logger)

    first = service.index_directories([docs_dir])
    document = sqlite_manager.get_document_by_path(str(file_path.resolve()))
    assert first["indexed"] == 1
    assert document is not None
    document_id = int(document["document_id"])
    with sqlite_manager._connect() as conn:
        conn.execute("DELETE FROM documents_fts WHERE document_id = ?", (document_id,))

    second = service.index_directories([docs_dir])

    assert second["repaired"] == 1
    assert second["indexed"] == 1
    with sqlite_manager._connect() as conn:
        fts_row = conn.execute("SELECT 1 FROM documents_fts WHERE document_id = ?", (document_id,)).fetchone()
    assert fts_row is not None


def test_indexing_service_reindexes_when_config_fingerprint_changes(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    file_path = docs_dir / "a.txt"
    file_path.write_text(_natural_text(), encoding="utf-8")
    first_service = _build_service(
        tmp_path,
        sqlite_manager,
        test_logger,
        chunk_size=100,
        index_fingerprint="fingerprint-100",
    )
    second_service = _build_service(
        tmp_path,
        sqlite_manager,
        test_logger,
        chunk_size=200,
        chunk_overlap=20,
        index_fingerprint="fingerprint-200",
    )

    first = first_service.index_directories([docs_dir])
    second = second_service.index_directories([docs_dir])
    document = sqlite_manager.get_document_by_path(str(file_path.resolve()))

    assert first["indexed"] == 1
    assert second["config_changed"] == 1
    assert second["indexed"] == 1
    assert document is not None
    assert document["index_fingerprint"] == "fingerprint-200"


def test_indexing_service_lock_file_blocks_parallel_indexing(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.txt").write_text(_natural_text(), encoding="utf-8")
    lock_path = tmp_path / "index.lock"
    lock_path.write_text("123", encoding="utf-8")
    service = _build_service(tmp_path, sqlite_manager, test_logger, index_lock_path=lock_path)

    try:
        service.index_directories([docs_dir])
    except RuntimeError as exc:
        assert "Indexing is already running" in str(exc)
    else:
        raise AssertionError("RuntimeError expected when index lock exists")
