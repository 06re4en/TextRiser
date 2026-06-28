from __future__ import annotations

from pathlib import Path
import os

from app.indexing.incremental_planner import IncrementalIndexPlanner, IndexAction
from app.models import Chunk, DocumentMetadata, FileInfo


class FakeChromaManager:
    def __init__(self):
        self.counts: dict[int, int] = {}

    def count_document_chunks(self, document_id: int) -> int:
        return self.counts.get(document_id, 0)

    def document_chunks_exist(self, document_id: int, expected_count: int) -> bool:
        return self.count_document_chunks(document_id) == expected_count


def _file_info(path: Path) -> FileInfo:
    st = path.stat()
    return FileInfo(
        file_path=path.resolve(),
        file_name=path.name,
        extension=path.suffix.lower(),
        file_size=st.st_size,
        modified_at=st.st_mtime,
    )


def _metadata(document_id: int) -> DocumentMetadata:
    return DocumentMetadata(
        document_id=document_id,
        title="title",
        authors=None,
        keywords=None,
        summary="summary",
        first_page_text="text",
        normalized_file_name="doc",
        normalized_authors="",
        normalized_title="title",
    )


def _insert_document(
    sqlite_manager,
    path: Path,
    *,
    content_hash: str = "hash-1",
    fingerprint: str = "fp",
    chunks_count: int = 1,
    needs_repair: int = 0,
    with_chunks: bool = True,
    with_metadata: bool = True,
    with_fts: bool = True,
) -> int:
    info = _file_info(path)
    document_id = sqlite_manager.upsert_document(
        file_path=str(info.file_path),
        file_name=info.file_name,
        extension=info.extension,
        file_size=info.file_size,
        modified_at=info.modified_at,
        content_hash=content_hash,
        parse_status="success",
        parser_name="TxtParser",
        text_length=len(path.read_text(encoding="utf-8")),
        chunks_count=chunks_count,
        error_message=None,
        index_fingerprint=fingerprint,
        needs_repair=needs_repair,
    )
    metadata = _metadata(document_id)
    if with_chunks:
        sqlite_manager.insert_chunks(
            document_id,
            [Chunk(chunk_index=0, text="chunk", char_start=0, char_end=5)],
        )
    if with_metadata:
        sqlite_manager.upsert_document_metadata(metadata)
    if with_fts:
        sqlite_manager.upsert_documents_fts(
            document_id=document_id,
            file_name=info.file_name,
            file_path=str(info.file_path),
            metadata=metadata,
            full_text="chunk",
        )
    return document_id


def _planner(sqlite_manager, chroma_manager, test_logger, *, fingerprint: str = "fp") -> IncrementalIndexPlanner:
    return IncrementalIndexPlanner(
        sqlite_manager=sqlite_manager,
        chroma_manager=chroma_manager,
        index_fingerprint=fingerprint,
        logger=test_logger,
    )


def test_planner_marks_new_when_document_missing(sqlite_manager, tmp_path: Path, test_logger):
    path = tmp_path / "doc.txt"
    path.write_text("new text", encoding="utf-8")
    chroma = FakeChromaManager()

    plan = _planner(sqlite_manager, chroma, test_logger).build_plan(roots=[tmp_path], files=[_file_info(path)])

    assert plan.items[0].action == IndexAction.NEW


def test_planner_marks_unchanged_by_mtime_size_without_hash(
    sqlite_manager,
    tmp_path: Path,
    test_logger,
    monkeypatch,
):
    path = tmp_path / "doc.txt"
    path.write_text("same text", encoding="utf-8")
    document_id = _insert_document(sqlite_manager, path)
    chroma = FakeChromaManager()
    chroma.counts[document_id] = 1

    def fail_hash(_path):
        raise AssertionError("hash should not be computed on mtime/size fast path")

    monkeypatch.setattr("app.indexing.incremental_planner.compute_sha256", fail_hash)
    plan = _planner(sqlite_manager, chroma, test_logger).build_plan(roots=[tmp_path], files=[_file_info(path)])

    assert plan.items[0].action == IndexAction.UNCHANGED
    assert plan.items[0].reason == "mtime_size_unchanged"


def test_planner_marks_unchanged_by_hash_when_mtime_changed(
    sqlite_manager,
    tmp_path: Path,
    test_logger,
    monkeypatch,
):
    path = tmp_path / "doc.txt"
    path.write_text("same text", encoding="utf-8")
    document_id = _insert_document(sqlite_manager, path, content_hash="same-hash")
    chroma = FakeChromaManager()
    chroma.counts[document_id] = 1
    new_time = path.stat().st_mtime + 10
    os.utime(path, (new_time, new_time))
    monkeypatch.setattr("app.indexing.incremental_planner.compute_sha256", lambda _path: "same-hash")

    plan = _planner(sqlite_manager, chroma, test_logger).build_plan(roots=[tmp_path], files=[_file_info(path)])

    assert plan.items[0].action == IndexAction.UNCHANGED
    assert plan.items[0].reason == "hash_unchanged"
    assert plan.items[0].current_hash == "same-hash"


def test_planner_marks_modified_when_hash_changed(sqlite_manager, tmp_path: Path, test_logger, monkeypatch):
    path = tmp_path / "doc.txt"
    path.write_text("old text", encoding="utf-8")
    document_id = _insert_document(sqlite_manager, path, content_hash="old-hash")
    chroma = FakeChromaManager()
    chroma.counts[document_id] = 1
    new_time = path.stat().st_mtime + 10
    os.utime(path, (new_time, new_time))
    monkeypatch.setattr("app.indexing.incremental_planner.compute_sha256", lambda _path: "new-hash")

    plan = _planner(sqlite_manager, chroma, test_logger).build_plan(roots=[tmp_path], files=[_file_info(path)])

    assert plan.items[0].action == IndexAction.MODIFIED
    assert plan.items[0].reason == "content_hash_changed"


def test_planner_marks_deleted_for_stored_file_missing_from_scan(sqlite_manager, tmp_path: Path, test_logger):
    path = tmp_path / "doc.txt"
    path.write_text("delete text", encoding="utf-8")
    document_id = _insert_document(sqlite_manager, path)
    chroma = FakeChromaManager()
    chroma.counts[document_id] = 1

    plan = _planner(sqlite_manager, chroma, test_logger).build_plan(roots=[tmp_path], files=[])

    assert plan.items[0].action == IndexAction.DELETED


def test_planner_marks_forced_for_existing_file(sqlite_manager, tmp_path: Path, test_logger):
    path = tmp_path / "doc.txt"
    path.write_text("same text", encoding="utf-8")
    document_id = _insert_document(sqlite_manager, path)
    chroma = FakeChromaManager()
    chroma.counts[document_id] = 1

    plan = _planner(sqlite_manager, chroma, test_logger).build_plan(
        roots=[tmp_path],
        files=[_file_info(path)],
        force_reindex=True,
    )

    assert plan.items[0].action == IndexAction.FORCED


def test_planner_marks_config_changed_when_fingerprint_differs(sqlite_manager, tmp_path: Path, test_logger):
    path = tmp_path / "doc.txt"
    path.write_text("same text", encoding="utf-8")
    document_id = _insert_document(sqlite_manager, path, fingerprint="old-fp")
    chroma = FakeChromaManager()
    chroma.counts[document_id] = 1

    plan = _planner(sqlite_manager, chroma, test_logger, fingerprint="new-fp").build_plan(
        roots=[tmp_path],
        files=[_file_info(path)],
    )

    assert plan.items[0].action == IndexAction.CONFIG_CHANGED


def test_planner_marks_needs_repair_when_document_flagged(sqlite_manager, tmp_path: Path, test_logger):
    path = tmp_path / "doc.txt"
    path.write_text("same text", encoding="utf-8")
    document_id = _insert_document(sqlite_manager, path, needs_repair=1)
    chroma = FakeChromaManager()
    chroma.counts[document_id] = 1

    plan = _planner(sqlite_manager, chroma, test_logger).build_plan(roots=[tmp_path], files=[_file_info(path)])

    assert plan.items[0].action == IndexAction.NEEDS_REPAIR


def test_planner_marks_needs_repair_when_chunks_missing(sqlite_manager, tmp_path: Path, test_logger):
    path = tmp_path / "doc.txt"
    path.write_text("same text", encoding="utf-8")
    document_id = _insert_document(sqlite_manager, path, with_chunks=False)
    chroma = FakeChromaManager()
    chroma.counts[document_id] = 1

    plan = _planner(sqlite_manager, chroma, test_logger).build_plan(roots=[tmp_path], files=[_file_info(path)])

    assert plan.items[0].action == IndexAction.NEEDS_REPAIR


def test_planner_marks_needs_repair_when_metadata_missing(sqlite_manager, tmp_path: Path, test_logger):
    path = tmp_path / "doc.txt"
    path.write_text("same text", encoding="utf-8")
    document_id = _insert_document(sqlite_manager, path, with_metadata=False)
    chroma = FakeChromaManager()
    chroma.counts[document_id] = 1

    plan = _planner(sqlite_manager, chroma, test_logger).build_plan(roots=[tmp_path], files=[_file_info(path)])

    assert plan.items[0].action == IndexAction.NEEDS_REPAIR


def test_planner_marks_needs_repair_when_fts_missing(sqlite_manager, tmp_path: Path, test_logger):
    path = tmp_path / "doc.txt"
    path.write_text("same text", encoding="utf-8")
    document_id = _insert_document(sqlite_manager, path, with_fts=False)
    chroma = FakeChromaManager()
    chroma.counts[document_id] = 1

    plan = _planner(sqlite_manager, chroma, test_logger).build_plan(roots=[tmp_path], files=[_file_info(path)])

    assert plan.items[0].action == IndexAction.NEEDS_REPAIR


def test_planner_marks_needs_repair_when_chroma_count_differs(sqlite_manager, tmp_path: Path, test_logger):
    path = tmp_path / "doc.txt"
    path.write_text("same text", encoding="utf-8")
    document_id = _insert_document(sqlite_manager, path)
    chroma = FakeChromaManager()
    chroma.counts[document_id] = 0

    plan = _planner(sqlite_manager, chroma, test_logger).build_plan(roots=[tmp_path], files=[_file_info(path)])

    assert plan.items[0].action == IndexAction.NEEDS_REPAIR
