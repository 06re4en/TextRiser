from __future__ import annotations

from app.models import Chunk


def test_sqlite_manager_creates_tables(sqlite_manager):
    docs = sqlite_manager.list_documents()
    assert docs == []


def test_sqlite_manager_saves_document_and_chunks(sqlite_manager):
    document_id = sqlite_manager.upsert_document(
        file_path="C:/tmp/a.txt",
        file_name="a.txt",
        extension=".txt",
        file_size=10,
        modified_at=1.0,
        content_hash="hash-1",
        parse_status="success",
        parser_name="TxtParser",
        text_length=10,
        chunks_count=2,
        error_message=None,
    )

    chunks = [
        Chunk(chunk_index=0, text="abc", char_start=0, char_end=3),
        Chunk(chunk_index=1, text="def", char_start=3, char_end=6),
    ]
    chunk_ids = sqlite_manager.insert_chunks(document_id, chunks)

    assert len(chunk_ids) == 2
    stored = sqlite_manager.get_document_by_path("C:/tmp/a.txt")
    assert stored is not None
    assert stored["document_id"] == document_id


def test_sqlite_manager_detects_changed_file(sqlite_manager):
    sqlite_manager.upsert_document(
        file_path="C:/tmp/a.txt",
        file_name="a.txt",
        extension=".txt",
        file_size=10,
        modified_at=1.0,
        content_hash="hash-1",
        parse_status="success",
        parser_name="TxtParser",
        text_length=10,
        chunks_count=1,
        error_message=None,
    )

    assert sqlite_manager.file_changed("C:/tmp/a.txt", "hash-1") is False
    assert sqlite_manager.file_changed("C:/tmp/a.txt", "hash-2") is True
    assert sqlite_manager.file_changed("C:/tmp/new.txt", "hash-x") is True


def test_sqlite_manager_get_methods_for_retrieval(sqlite_manager):
    document_id = sqlite_manager.upsert_document(
        file_path="C:/tmp/retrieval.txt",
        file_name="retrieval.txt",
        extension=".txt",
        file_size=100,
        modified_at=2.0,
        content_hash="hash-r",
        parse_status="success",
        parser_name="TxtParser",
        text_length=20,
        chunks_count=2,
        error_message=None,
    )
    chunk_ids = sqlite_manager.insert_chunks(
        document_id,
        [
            Chunk(chunk_index=0, text="first", char_start=0, char_end=5),
            Chunk(chunk_index=1, text="second", char_start=6, char_end=12),
        ],
    )

    doc = sqlite_manager.get_document_by_id(document_id)
    assert doc is not None
    assert doc["file_name"] == "retrieval.txt"

    chunk = sqlite_manager.get_chunk_by_id(chunk_ids[0])
    assert chunk is not None
    assert chunk["text"] == "first"

    all_chunks = sqlite_manager.get_chunks_by_document_id(document_id)
    assert len(all_chunks) == 2
    assert all_chunks[0]["chunk_index"] == 0


def test_sqlite_manager_clear_index_data(sqlite_manager):
    document_id = sqlite_manager.upsert_document(
        file_path="C:/tmp/cleanup.txt",
        file_name="cleanup.txt",
        extension=".txt",
        file_size=50,
        modified_at=3.0,
        content_hash="hash-clean",
        parse_status="success",
        parser_name="TxtParser",
        text_length=12,
        chunks_count=1,
        error_message=None,
    )
    sqlite_manager.insert_chunks(
        document_id,
        [Chunk(chunk_index=0, text="cleanup", char_start=0, char_end=7)],
    )

    sqlite_manager.clear_index_data()

    assert sqlite_manager.list_documents() == []
    assert sqlite_manager.get_chunks_by_document_id(document_id) == []
