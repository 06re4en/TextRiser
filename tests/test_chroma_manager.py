from __future__ import annotations

from pathlib import Path

from app.models import Chunk
from app.vector_store.chroma_manager import ChromaManager


def test_chroma_manager_add_and_delete_document_chunks(tmp_path: Path):
    manager = ChromaManager(tmp_path / "chroma_test", collection_name="test_collection")

    chunks = [
        Chunk(chunk_index=0, text="chunk 1", char_start=0, char_end=7),
        Chunk(chunk_index=1, text="chunk 2", char_start=8, char_end=15),
    ]
    embeddings = [[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]]

    manager.add_chunks(
        document_id=1,
        file_metadata={
            "file_path": "C:/tmp/doc.txt",
            "file_name": "doc.txt",
            "extension": ".txt",
        },
        chunks=chunks,
        embeddings=embeddings,
        sqlite_chunk_ids=[11, 12],
    )

    assert manager.get_collection_count() == 2

    manager.delete_document_chunks(1)
    assert manager.get_collection_count() == 0


def test_chroma_manager_search_returns_expected_shape(tmp_path: Path):
    manager = ChromaManager(tmp_path / "chroma_test", collection_name="test_collection")
    chunks = [Chunk(chunk_index=0, text="python sqlite", char_start=0, char_end=13)]
    embeddings = [[0.9, 0.1, 0.0]]
    manager.add_chunks(
        document_id=1,
        file_metadata={
            "file_path": "C:/tmp/doc.txt",
            "file_name": "doc.txt",
            "extension": ".txt",
        },
        chunks=chunks,
        embeddings=embeddings,
        sqlite_chunk_ids=[101],
    )

    result = manager.search(query_embedding=[0.9, 0.1, 0.0], top_k=5)

    assert "ids" in result
    assert "metadatas" in result
    assert "distances" in result
    assert "documents" in result
    assert len(result["ids"][0]) == 1


def test_chroma_manager_search_on_empty_collection_returns_empty(tmp_path: Path):
    manager = ChromaManager(tmp_path / "chroma_test", collection_name="test_collection")

    result = manager.search(query_embedding=[0.0, 0.0, 0.0], top_k=3)

    assert result["ids"] == [[]]
    assert result["metadatas"] == [[]]
    assert result["distances"] == [[]]
    assert result["documents"] == [[]]


def test_chroma_manager_clear_index_data(tmp_path: Path):
    manager = ChromaManager(tmp_path / "chroma_test", collection_name="test_collection")
    manager.add_chunks(
        document_id=1,
        file_metadata={
            "file_path": "C:/tmp/doc.txt",
            "file_name": "doc.txt",
            "extension": ".txt",
        },
        chunks=[Chunk(chunk_index=0, text="hello", char_start=0, char_end=5)],
        embeddings=[[0.1, 0.2, 0.3]],
        sqlite_chunk_ids=[201],
    )
    assert manager.get_collection_count() == 1

    manager.clear_index_data()

    assert manager.get_collection_count() == 0
