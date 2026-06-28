from __future__ import annotations

from pathlib import Path

import pytest

from app.discovery.file_scanner import FileScanner
from app.embeddings.embedding_service import EmbeddingService
from app.indexing.indexing_service import IndexingService
from app.models import SearchResult
from app.parsers.parser_factory import ParserFactory
from app.preprocessing.chunker import TextChunker
from app.preprocessing.cleaner import TextCleaner
from app.retrieval_service import RetrievalService
from app.vector_store.chroma_manager import ChromaManager


class SpyEmbeddingService:
    def __init__(self):
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [1.0, 0.0, 0.0]


class SpyChromaManager:
    def __init__(self):
        self.calls: list[tuple[list[float], int]] = []

    def search(self, query_embedding: list[float], top_k: int = 5):
        self.calls.append((query_embedding, top_k))
        return {
            "ids": [["11"]],
            "metadatas": [[
                {
                    "document_id": 3,
                    "chunk_id": 11,
                    "file_path": "C:/tmp/a.txt",
                    "file_name": "a.txt",
                    "extension": ".txt",
                    "chunk_index": 0,
                }
            ]],
            "distances": [[0.123]],
            "documents": [["python chunk"]],
        }


def test_retrieval_service_empty_query_returns_empty_response(test_logger):
    service = RetrievalService(embedding_service=SpyEmbeddingService(), chroma_manager=SpyChromaManager(), logger=test_logger)
    response = service.search_with_response(query="", top_k=5)

    assert response.results == []
    assert response.query == ""


def test_retrieval_service_spaces_only_query_returns_empty_response(test_logger):
    service = RetrievalService(embedding_service=SpyEmbeddingService(), chroma_manager=SpyChromaManager(), logger=test_logger)
    response = service.search_with_response(query="     ", top_k=5)

    assert response.results == []
    assert response.query == ""


def test_retrieval_service_valid_query_calls_embedding_and_chroma(test_logger):
    embedding = SpyEmbeddingService()
    chroma = SpyChromaManager()
    service = RetrievalService(embedding_service=embedding, chroma_manager=chroma, logger=test_logger)

    results = service.search("   python   sqlite   ", top_k=7)

    assert embedding.queries == ["python sqlite"]
    assert chroma.calls == [([1.0, 0.0, 0.0], 7)]
    assert isinstance(results[0], SearchResult)
    assert results[0].chunk_id == "11"


def test_retrieval_service_invalid_top_k_raises(test_logger):
    service = RetrievalService(embedding_service=SpyEmbeddingService(), chroma_manager=SpyChromaManager(), logger=test_logger)
    with pytest.raises(ValueError, match="top_k"):
        service.search("python", top_k=0)


def test_retrieval_service_clamps_too_large_top_k(test_logger):
    embedding = SpyEmbeddingService()
    chroma = SpyChromaManager()
    service = RetrievalService(
        embedding_service=embedding,
        chroma_manager=chroma,
        logger=test_logger,
        max_top_k=10,
    )

    _ = service.search("python", top_k=1000)
    assert chroma.calls[0][1] == 10


class KeywordEmbeddingModel:
    def encode(self, payload):
        if isinstance(payload, str):
            return self._encode_one(payload)
        return [self._encode_one(text) for text in payload]

    @staticmethod
    def _encode_one(text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "python" in lower else 0.0,
            1.0 if "sqlite" in lower or "database" in lower else 0.0,
            1.0 if "machine learning" in lower or "нейрон" in lower else 0.0,
        ]


def _build_indexing_service(tmp_path: Path, sqlite_manager, test_logger):
    return IndexingService(
        scanner=FileScanner((".txt",)),
        parser_factory=ParserFactory(),
        cleaner=TextCleaner(),
        chunker=TextChunker(300, 0),
        sqlite_manager=sqlite_manager,
        embedding_service=EmbeddingService(model_name="fake", model=KeywordEmbeddingModel()),
        chroma_manager=ChromaManager(tmp_path / "chroma", "retrieval_integration"),
        logger=test_logger,
    )


def test_retrieval_service_integration_returns_relevant_chunk(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "python.txt").write_text("Python is great for scripting and automation.", encoding="utf-8")
    (docs_dir / "db.txt").write_text("SQLite is a lightweight embedded database.", encoding="utf-8")
    (docs_dir / "ml.txt").write_text("Machine learning covers neural networks and training.", encoding="utf-8")

    indexing = _build_indexing_service(tmp_path, sqlite_manager, test_logger)
    summary = indexing.index_directories([docs_dir])
    assert summary["indexed"] == 3

    retrieval = RetrievalService(
        embedding_service=EmbeddingService(model_name="fake", model=KeywordEmbeddingModel()),
        chroma_manager=ChromaManager(tmp_path / "chroma", "retrieval_integration"),
        logger=test_logger,
    )
    response = retrieval.search_with_response("python", top_k=3)

    assert len(response.results) >= 1
    assert any("python" in result.text.lower() for result in response.results)


def test_retrieval_service_integration_russian_query_finds_ml_text(tmp_path: Path, sqlite_manager, test_logger):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "ml.txt").write_text(
        "Machine learning is a field of artificial intelligence. Neural networks are used for deep learning.",
        encoding="utf-8",
    )
    (docs_dir / "other.txt").write_text("Project management and economics.", encoding="utf-8")

    indexing = _build_indexing_service(tmp_path, sqlite_manager, test_logger)
    summary = indexing.index_directories([docs_dir])
    assert summary["indexed"] == 2

    retrieval = RetrievalService(
        embedding_service=EmbeddingService(model_name="fake", model=KeywordEmbeddingModel()),
        chroma_manager=ChromaManager(tmp_path / "chroma", "retrieval_integration"),
        logger=test_logger,
    )
    response = retrieval.search_with_response("искусственный интеллект", top_k=5)

    assert len(response.results) >= 1
    assert any("artificial intelligence" in result.text.lower() for result in response.results)
