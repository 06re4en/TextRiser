from __future__ import annotations

import json
import logging
from pathlib import Path

from app.models import DocumentResult, DocumentSearchResponse, SearchResult
from scripts import search as search_cli


class FakeSettings:
    def __init__(self, tmp_path: Path):
        self.log_dir = tmp_path / "logs"
        self.embedding_model_name = "fake-model"
        self.chroma_persist_dir = tmp_path / "chroma"
        self.sqlite_db_path = tmp_path / "app.db"


class FakeRetrievalService:
    def __init__(self, *args, **kwargs):
        _ = args
        _ = kwargs


class FakeSQLiteManager:
    def __init__(self, db_path, schema_path):
        _ = db_path
        _ = schema_path

    def get_document_by_id(self, document_id: int):
        _ = document_id
        return None


class FakeDocumentAggregator:
    def __init__(self, sqlite_manager, logger):
        _ = sqlite_manager
        _ = logger


class FakeDocumentSearchService:
    def __init__(self, retrieval_service, aggregator, logger):
        _ = retrieval_service
        _ = aggregator
        _ = logger

    def search(self, query: str, top_k_chunks: int = 50, top_n_docs: int = 10) -> DocumentSearchResponse:
        _ = top_k_chunks
        _ = top_n_docs
        best_chunk = SearchResult(
            chunk_id="42",
            document_id="9",
            file_path="C:/tmp/demo.txt",
            file_name="demo.txt",
            extension=".txt",
            chunk_index=2,
            text="This is a demo search hit.",
            score=0.88,
        )
        document = DocumentResult(
            document_id=9,
            file_path="C:/tmp/demo.txt",
            file_name="demo.txt",
            extension=".txt",
            score=0.91,
            matched_chunks=[best_chunk],
            best_chunk=best_chunk,
        )
        return DocumentSearchResponse(
            query=query,
            documents=[document],
            total_documents=1,
            total_chunks=1,
            time_ms=12.5,
        )


class ValueErrorDocumentSearchService(FakeDocumentSearchService):
    def search(self, query: str, top_k_chunks: int = 50, top_n_docs: int = 10) -> DocumentSearchResponse:
        _ = query
        _ = top_k_chunks
        _ = top_n_docs
        raise ValueError("bad input")


def _patch_common(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(search_cli, "get_settings", lambda: FakeSettings(tmp_path))
    monkeypatch.setattr(search_cli, "setup_logging", lambda *_args, **_kwargs: logging.getLogger("tests.search_cli"))
    monkeypatch.setattr(search_cli, "EmbeddingService", lambda _model_name: object())
    monkeypatch.setattr(search_cli, "ChromaManager", lambda _persist_dir: object())
    monkeypatch.setattr(search_cli, "RetrievalService", FakeRetrievalService)
    monkeypatch.setattr(search_cli, "SQLiteManager", FakeSQLiteManager)
    monkeypatch.setattr(search_cli, "DocumentAggregator", FakeDocumentAggregator)


def test_search_cli_text_output_success(monkeypatch, tmp_path: Path, capsys):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(search_cli, "DocumentSearchService", FakeDocumentSearchService)

    code = search_cli.main(["python", "--top-k", "3"])
    out = capsys.readouterr().out

    assert code == 0
    assert "Query: python" in out
    assert "Found documents: 1" in out
    assert "demo.txt" in out


def test_search_cli_json_output(monkeypatch, tmp_path: Path, capsys):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(search_cli, "DocumentSearchService", FakeDocumentSearchService)

    code = search_cli.main(["sqlite", "--top-k", "2", "--json"])
    out = capsys.readouterr().out
    payload = json.loads(out)

    assert code == 0
    assert payload["query"] == "sqlite"
    assert payload["total_documents"] == 1
    assert payload["documents"][0]["best_chunk"]["chunk_id"] == "42"


def test_search_cli_returns_input_error_code(monkeypatch, tmp_path: Path):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(search_cli, "DocumentSearchService", ValueErrorDocumentSearchService)

    code = search_cli.main(["", "--top-k", "0"])
    assert code == 2
