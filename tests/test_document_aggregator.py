from __future__ import annotations

from app.document_aggregator import DocumentAggregator, chunk_relevance, default_document_score
from app.models import SearchResult


class StubSQLiteManager:
    def __init__(self, rows: dict[int, dict[str, object] | None]):
        self.rows = rows

    def get_document_by_id(self, document_id: int) -> dict[str, object] | None:
        return self.rows.get(document_id)


def _chunk(
    *,
    chunk_id: str,
    document_id: str,
    score: float,
    file_name: str = "fallback.txt",
    file_path: str = "C:/tmp/fallback.txt",
    extension: str = ".txt",
    text: str = "sample fragment",
    chunk_index: int = 0,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_id=document_id,
        file_path=file_path,
        file_name=file_name,
        extension=extension,
        chunk_index=chunk_index,
        text=text,
        score=score,
    )


def test_document_aggregator_groups_chunks_and_selects_best_chunk(test_logger):
    sqlite = StubSQLiteManager(
        {
            1: {"file_path": "C:/docs/a.txt", "file_name": "a.txt", "extension": ".txt"},
            2: {"file_path": "C:/docs/b.txt", "file_name": "b.txt", "extension": ".txt"},
        }
    )
    aggregator = DocumentAggregator(sqlite_manager=sqlite, logger=test_logger)
    chunk_results = [
        _chunk(chunk_id="a1", document_id="1", score=0.20, chunk_index=0),
        _chunk(chunk_id="a2", document_id="1", score=0.80, chunk_index=1),
        _chunk(chunk_id="b1", document_id="2", score=0.60, chunk_index=0),
    ]

    documents = aggregator.aggregate(chunk_results, top_n_docs=10)

    assert len(documents) == 2
    assert documents[0].document_id == 1
    assert documents[0].best_chunk.chunk_id == "a1"
    assert [chunk.chunk_id for chunk in documents[0].matched_chunks] == ["a1", "a2"]
    assert documents[1].document_id == 2


def test_document_aggregator_empty_input_returns_empty_list(test_logger):
    aggregator = DocumentAggregator(sqlite_manager=StubSQLiteManager({}), logger=test_logger)
    assert aggregator.aggregate([], top_n_docs=10) == []


def test_document_aggregator_applies_top_n_docs_limit(test_logger):
    sqlite = StubSQLiteManager(
        {
            1: {"file_path": "C:/docs/a.txt", "file_name": "a.txt", "extension": ".txt"},
            2: {"file_path": "C:/docs/b.txt", "file_name": "b.txt", "extension": ".txt"},
            3: {"file_path": "C:/docs/c.txt", "file_name": "c.txt", "extension": ".txt"},
        }
    )
    aggregator = DocumentAggregator(sqlite_manager=sqlite, logger=test_logger)
    chunk_results = [
        _chunk(chunk_id="a1", document_id="1", score=0.20),
        _chunk(chunk_id="b1", document_id="2", score=0.50),
        _chunk(chunk_id="c1", document_id="3", score=0.90),
    ]

    documents = aggregator.aggregate(chunk_results, top_n_docs=2)

    assert len(documents) == 2
    assert [item.document_id for item in documents] == [1, 2]


def test_document_aggregator_missing_metadata_uses_chunk_fallback(test_logger):
    aggregator = DocumentAggregator(sqlite_manager=StubSQLiteManager({1: None}), logger=test_logger)
    chunk = _chunk(
        chunk_id="a1",
        document_id="1",
        score=0.42,
        file_name="from_chunk.txt",
        file_path="C:/tmp/from_chunk.txt",
        extension=".txt",
    )

    documents = aggregator.aggregate([chunk], top_n_docs=10)

    assert len(documents) == 1
    assert documents[0].file_name == "from_chunk.txt"
    assert documents[0].file_path == "C:/tmp/from_chunk.txt"


def test_default_document_score_formula_is_stable():
    chunks = [
        _chunk(chunk_id="a1", document_id="1", score=0.5),
        _chunk(chunk_id="a2", document_id="1", score=0.9),
        _chunk(chunk_id="a3", document_id="1", score=0.7),
    ]

    rel = [chunk_relevance(item.score) for item in chunks]
    top_3 = sorted(rel, reverse=True)[:3]
    expected = 0.75 * max(rel) + 0.20 * (sum(top_3) / len(top_3)) + 0.05 * (min(len(rel), 3) / 3)
    assert default_document_score(chunks) == expected


def test_default_document_score_prioritizes_best_chunk_over_many_weak_matches():
    strong_single = [_chunk(chunk_id="s1", document_id="1", score=7.0)]
    weak_many = [_chunk(chunk_id=f"w{i}", document_id="2", score=14.0) for i in range(8)]

    assert default_document_score(strong_single) > default_document_score(weak_many)
