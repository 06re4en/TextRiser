from __future__ import annotations

from app.models import DocumentResult, DocumentSearchResponse, FtsSearchHit, SearchResult
from app.search.fts_search_service import FtsSearchService
from app.search.hybrid_search_service import HybridSearchService
from app.search.metadata_extractor import extract_document_metadata
from app.search.metadata_search_service import MetadataSearchService
from app.search.query_intent import QueryIntent


ARTICLE_TEXT = """
УДК 004.89
ИНТЕЛЛЕКТУАЛЬНЫЙ ПОДХОД К ЛОКАЛЬНОМУ ПОИСКУ ТЕКСТОВЫХ ДОКУМЕНТОВ
Хаунов Д.И., Лазебная Л.А.
Ключевые слова: NLP, семантический поиск

В статье рассматривается семантическая обработка и каталогизация текстовых файлов.
"""


class StubDocumentSearchService:
    def __init__(self, documents: list[DocumentResult] | None = None):
        self.documents = documents or []
        self.calls: list[tuple[str, int, int]] = []

    def search(self, query: str, top_k_chunks: int = 30, top_n_docs: int = 5) -> DocumentSearchResponse:
        self.calls.append((query, top_k_chunks, top_n_docs))
        return DocumentSearchResponse(
            query=query,
            documents=self.documents[:top_n_docs],
            total_documents=len(self.documents[:top_n_docs]),
            total_chunks=sum(len(document.matched_chunks) for document in self.documents[:top_n_docs]),
            time_ms=1.0,
        )


def _seed_article(sqlite_manager) -> int:
    document_id = sqlite_manager.upsert_document(
        file_path="C:/docs/local_search_article.docx",
        file_name="local_search_article.docx",
        extension=".docx",
        file_size=100,
        modified_at=1.0,
        content_hash="hash",
        parse_status="success",
        parser_name="DocxParser",
        text_length=len(ARTICLE_TEXT),
        chunks_count=1,
        error_message=None,
    )
    metadata = extract_document_metadata(
        document_id=document_id,
        file_name="local_search_article.docx",
        cleaned_text=ARTICLE_TEXT,
    )
    sqlite_manager.upsert_document_metadata(metadata)
    sqlite_manager.upsert_documents_fts(
        document_id=document_id,
        file_name="local_search_article.docx",
        file_path="C:/docs/local_search_article.docx",
        metadata=metadata,
        full_text=ARTICLE_TEXT,
    )
    return document_id


def _vector_document(document_id: int) -> DocumentResult:
    best_chunk = SearchResult(
        chunk_id="101",
        document_id=str(document_id),
        file_path="C:/docs/local_search_article.docx",
        file_name="local_search_article.docx",
        extension=".docx",
        chunk_index=0,
        text=ARTICLE_TEXT,
        score=0.1,
    )
    return DocumentResult(
        document_id=document_id,
        file_path="C:/docs/local_search_article.docx",
        file_name="local_search_article.docx",
        extension=".docx",
        score=0.95,
        matched_chunks=[best_chunk],
        best_chunk=best_chunk,
    )


def _build_service(sqlite_manager, test_logger, vector_documents: list[DocumentResult] | None = None):
    return HybridSearchService(
        metadata_search_service=MetadataSearchService(sqlite_manager=sqlite_manager, logger=test_logger),
        fts_search_service=FtsSearchService(sqlite_manager=sqlite_manager, logger=test_logger),
        document_search_service=StubDocumentSearchService(vector_documents),
        sqlite_manager=sqlite_manager,
        logger=test_logger,
    )


def test_hybrid_search_finds_specific_file_by_authors(sqlite_manager, test_logger):
    document_id = _seed_article(sqlite_manager)
    service = _build_service(sqlite_manager, test_logger)

    response = service.search("найди файл статьи, где авторы Хаунов Д.А. и Лазебная Л.А.", top_k_docs=3)

    assert response.intent == QueryIntent.SPECIFIC_FILE_LOOKUP.value
    assert response.documents
    assert response.documents[0].document_id == document_id
    assert "автор" in response.documents[0].matched_reason


def test_hybrid_search_finds_document_by_title(sqlite_manager, test_logger):
    document_id = _seed_article(sqlite_manager)
    service = _build_service(sqlite_manager, test_logger)

    response = service.search("интеллектуальный подход к локальному поиску", top_k_docs=3)

    assert response.documents
    assert response.documents[0].document_id == document_id


def test_hybrid_search_finds_document_by_semantic_phrase(sqlite_manager, test_logger):
    document_id = _seed_article(sqlite_manager)
    service = _build_service(sqlite_manager, test_logger, [_vector_document(document_id)])

    response = service.search("семантическая обработка и каталогизация текстовых файлов", top_k_docs=3)

    assert response.documents
    assert response.documents[0].document_id == document_id
    assert response.documents[0].vector_score > 0


def test_hybrid_search_uses_wide_candidate_pool_and_fts_snippet(test_logger):
    class StubMetadataSearchService:
        def __init__(self):
            self.top_k_values: list[int] = []

        def search(self, query: str, top_k: int = 20):
            _ = query
            self.top_k_values.append(top_k)
            return []

    class StubFtsSearchService:
        def __init__(self):
            self.top_k_values: list[int] = []

        def search(self, query: str, top_k: int = 30):
            _ = query
            self.top_k_values.append(top_k)
            return [
                FtsSearchHit(
                    document_id=10,
                    file_path="C:/docs/target.docx",
                    file_name="target.docx",
                    extension=".docx",
                    score=0.9,
                    matched_fields=["full_text"],
                    snippet="exact snippet from fts",
                )
            ]

    class StubSQLiteManager:
        def get_document_by_id(self, document_id: int):
            _ = document_id
            return None

    metadata = StubMetadataSearchService()
    fts = StubFtsSearchService()
    vector = StubDocumentSearchService([])
    service = HybridSearchService(
        metadata_search_service=metadata,
        fts_search_service=fts,
        document_search_service=vector,
        sqlite_manager=StubSQLiteManager(),
        logger=test_logger,
    )

    response = service.search("find file target.docx", top_k_docs=3, top_k_chunks=25)

    assert metadata.top_k_values == [80]
    assert fts.top_k_values == [50]
    assert vector.calls == [("find file target.docx", 25, 20)]
    assert response.documents[0].document_id == 10
    assert response.documents[0].best_chunk is not None
    assert response.documents[0].best_chunk.text == "exact snippet from fts"
