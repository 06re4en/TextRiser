from __future__ import annotations

from app.search.fts_search_service import FtsSearchService
from app.search.metadata_extractor import extract_document_metadata


def test_fts_search_finds_document_by_author_surnames(sqlite_manager, test_logger):
    text = """
ИНТЕЛЛЕКТУАЛЬНЫЙ ПОДХОД К ЛОКАЛЬНОМУ ПОИСКУ ТЕКСТОВЫХ ДОКУМЕНТОВ
Хаунов Д.И., Лазебная Л.А.
Ключевые слова: NLP, семантический поиск
"""
    document_id = sqlite_manager.upsert_document(
        file_path="C:/docs/article.docx",
        file_name="article.docx",
        extension=".docx",
        file_size=100,
        modified_at=1.0,
        content_hash="hash",
        parse_status="success",
        parser_name="DocxParser",
        text_length=len(text),
        chunks_count=1,
        error_message=None,
    )
    metadata = extract_document_metadata(document_id=document_id, file_name="article.docx", cleaned_text=text)
    sqlite_manager.upsert_document_metadata(metadata)
    sqlite_manager.upsert_documents_fts(
        document_id=document_id,
        file_name="article.docx",
        file_path="C:/docs/article.docx",
        metadata=metadata,
        full_text=text,
    )

    hits = FtsSearchService(sqlite_manager=sqlite_manager, logger=test_logger).search("Хаунов Лазебная", top_k=5)

    assert hits
    assert hits[0].document_id == document_id
    assert "authors" in hits[0].matched_fields

