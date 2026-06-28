from __future__ import annotations

from app.search.metadata_extractor import extract_document_metadata


def test_extract_document_metadata_from_article_header():
    text = """
УДК 004.89
ИНТЕЛЛЕКТУАЛЬНЫЙ ПОДХОД К ЛОКАЛЬНОМУ ПОИСКУ ТЕКСТОВЫХ ДОКУМЕНТОВ
Хаунов Д.И., Лазебная Л.А.
Ключевые слова: NLP, семантический поиск

В статье рассматривается семантическая обработка и каталогизация текстовых файлов.
"""

    metadata = extract_document_metadata(
        document_id=1,
        file_name="article.docx",
        cleaned_text=text,
    )

    assert metadata.title == "ИНТЕЛЛЕКТУАЛЬНЫЙ ПОДХОД К ЛОКАЛЬНОМУ ПОИСКУ ТЕКСТОВЫХ ДОКУМЕНТОВ"
    assert metadata.authors is not None
    assert "Хаунов Д.И" in metadata.authors
    assert "Лазебная Л.А" in metadata.authors
    assert metadata.keywords == "NLP, семантический поиск"
    assert metadata.first_page_text is not None
    assert metadata.normalized_title is not None

