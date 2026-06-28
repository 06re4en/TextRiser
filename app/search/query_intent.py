"""Rule-based query intent detection for hybrid search routing."""

from __future__ import annotations

from enum import Enum
import re

from app.search.normalization import extract_person_surnames, normalize_text, tokenize_normalized


class QueryIntent(str, Enum):
    SEMANTIC_SEARCH = "semantic_search"
    SPECIFIC_FILE_LOOKUP = "specific_file_lookup"
    FILENAME_LOOKUP = "filename_lookup"
    AUTHOR_LOOKUP = "author_lookup"
    QA_OVER_DOCUMENTS = "qa_over_documents"


_FILENAME_RE = re.compile(r"\b[\wА-Яа-яЁё -]+\.(?:txt|pdf|docx)\b", re.IGNORECASE)

_QA_PATTERNS = (
    "что говорится",
    "объясни",
    "кратко расскажи",
    "какие выводы",
    "каковы выводы",
    "почему",
    "зачем",
)
_SEMANTIC_PATTERNS = (
    "что у меня есть про",
    "найди информацию про",
    "документы по теме",
    "что есть по теме",
    "материалы по теме",
)
_FILE_WORDS = (
    "файл",
    "файла",
    "файлы",
    "документ",
    "документа",
    "документы",
    "найди файл",
    "открой файл",
    "как называется файл",
)
_AUTHOR_WORDS = ("автор", "авторы", "автора", "авторов", "написал", "написана", "написали")
_SPECIFIC_WORDS = ("найди", "покажи", "где", "статья", "статьи", "документ", "файл", "название")
_TITLE_WORDS = ("название", "заголовок", "тема", "называется")


def detect_query_intent(query: str) -> QueryIntent:
    """Detect broad search intent from query text."""
    normalized = normalize_text(query)
    if not normalized:
        return QueryIntent.SEMANTIC_SEARCH

    if any(pattern in normalized for pattern in _QA_PATTERNS):
        return QueryIntent.QA_OVER_DOCUMENTS

    has_author_signal = _has_any(normalized, _AUTHOR_WORDS) or bool(extract_person_surnames(query))
    has_file_word = _has_any(normalized, _FILE_WORDS)
    has_specific_word = _has_any(normalized, _SPECIFIC_WORDS)
    has_title_signal = _has_any(normalized, _TITLE_WORDS) or _has_quoted_text(query)
    has_filename_signal = _has_filename_signal(query, normalized)

    if has_specific_word and (has_author_signal or has_title_signal or has_filename_signal):
        return QueryIntent.SPECIFIC_FILE_LOOKUP

    if has_filename_signal:
        return QueryIntent.FILENAME_LOOKUP

    if has_file_word and has_author_signal:
        return QueryIntent.SPECIFIC_FILE_LOOKUP

    if has_author_signal:
        return QueryIntent.AUTHOR_LOOKUP

    if any(pattern in normalized for pattern in _SEMANTIC_PATTERNS):
        return QueryIntent.SEMANTIC_SEARCH

    if has_file_word and len(tokenize_normalized(query, min_len=3)) >= 1:
        return QueryIntent.FILENAME_LOOKUP

    return QueryIntent.SEMANTIC_SEARCH


def _has_any(normalized_query: str, patterns: tuple[str, ...]) -> bool:
    return any(pattern in normalized_query for pattern in patterns)


def _has_quoted_text(query: str) -> bool:
    return bool(re.search(r"[\"'«»].{3,}[\"'«»]", query or ""))


def _has_filename_signal(query: str, normalized_query: str) -> bool:
    if _FILENAME_RE.search(query or ""):
        return True
    if "как называется файл" in normalized_query:
        return True
    if "открой файл" in normalized_query:
        return True
    if any(ext in normalized_query.split() for ext in ("pdf", "docx", "txt")):
        return True
    return False

