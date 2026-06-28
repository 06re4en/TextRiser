"""Document metadata extraction for hybrid search indexing."""

from __future__ import annotations

from pathlib import Path
import re

from app.models import DocumentMetadata
from app.search.normalization import extract_person_surnames, normalize_text

FIRST_PAGE_LIMIT = 5000
SUMMARY_LIMIT = 900

_SPACES_RE = re.compile(r"\s+")
_KEYWORDS_RE = re.compile(r"(?im)^\s*(?:ключевые\s+слова|keywords)\s*[:：]\s*(.+?)\s*$")
_AUTHOR_INITIALS_RE = re.compile(
    r"(?<![\w-])([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё-]{1,48}\s+(?:[A-ZА-ЯЁ]\.\s*){1,2})(?![\w-])",
)
_FULL_NAME_RE = re.compile(
    r"(?<![\w-])([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё-]{1,48}\s+"
    r"[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё-]{1,48}\s+"
    r"[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё-]{1,48})(?![\w-])",
)

_TITLE_SKIP_PREFIXES = (
    "doi",
    "e-mail",
    "email",
    "issn",
    "isbn",
    "tel",
    "www",
    "г.",
    "город",
    "кафедра",
    "министерство",
    "университет",
    "удк",
    "фгбоу",
)
_TITLE_SKIP_CONTAINS = ("@", "http://", "https://")


def extract_document_metadata(
    *,
    document_id: int,
    file_name: str,
    cleaned_text: str,
) -> DocumentMetadata:
    """Extract document-level metadata from cleaned text."""
    first_page_text = (cleaned_text or "")[:FIRST_PAGE_LIMIT]
    title = extract_title(first_page_text, file_name)
    authors = extract_authors(first_page_text)
    keywords = extract_keywords(first_page_text)
    summary = _build_summary(cleaned_text)

    return DocumentMetadata(
        document_id=document_id,
        title=title,
        authors=authors,
        keywords=keywords,
        summary=summary,
        first_page_text=first_page_text,
        normalized_file_name=normalize_text(file_name),
        normalized_authors=normalize_text(authors or ""),
        normalized_title=normalize_text(title or ""),
    )


def extract_title(first_page_text: str, file_name: str) -> str:
    """Extract a probable title from the first page text."""
    fallback = Path(file_name).stem or file_name
    best_candidate: str | None = None

    for raw_line in (first_page_text or "").splitlines():
        line = _SPACES_RE.sub(" ", raw_line.strip())
        if not _is_title_candidate(line):
            continue

        if _uppercase_ratio(line) >= 0.55:
            return line
        if best_candidate is None:
            best_candidate = line

    return best_candidate or fallback


def extract_authors(first_page_text: str) -> str | None:
    """Extract author mentions from the first page text."""
    matches: list[str] = []
    seen: set[str] = set()

    def add(raw_author: str) -> None:
        author = _SPACES_RE.sub(" ", raw_author.strip(" ,.;"))
        if "." not in author and _uppercase_ratio(author) > 0.75:
            return
        surname_key = extract_person_surnames(author)
        key = surname_key[0] if surname_key else normalize_text(author)
        if not author or not key or key in seen:
            return
        seen.add(key)
        matches.append(author)

    for match in _AUTHOR_INITIALS_RE.finditer(first_page_text or ""):
        add(match.group(1))
    for match in _FULL_NAME_RE.finditer(first_page_text or ""):
        add(match.group(1))

    return "; ".join(matches) if matches else None


def extract_keywords(first_page_text: str) -> str | None:
    """Extract keyword line from Russian or English markers."""
    match = _KEYWORDS_RE.search(first_page_text or "")
    if not match:
        return None
    value = _SPACES_RE.sub(" ", match.group(1).strip(" .;"))
    return value or None


def _build_summary(cleaned_text: str) -> str | None:
    normalized = _SPACES_RE.sub(" ", (cleaned_text or "").strip())
    if not normalized:
        return None
    if len(normalized) <= SUMMARY_LIMIT:
        return normalized
    return normalized[:SUMMARY_LIMIT].rsplit(" ", 1)[0] + "..."


def _is_title_candidate(line: str) -> bool:
    if not 15 <= len(line) <= 250:
        return False
    if sum(char.isalpha() for char in line) < 6:
        return False

    normalized = normalize_text(line)
    if any(line.lower().startswith(prefix) for prefix in _TITLE_SKIP_PREFIXES):
        return False
    if any(normalized.startswith(normalize_text(prefix)) for prefix in _TITLE_SKIP_PREFIXES):
        return False
    return not any(marker in line.lower() for marker in _TITLE_SKIP_CONTAINS)


def _uppercase_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    uppercase = sum(1 for char in letters if char.upper() == char and char.lower() != char)
    return uppercase / len(letters)
