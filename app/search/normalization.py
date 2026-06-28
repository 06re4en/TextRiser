"""Text normalization helpers for metadata and exact-match search."""

from __future__ import annotations

import re

_SPACES_RE = re.compile(r"\s+")
_SURNAME_INITIALS_RE = re.compile(
    r"(?<![\w-])([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё-]{1,48})\s+(?:[A-ZА-ЯЁ]\.\s*){1,2}",
)
_FULL_NAME_RE = re.compile(
    r"(?<![\w-])([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё-]{1,48})\s+"
    r"([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё-]{1,48})\s+"
    r"([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё-]{1,48})(?![\w-])",
)

STOP_WORDS = {
    "a",
    "an",
    "and",
    "by",
    "doc",
    "document",
    "file",
    "find",
    "in",
    "of",
    "on",
    "or",
    "show",
    "the",
    "to",
    "автор",
    "автора",
    "авторам",
    "авторами",
    "авторов",
    "авторы",
    "где",
    "документ",
    "документа",
    "документы",
    "есть",
    "как",
    "какая",
    "какие",
    "какой",
    "кто",
    "найди",
    "найден",
    "найдено",
    "написал",
    "написана",
    "открой",
    "покажи",
    "по",
    "про",
    "статья",
    "статьи",
    "файл",
    "файла",
    "файлы",
    "что",
}

_NAME_STOP_WORDS = STOP_WORDS | {
    "email",
    "keywords",
    "аннотация",
    "город",
    "кафедра",
    "ключевые",
    "слова",
    "удк",
}


def normalize_text(text: str) -> str:
    """Normalize text for matching without breaking Cyrillic."""
    if not text:
        return ""

    lowered = text.lower().replace("ё", "е")
    chars = [char if char.isalnum() else " " for char in lowered]
    return _SPACES_RE.sub(" ", "".join(chars)).strip()


def tokenize_normalized(text: str, *, min_len: int = 2, drop_stop_words: bool = True) -> list[str]:
    """Return normalized unique query tokens in input order."""
    tokens: list[str] = []
    seen: set[str] = set()
    for token in normalize_text(text).split():
        if len(token) < min_len:
            continue
        if drop_stop_words and token in STOP_WORDS:
            continue
        if token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def extract_person_surnames(text: str) -> list[str]:
    """Extract normalized surnames from names with initials or full names."""
    if not text:
        return []

    surnames: list[str] = []
    seen: set[str] = set()

    def add(raw_surname: str) -> None:
        normalized = normalize_text(raw_surname)
        if len(normalized) < 3:
            return
        if normalized in _NAME_STOP_WORDS:
            return
        if normalized in seen:
            return
        seen.add(normalized)
        surnames.append(normalized)

    for match in _SURNAME_INITIALS_RE.finditer(text):
        add(match.group(1))

    for match in _FULL_NAME_RE.finditer(text):
        add(match.group(1))

    return surnames

