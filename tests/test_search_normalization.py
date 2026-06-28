from __future__ import annotations

from app.search.normalization import extract_person_surnames, normalize_text


def test_normalize_text_keeps_cyrillic_and_replaces_yo():
    assert normalize_text("  Ёлка,   NLP!  ") == "елка nlp"


def test_extract_person_surnames_from_initials():
    assert extract_person_surnames("Хаунов Д.И.") == ["хаунов"]
    assert extract_person_surnames("Лазебная Л.А.") == ["лазебная"]


def test_extract_person_surnames_from_multiple_authors():
    assert extract_person_surnames("Хаунов Д.И. и Лазебная Л.А.") == ["хаунов", "лазебная"]

