from __future__ import annotations

from app.preprocessing.cleaner import TextCleaner


def test_cleaner_removes_extra_spaces():
    cleaner = TextCleaner()
    assert cleaner.clean("a   b\t\t c") == "a b c"


def test_cleaner_removes_extra_newlines():
    cleaner = TextCleaner()
    assert cleaner.clean("a\n\n\n\n b") == "a\n\nb"


def test_cleaner_keeps_normal_text():
    cleaner = TextCleaner()
    text = "Normal text\nwith two lines."
    assert cleaner.clean(text) == text
