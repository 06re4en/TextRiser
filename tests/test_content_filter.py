from __future__ import annotations

from pathlib import Path

from app.indexing.content_filter import ContentFilter


def _filter() -> ContentFilter:
    return ContentFilter(
        include_file_names=("README.txt",),
        include_file_globs=("notes*.txt",),
        min_text_length_for_index=200,
        min_alpha_ratio=0.40,
        max_line_length=500,
        max_long_line_ratio=0.30,
        max_log_line_ratio=0.30,
        max_path_token_ratio=0.20,
        max_repeated_line_ratio=0.50,
        min_natural_language_ratio=0.25,
        max_entropy_score=4.8,
        noise_score_threshold=4,
        min_non_empty_chars_hard=30,
        max_non_printable_ratio=0.10,
        max_replacement_char_ratio=0.03,
    )


def test_content_filter_empty_text_is_hard_skip():
    result = _filter().evaluate(Path("empty.txt"), "   \n\t\r  ")
    assert result.should_skip is True
    assert result.skip_reason == "empty_text"


def test_content_filter_garbled_text_is_hard_skip():
    bad = "\x01\x02\x03" * 100 + "a"
    result = _filter().evaluate(Path("garbled.txt"), bad)
    assert result.should_skip is True
    assert result.skip_reason == "garbled_text"


def test_content_filter_noise_text_by_soft_score():
    lines = [f"2026-01-01 12:00:0{i} INFO build step failed at C:\\proj\\build\\x64\\file{i}.obj -DDEBUG" for i in range(60)]
    text = "\n".join(lines)
    result = _filter().evaluate(Path("msbuild.txt"), text)
    assert result.should_skip is True
    assert result.skip_reason == "noise_text"
    assert result.noise_score >= 4


def test_content_filter_include_rule_weakens_soft_skip():
    noisy_short = "\n".join([f"2026-01-01 INFO path C:\\x\\y\\z\\a{i}.obj" for i in range(8)])
    result = _filter().evaluate(Path("README.txt"), noisy_short)
    assert result.include_reason == "explicit_include_name"
    assert result.should_skip is False
