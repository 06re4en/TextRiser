from __future__ import annotations

import logging
from pathlib import Path

from scripts import run_indexing


class FakeSettings:
    def __init__(self, tmp_path: Path):
        self.log_dir = tmp_path / "logs"
        self.sqlite_db_path = tmp_path / "app.db"
        self.chroma_persist_dir = tmp_path / "chroma"
        self.supported_extensions = (".txt", ".pdf", ".docx")
        self.chunk_size = 1000
        self.chunk_overlap = 200
        self.embedding_model_name = "fake-model"
        self.index_excluded_dirs = ()
        self.index_excluded_file_names = ()
        self.index_excluded_file_globs = ()
        self.txt_max_file_size_mb = 25
        self.index_include_file_names = ()
        self.index_include_file_globs = ()
        self.min_text_length_for_index = 200
        self.min_alpha_ratio = 0.4
        self.max_line_length = 500
        self.max_long_line_ratio = 0.3
        self.max_log_line_ratio = 0.3
        self.max_path_token_ratio = 0.2
        self.max_repeated_line_ratio = 0.5
        self.min_natural_language_ratio = 0.25
        self.max_entropy_score = 4.8
        self.noise_score_threshold = 4
        self.min_non_empty_chars_hard = 30
        self.max_non_printable_ratio = 0.1
        self.max_replacement_char_ratio = 0.03


class FakeSQLiteManager:
    def __init__(self, db_path, schema_path):
        _ = db_path
        _ = schema_path

    def init_schema(self):
        return None


class FakeFileScanner:
    def __init__(
        self,
        supported_extensions,
        logger=None,
        scan_progress_every=1000,
        excluded_dir_patterns=(),
        excluded_file_names=(),
        excluded_file_globs=(),
        txt_max_file_size_bytes=26214400,
    ):
        _ = supported_extensions
        _ = logger
        _ = scan_progress_every
        _ = excluded_dir_patterns
        _ = excluded_file_names
        _ = excluded_file_globs
        _ = txt_max_file_size_bytes


class FakeParserFactory:
    pass


class FakeTextCleaner:
    pass


class FakeTextChunker:
    def __init__(self, chunk_size: int, chunk_overlap: int):
        _ = chunk_size
        _ = chunk_overlap


class FakeEmbeddingService:
    def __init__(self, model_name: str):
        _ = model_name


class FakeChromaManager:
    def __init__(self, persist_dir):
        _ = persist_dir


class FakeIndexingService:
    last_instance: "FakeIndexingService | None" = None

    def __init__(self, **kwargs):
        _ = kwargs
        self.clear_called = False
        self.index_calls: list[tuple[list[Path], bool, int]] = []
        FakeIndexingService.last_instance = self

    def clear_index(self) -> None:
        self.clear_called = True

    def index_directories(self, roots: list[Path], force_reindex: bool = False, progress_every: int = 25):
        self.index_calls.append((roots, force_reindex, progress_every))
        return {"found": 10, "indexed": 7, "skipped": 2, "errors": 1}


def _patch_common(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(run_indexing, "get_settings", lambda: FakeSettings(tmp_path))
    monkeypatch.setattr(run_indexing, "setup_logging", lambda *_args, **_kwargs: logging.getLogger("tests.run_indexing"))
    monkeypatch.setattr(run_indexing, "SQLiteManager", FakeSQLiteManager)
    monkeypatch.setattr(run_indexing, "FileScanner", FakeFileScanner)
    monkeypatch.setattr(run_indexing, "ParserFactory", FakeParserFactory)
    monkeypatch.setattr(run_indexing, "TextCleaner", FakeTextCleaner)
    monkeypatch.setattr(run_indexing, "TextChunker", FakeTextChunker)
    monkeypatch.setattr(run_indexing, "EmbeddingService", FakeEmbeddingService)
    monkeypatch.setattr(run_indexing, "ChromaManager", FakeChromaManager)
    monkeypatch.setattr(run_indexing, "IndexingService", FakeIndexingService)


def test_run_indexing_cli_clear_index_and_progress(monkeypatch, tmp_path: Path):
    _patch_common(monkeypatch, tmp_path)
    target_dir = tmp_path / "docs"
    target_dir.mkdir()

    code = run_indexing.main([str(target_dir), "--clear-index", "--progress-every", "5", "--force-reindex"])

    instance = FakeIndexingService.last_instance
    assert code == 0
    assert instance is not None
    assert instance.clear_called is True
    assert len(instance.index_calls) == 1
    roots, force_reindex, progress_every = instance.index_calls[0]
    assert roots == [target_dir.resolve()]
    assert force_reindex is True
    assert progress_every == 5


def test_run_indexing_cli_no_paths_and_no_default_returns_input_error(monkeypatch, tmp_path: Path):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(run_indexing, "DEFAULT_REAL_ROOT", tmp_path / "missing_dir")

    code = run_indexing.main([])

    assert code == 2
