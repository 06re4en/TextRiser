from __future__ import annotations

from pathlib import Path
import logging
import shutil
import uuid

import pytest

from app.db.sqlite_manager import SQLiteManager


class FakeEmbeddingModel:
    def encode(self, payload):
        if isinstance(payload, str):
            return [float(len(payload)), 1.0, 0.5]
        return [[float(len(text)), 1.0, 0.5] for text in payload]


@pytest.fixture
def tmp_path() -> Path:
    base_dir = Path.cwd() / ".tmp_test_runs" / "rag_indexer_tests"
    base_dir.mkdir(parents=True, exist_ok=True)
    case_dir = base_dir / f"case_{uuid.uuid4().hex}"
    case_dir.mkdir(parents=True, exist_ok=False)
    try:
        yield case_dir
    finally:
        shutil.rmtree(case_dir, ignore_errors=True)


@pytest.fixture
def schema_path() -> Path:
    return Path(__file__).resolve().parents[1] / "app" / "db" / "schema.sql"


@pytest.fixture
def sqlite_manager(tmp_path: Path, schema_path: Path) -> SQLiteManager:
    manager = SQLiteManager(tmp_path / "app.db", schema_path)
    manager.init_schema()
    return manager


@pytest.fixture
def test_logger() -> logging.Logger:
    logger = logging.getLogger("tests.indexer")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    return logger
