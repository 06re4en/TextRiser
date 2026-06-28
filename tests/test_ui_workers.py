from __future__ import annotations

import pytest

pytest.importorskip("PyQt6")

from app.ui.user_settings import UserSettings
from app.ui.workers import AskWorker, IndexingWorker


def test_indexing_worker_can_be_created_without_starting_ui(tmp_path):
    worker = IndexingWorker(
        [tmp_path / "docs"],
        force_reindex=True,
        clear_index=True,
        user_settings=UserSettings(),
        service_factory=lambda: object(),
    )

    assert worker.force_reindex is True
    assert worker.clear_index is True
    assert worker.roots == [tmp_path / "docs"]


def test_ask_worker_can_be_created_without_starting_ui():
    worker = AskWorker(
        "Что есть в документах?",
        top_n_docs=1,
        top_k_chunks=2,
        max_context_chunks=3,
        max_context_chars=4000,
        service_factory=lambda: object(),
    )

    assert worker.query == "Что есть в документах?"
    assert worker.top_n_docs == 1
    assert worker.max_context_chars == 4000

