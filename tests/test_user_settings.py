from __future__ import annotations

from app.ui.user_settings import IndexRoot, UserFilters, UserSettings, UserSettingsStore, WindowState


def test_user_settings_load_save_roundtrip(tmp_path):
    settings_path = tmp_path / "user_settings.json"
    store = UserSettingsStore(settings_path)
    store.settings = UserSettings(
        index_roots=[IndexRoot(path=str(tmp_path / "docs"), enabled=False)],
        theme="light",
        developer_mode=True,
        accent_color="#16a34a",
        text_scale=1.2,
        rag_top_n_docs=5,
        rag_top_k_chunks=25,
        rag_max_context_chunks=10,
        rag_max_context_chars=18000,
        filters=UserFilters(
            excluded_dirs=["node_modules"],
            excluded_globs=["*.log"],
            excluded_path_keywords=["cache"],
            excluded_file_name_keywords=["debug"],
        ),
        window=WindowState(width=1366, height=768),
    )

    store.save()
    loaded = UserSettingsStore(settings_path)

    assert loaded.settings.index_roots[0].path == str(tmp_path / "docs")
    assert loaded.settings.index_roots[0].enabled is False
    assert loaded.settings.developer_mode is True
    assert loaded.settings.accent_color == "#16a34a"
    assert loaded.settings.text_scale == 1.2
    assert loaded.settings.rag_top_n_docs == 5
    assert loaded.settings.rag_top_k_chunks == 25
    assert loaded.settings.rag_max_context_chunks == 10
    assert loaded.settings.rag_max_context_chars == 18000
    assert loaded.settings.filters.excluded_globs == ["*.log"]
    assert loaded.settings.filters.excluded_path_keywords == ["cache"]
    assert loaded.settings.window.width == 1366


def test_user_settings_invalid_json_returns_defaults(tmp_path):
    settings_path = tmp_path / "user_settings.json"
    settings_path.write_text("{broken", encoding="utf-8")

    store = UserSettingsStore(settings_path)

    assert store.settings.theme == "dark"
    assert store.settings.index_roots == []
    assert store.settings.developer_mode is False
    assert store.settings.accent_color == "#9b5cff"


def test_user_settings_invalid_accent_color_uses_default(tmp_path):
    settings_path = tmp_path / "user_settings.json"
    settings_path.write_text('{"accent_color": "blue"}', encoding="utf-8")

    store = UserSettingsStore(settings_path)

    assert store.settings.accent_color == "#9b5cff"
