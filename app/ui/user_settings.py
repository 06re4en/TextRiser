"""Persistent user settings for the desktop UI."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

DEFAULT_USER_SETTINGS_PATH = Path("data/user_settings.json")
SUPPORTED_THEMES = {"light", "dark"}
DEFAULT_WINDOW_WIDTH = 1200
DEFAULT_WINDOW_HEIGHT = 760
DEFAULT_ACCENT_COLOR = "#9b5cff"
MIN_TEXT_SCALE = 0.85
MAX_TEXT_SCALE = 1.35
TEXT_SCALE_STEP = 0.05
DEFAULT_RAG_TOP_N_DOCS = 3
DEFAULT_RAG_TOP_K_CHUNKS = 20
DEFAULT_RAG_MAX_CONTEXT_CHUNKS = 8
DEFAULT_RAG_MAX_CONTEXT_CHARS = 12000
HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _clean_text_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item).strip()
        if not text or text in seen:
            continue
        cleaned.append(text)
        seen.add(text)
    return cleaned


def _clean_hex_color(value: object) -> str:
    text = str(value or "").strip()
    if HEX_COLOR_RE.fullmatch(text):
        return text.lower()
    return DEFAULT_ACCENT_COLOR


def _clean_text_scale(value: object) -> float:
    try:
        scale = float(value)
    except (TypeError, ValueError):
        scale = 1.0
    return round(min(MAX_TEXT_SCALE, max(MIN_TEXT_SCALE, scale)), 2)


def _clean_positive_int(value: object, default: int, *, minimum: int = 1, maximum: int = 100000) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return min(max(parsed, minimum), maximum)


@dataclass(slots=True)
class IndexRoot:
    """A user-selected indexing root."""

    path: str
    enabled: bool = True

    @classmethod
    def from_raw(cls, raw: object) -> "IndexRoot | None":
        if isinstance(raw, str):
            path = raw.strip()
            return cls(path=path, enabled=True) if path else None
        if not isinstance(raw, dict):
            return None

        path = str(raw.get("path", "")).strip()
        if not path:
            return None
        return cls(path=path, enabled=bool(raw.get("enabled", True)))

    def to_dict(self) -> dict[str, object]:
        return {"path": self.path, "enabled": self.enabled}


@dataclass(slots=True)
class UserFilters:
    """User-defined skip filters for indexing."""

    excluded_dirs: list[str] = field(default_factory=list)
    excluded_globs: list[str] = field(default_factory=list)
    excluded_path_keywords: list[str] = field(default_factory=list)
    excluded_file_name_keywords: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: object) -> "UserFilters":
        data = raw if isinstance(raw, dict) else {}
        return cls(
            excluded_dirs=_clean_text_list(data.get("excluded_dirs")),
            excluded_globs=_clean_text_list(data.get("excluded_globs")),
            excluded_path_keywords=_clean_text_list(data.get("excluded_path_keywords")),
            excluded_file_name_keywords=_clean_text_list(data.get("excluded_file_name_keywords")),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "excluded_dirs": self.excluded_dirs,
            "excluded_globs": self.excluded_globs,
            "excluded_path_keywords": self.excluded_path_keywords,
            "excluded_file_name_keywords": self.excluded_file_name_keywords,
        }


@dataclass(slots=True)
class WindowState:
    """Main window geometry persisted between launches."""

    width: int = DEFAULT_WINDOW_WIDTH
    height: int = DEFAULT_WINDOW_HEIGHT

    @classmethod
    def from_dict(cls, raw: object) -> "WindowState":
        data = raw if isinstance(raw, dict) else {}
        try:
            width = int(data.get("width", DEFAULT_WINDOW_WIDTH))
        except (TypeError, ValueError):
            width = DEFAULT_WINDOW_WIDTH
        try:
            height = int(data.get("height", DEFAULT_WINDOW_HEIGHT))
        except (TypeError, ValueError):
            height = DEFAULT_WINDOW_HEIGHT
        return cls(width=max(width, 800), height=max(height, 520))

    def to_dict(self) -> dict[str, int]:
        return {"width": self.width, "height": self.height}


@dataclass(slots=True)
class UserSettings:
    """All user-configurable UI settings."""

    index_roots: list[IndexRoot] = field(default_factory=list)
    theme: str = "dark"
    developer_mode: bool = False
    accent_color: str = DEFAULT_ACCENT_COLOR
    text_scale: float = 1.0
    rag_top_n_docs: int = DEFAULT_RAG_TOP_N_DOCS
    rag_top_k_chunks: int = DEFAULT_RAG_TOP_K_CHUNKS
    rag_max_context_chunks: int = DEFAULT_RAG_MAX_CONTEXT_CHUNKS
    rag_max_context_chars: int = DEFAULT_RAG_MAX_CONTEXT_CHARS
    filters: UserFilters = field(default_factory=UserFilters)
    window: WindowState = field(default_factory=WindowState)

    @classmethod
    def from_dict(cls, raw: object) -> "UserSettings":
        data = raw if isinstance(raw, dict) else {}
        roots = [root for item in data.get("index_roots", []) if (root := IndexRoot.from_raw(item)) is not None]
        theme = str(data.get("theme", "dark")).strip().lower()
        if theme not in SUPPORTED_THEMES:
            theme = "dark"
        return cls(
            index_roots=roots,
            theme=theme,
            developer_mode=bool(data.get("developer_mode", False)),
            accent_color=_clean_hex_color(data.get("accent_color", DEFAULT_ACCENT_COLOR)),
            text_scale=_clean_text_scale(data.get("text_scale", 1.0)),
            rag_top_n_docs=_clean_positive_int(data.get("rag_top_n_docs"), DEFAULT_RAG_TOP_N_DOCS, maximum=50),
            rag_top_k_chunks=_clean_positive_int(data.get("rag_top_k_chunks"), DEFAULT_RAG_TOP_K_CHUNKS, maximum=200),
            rag_max_context_chunks=_clean_positive_int(
                data.get("rag_max_context_chunks"),
                DEFAULT_RAG_MAX_CONTEXT_CHUNKS,
                maximum=200,
            ),
            rag_max_context_chars=_clean_positive_int(
                data.get("rag_max_context_chars"),
                DEFAULT_RAG_MAX_CONTEXT_CHARS,
                maximum=500000,
            ),
            filters=UserFilters.from_dict(data.get("filters")),
            window=WindowState.from_dict(data.get("window")),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "index_roots": [root.to_dict() for root in self.index_roots],
            "theme": self.theme,
            "developer_mode": self.developer_mode,
            "accent_color": self.accent_color,
            "text_scale": self.text_scale,
            "rag_top_n_docs": self.rag_top_n_docs,
            "rag_top_k_chunks": self.rag_top_k_chunks,
            "rag_max_context_chunks": self.rag_max_context_chunks,
            "rag_max_context_chars": self.rag_max_context_chars,
            "filters": self.filters.to_dict(),
            "window": self.window.to_dict(),
        }

    def copy(self) -> "UserSettings":
        return UserSettings.from_dict(self.to_dict())


class UserSettingsStore:
    """Load and save UI settings as JSON."""

    def __init__(self, path: Path = DEFAULT_USER_SETTINGS_PATH):
        self.path = path
        self.settings = self.load()

    def load(self) -> UserSettings:
        if not self.path.exists():
            return UserSettings()
        try:
            payload: Any = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return UserSettings()
        return UserSettings.from_dict(payload)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.settings.to_dict(), ensure_ascii=False, indent=2)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(payload + "\n", encoding="utf-8")
        tmp_path.replace(self.path)
