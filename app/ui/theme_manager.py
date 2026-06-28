"""Theme, font, and icon helpers for the PyQt6 UI."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtGui import QColor, QFont, QFontDatabase, QIcon
from PyQt6.QtWidgets import QApplication

from app.ui.user_settings import DEFAULT_ACCENT_COLOR, SUPPORTED_THEMES, UserSettings

UI_DIR = Path(__file__).resolve().parent
STYLE_DIR = UI_DIR / "styles"
ASSET_DIRS = (UI_DIR / "assets",)
ICON_EXTENSIONS = (".svg", ".png", ".gif")

ICON_ALIASES: dict[str, tuple[str, ...]] = {
    "app": ("logo",),
    "chat": ("{theme}_logo", "logo"),
    "index": ("index", "file"),
    "indexed_files": ("index", "file"),
    "in_progress": ("in_progress", "in-progress"),
    "repair": ("in_progress", "in-progress"),
    "config_changed": ("checked_for_changes", "settings"),
}


def _asset_dirs(kind: str) -> tuple[Path, ...]:
    return tuple(base / kind for base in ASSET_DIRS if (base / kind).exists())


def _clean_theme(theme: str) -> str:
    candidate = str(theme).strip().lower()
    return candidate if candidate in SUPPORTED_THEMES else "dark"


def _clean_accent(color: str) -> str:
    parsed = QColor(str(color).strip())
    return parsed.name() if parsed.isValid() else DEFAULT_ACCENT_COLOR


def load_inter_font() -> None:
    """Load Inter font files from bundled UI assets if available."""
    for fonts_dir in _asset_dirs("fonts"):
        for font_path in sorted([*fonts_dir.glob("*.ttf"), *fonts_dir.glob("*.otf")]):
            QFontDatabase.addApplicationFont(str(font_path))


def build_stylesheet(theme: str, accent_color: str, text_scale: float) -> str:
    """Build QSS for the requested theme with simple placeholder replacement."""
    resolved_theme = _clean_theme(theme)
    qss_path = STYLE_DIR / f"{resolved_theme}.qss"
    if not qss_path.exists():
        qss_path = STYLE_DIR / "dark.qss"

    base_size = round(14 * text_scale)
    small_size = max(10, round(12 * text_scale))
    title_size = round(22 * text_scale)

    def px(value: int) -> str:
        return f"{max(1, round(value * text_scale))}px"

    replacements = {
        "{{ACCENT}}": _clean_accent(accent_color),
        "{{FONT_SIZE_BASE}}": f"{base_size}px",
        "{{FONT_SIZE_SMALL}}": f"{small_size}px",
        "{{FONT_SIZE_TITLE}}": f"{title_size}px",
        "{{SPACE_4}}": px(4),
        "{{SPACE_5}}": px(5),
        "{{SPACE_6}}": px(6),
        "{{SPACE_7}}": px(7),
        "{{SPACE_8}}": px(8),
        "{{SPACE_10}}": px(10),
        "{{SPACE_12}}": px(12),
        "{{SPACE_14}}": px(14),
        "{{SPACE_16}}": px(16),
        "{{SPACE_18}}": px(18),
        "{{SPACE_20}}": px(20),
        "{{SPACE_24}}": px(24),
        "{{SPACE_28}}": px(28),
        "{{RADIUS_6}}": px(6),
        "{{RADIUS_8}}": px(8),
        "{{RADIUS_16}}": px(16),
        "{{RADIUS_18}}": px(18),
        "{{RADIUS_20}}": px(20),
        "{{ROW_HEIGHT}}": px(28),
    }

    stylesheet = qss_path.read_text(encoding="utf-8")
    for placeholder, value in replacements.items():
        stylesheet = stylesheet.replace(placeholder, value)
    return stylesheet


def apply_theme(app: QApplication, settings: UserSettings) -> None:
    """Apply the current UI font and stylesheet to QApplication."""
    load_inter_font()
    base_size = round(14 * settings.text_scale)
    app.setFont(QFont("Inter", base_size))
    app.setStyleSheet(build_stylesheet(settings.theme, settings.accent_color, settings.text_scale))


def icon_path(name: str, theme: str) -> Path:
    """Return the best matching themed icon path, tolerating legacy asset names."""
    resolved_theme = _clean_theme(theme)
    raw_name = str(name).strip()
    aliases = tuple(
        alias.replace("{theme}", resolved_theme) for alias in ICON_ALIASES.get(raw_name, (raw_name,))
    )

    candidates: list[Path] = []
    for icons_dir in _asset_dirs("icons"):
        for alias in aliases:
            for ext in ICON_EXTENSIONS:
                candidates.append(icons_dir / resolved_theme / f"{alias}{ext}")
                candidates.append(icons_dir / f"{alias}_{resolved_theme}{ext}")
                candidates.append(icons_dir / f"{alias}{ext}")
        fallback_theme = "light" if resolved_theme == "dark" else "dark"
        for alias in aliases:
            for ext in ICON_EXTENSIONS:
                candidates.append(icons_dir / fallback_theme / f"{alias}{ext}")
                candidates.append(icons_dir / f"{alias}_{fallback_theme}{ext}")

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return Path()


def get_icon(name: str, theme: str) -> QIcon:
    """Build a QIcon for a named themed UI asset."""
    path = icon_path(name, theme)
    return QIcon(str(path)) if path.exists() else QIcon()
