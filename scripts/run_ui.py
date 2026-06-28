"""Launch the PyQt6 desktop UI."""

from __future__ import annotations

from pathlib import Path
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _preload_ml_runtime() -> None:
    """Load PyTorch DLLs in the main thread before Qt workers use them."""
    try:
        import torch

        _ = torch.__version__
    except Exception as exc:
        print(f"Warning: PyTorch preload failed: {exc}", file=sys.stderr)


def main() -> int:
    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError:
        print("PyQt6 is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 1

    _preload_ml_runtime()

    from app.ui.main_window import MainWindow
    from app.ui.theme_manager import apply_theme, get_icon
    from app.ui.user_settings import UserSettingsStore

    app = QApplication(sys.argv)
    app.setApplicationName("TextRiser")

    settings_store = UserSettingsStore(PROJECT_ROOT / "data" / "user_settings.json")
    apply_theme(app, settings_store.settings)
    app.setWindowIcon(get_icon("app", settings_store.settings.theme))
    window = MainWindow(settings_store=settings_store)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
