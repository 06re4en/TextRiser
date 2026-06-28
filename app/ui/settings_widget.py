"""Compatibility wrapper for the folder-selection settings page."""

from __future__ import annotations

from app.ui.folder_selection_widget import FolderSelectionWidget


class SettingsWidget(FolderSelectionWidget):
    """Legacy import name kept for older callers."""
