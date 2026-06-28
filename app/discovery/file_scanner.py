"""Recursive scanner for supported document files with hard skip rules."""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path
import logging
import os
import stat as stat_mod
from typing import Iterable

from app.models import FileInfo

_FILE_ATTRIBUTE_HIDDEN = 0x2
_FILE_ATTRIBUTE_SYSTEM = 0x4


class FileScanner:
    """Scans directories and returns metadata for supported files."""

    def __init__(
        self,
        supported_extensions: tuple[str, ...],
        logger: logging.Logger | None = None,
        scan_progress_every: int = 1000,
        excluded_dir_patterns: tuple[str, ...] = (),
        excluded_file_names: tuple[str, ...] = (),
        excluded_file_globs: tuple[str, ...] = (),
        excluded_path_keywords: tuple[str, ...] = (),
        excluded_file_name_keywords: tuple[str, ...] = (),
        txt_max_file_size_bytes: int = 25 * 1024 * 1024,
    ):
        """Initialize scanner settings and hard skip filters."""
        self._supported_extensions = tuple(ext.lower() for ext in supported_extensions)
        self._logger = logger
        self._scan_progress_every = max(1, scan_progress_every)
        self._excluded_dir_patterns = tuple(self._clean_pattern(item) for item in excluded_dir_patterns if item)
        self._excluded_file_names = {self._clean_pattern(item) for item in excluded_file_names if item}
        self._excluded_file_globs = tuple(self._clean_pattern(item) for item in excluded_file_globs if item)
        self._excluded_path_keywords = tuple(item.strip().lower() for item in excluded_path_keywords if item.strip())
        self._excluded_file_name_keywords = tuple(
            item.strip().lower() for item in excluded_file_name_keywords if item.strip()
        )
        self._txt_max_file_size_bytes = txt_max_file_size_bytes

    def scan(self, roots: Iterable[Path]) -> list[FileInfo]:
        """Recursively scan roots and return discovered files."""
        files: list[FileInfo] = []

        for root in roots:
            root = root.resolve()
            if self._logger:
                self._logger.info("Scanning root started: %s", root)
            if not root.exists() or not root.is_dir():
                if self._logger:
                    self._logger.warning("Skipping invalid root: %s", root)
                continue
            if self._path_contains_excluded_dir(root):
                self._log_skip(root, "excluded_dir")
                continue
            if self._path_contains_excluded_keyword(root):
                self._log_skip(root, "excluded_path_keyword")
                continue

            seen_entries = 0
            for dirpath, dirnames, filenames in os.walk(root, topdown=True):
                current_dir = Path(dirpath)
                kept_dirnames: list[str] = []
                for dirname in dirnames:
                    full_dir = current_dir / dirname
                    seen_entries += 1
                    if self._path_contains_excluded_dir(full_dir):
                        self._log_skip(full_dir, "excluded_dir")
                        continue
                    if self._path_contains_excluded_keyword(full_dir):
                        self._log_skip(full_dir, "excluded_path_keyword")
                        continue
                    kept_dirnames.append(dirname)
                dirnames[:] = kept_dirnames

                for filename in filenames:
                    full_path = current_dir / filename
                    seen_entries += 1
                    self._log_scan_progress(root, seen_entries, len(files))

                    extension = full_path.suffix.lower()
                    if extension not in self._supported_extensions:
                        continue
                    if self._path_contains_excluded_dir(full_path):
                        self._log_skip(full_path, "excluded_dir")
                        continue
                    if self._path_contains_excluded_keyword(full_path):
                        self._log_skip(full_path, "excluded_path_keyword")
                        continue

                    if self._matches_excluded_file_name(full_path):
                        self._log_skip(full_path, "excluded_file_name")
                        continue
                    if self._matches_excluded_file_glob(full_path, root):
                        self._log_skip(full_path, "excluded_glob")
                        continue
                    if any(keyword in base_name for keyword in self._excluded_file_name_keywords):
                        self._log_skip(full_path, "excluded_file_name_keyword")
                        continue

                    try:
                        st = full_path.stat()
                    except OSError as exc:
                        if self._logger:
                            self._logger.warning("Skipping unreadable file: %s | error=%s", full_path, exc)
                        continue

                    if self._is_hidden_or_system(full_path, st):
                        self._log_skip(full_path, "hidden_or_system")
                        continue

                    if extension == ".txt" and st.st_size > self._txt_max_file_size_bytes:
                        self._log_skip(full_path, "file_too_large")
                        continue

                    files.append(
                        FileInfo(
                            file_path=full_path.resolve(),
                            file_name=full_path.name,
                            extension=extension,
                            file_size=st.st_size,
                            modified_at=st.st_mtime,
                        )
                    )

            if self._logger:
                self._logger.info(
                    "Scanning root finished | root=%s entries_seen=%s matched_files_total=%s",
                    root,
                    seen_entries,
                    len(files),
                )

        return files

    def _log_scan_progress(self, root: Path, seen_entries: int, matched_files: int) -> None:
        if self._logger and seen_entries % self._scan_progress_every == 0:
            self._logger.info(
                "Scanning root progress | root=%s entries_seen=%s matched_files=%s",
                root,
                seen_entries,
                matched_files,
            )

    def _log_skip(self, path: Path, skip_reason: str) -> None:
        if self._logger:
            self._logger.info("Skipping file before parsing: %s | skip_reason=%s", path, skip_reason)

    def _path_contains_excluded_dir(self, path: Path) -> bool:
        normalized_path = self._normalize_path(path)
        for pattern in self._excluded_dir_patterns:
            if self._matches_path_pattern(normalized_path, pattern):
                return True
            if any(fnmatch(part.lower(), pattern) for part in path.parts):
                return True
        return False

    def _path_contains_excluded_keyword(self, path: Path) -> bool:
        normalized = self._normalize_path(path)
        return any(keyword in normalized for keyword in self._excluded_path_keywords)

    def _matches_excluded_file_name(self, path: Path) -> bool:
        base_name = path.name.lower()
        normalized_path = self._normalize_path(path)
        return any(base_name == pattern or normalized_path == pattern for pattern in self._excluded_file_names)

    def _matches_excluded_file_glob(self, path: Path, root: Path) -> bool:
        base_name = path.name.lower()
        normalized_path = self._normalize_path(path)
        try:
            relative_path = self._normalize_path(path.relative_to(root))
        except ValueError:
            relative_path = normalized_path

        for pattern in self._excluded_file_globs:
            if fnmatch(base_name, pattern):
                return True
            if fnmatch(relative_path, pattern) or fnmatch(normalized_path, pattern):
                return True
            if self._matches_path_pattern(normalized_path, pattern):
                return True
        return False

    @staticmethod
    def _matches_path_pattern(normalized_path: str, pattern: str) -> bool:
        normalized_pattern = pattern.rstrip("/")
        if not normalized_pattern:
            return False
        if "*" in normalized_pattern or "?" in normalized_pattern:
            return fnmatch(normalized_path, normalized_pattern) or fnmatch(
                normalized_path,
                f"{normalized_pattern.rstrip('/')}/*",
            )
        return normalized_path == normalized_pattern or normalized_path.startswith(normalized_pattern + "/")

    @staticmethod
    def _normalize_path(path: str | Path) -> str:
        return str(path).replace("\\", "/").rstrip("/").lower()

    @classmethod
    def _clean_pattern(cls, value: str) -> str:
        return cls._normalize_path(value.strip())

    @staticmethod
    def _is_hidden_or_system(path: Path, st: os.stat_result) -> bool:
        if path.name.startswith("."):
            return True

        file_attrs = getattr(st, "st_file_attributes", 0)
        if file_attrs:
            if file_attrs & _FILE_ATTRIBUTE_HIDDEN:
                return True
            if file_attrs & _FILE_ATTRIBUTE_SYSTEM:
                return True

        if hasattr(stat_mod, "FILE_ATTRIBUTE_HIDDEN") and file_attrs & getattr(stat_mod, "FILE_ATTRIBUTE_HIDDEN"):
            return True
        if hasattr(stat_mod, "FILE_ATTRIBUTE_SYSTEM") and file_attrs & getattr(stat_mod, "FILE_ATTRIBUTE_SYSTEM"):
            return True
        return False
