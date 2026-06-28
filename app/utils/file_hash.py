"""File hash utility module."""

from __future__ import annotations

from pathlib import Path
import hashlib


def compute_sha256(file_path: Path, chunk_size: int = 8192) -> str:
    """Compute SHA-256 hash of file contents."""
    sha = hashlib.sha256()
    with file_path.open("rb") as source:
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            sha.update(chunk)
    return sha.hexdigest()
