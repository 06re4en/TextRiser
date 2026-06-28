"""Initialize SQLite schema."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.db.sqlite_manager import SQLiteManager


def main() -> None:
    """Create SQLite schema for indexer storage."""
    settings = get_settings()
    manager = SQLiteManager(
        db_path=settings.sqlite_db_path,
        schema_path=Path(__file__).resolve().parents[1] / "app" / "db" / "schema.sql",
    )
    manager.init_schema()
    print(f"Database initialized at {settings.sqlite_db_path}")


if __name__ == "__main__":
    main()
