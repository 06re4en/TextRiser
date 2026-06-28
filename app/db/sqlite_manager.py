"""SQLite persistence manager for documents and chunks."""

from __future__ import annotations

from pathlib import Path
import sqlite3

from app.models import Chunk, DocumentMetadata


class SQLiteManager:
    """Provides CRUD operations for index metadata storage."""

    def __init__(self, db_path: Path, schema_path: Path):
        """Initialize manager with database and schema file paths."""
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._schema_path = schema_path

    def _connect(self) -> sqlite3.Connection:
        """Create SQLite connection with row factory."""
        connection = sqlite3.connect(self._db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def init_schema(self) -> None:
        """Create required database schema if not already created."""
        schema_sql = self._schema_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema_sql)
            self._run_migrations(conn)

    def _column_exists(self, conn: sqlite3.Connection, table: str, column: str) -> bool:
        """Return True when a table column exists."""
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        return any(str(row["name"]) == column for row in rows)

    def _add_column_if_missing(self, conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
        """Add a SQLite column when migrating an existing database."""
        if self._column_exists(conn, table, column):
            return
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    def _run_migrations(self, conn: sqlite3.Connection) -> None:
        """Apply lightweight migrations for databases created by older versions."""
        self._add_column_if_missing(conn, "documents", "index_status", "TEXT NOT NULL DEFAULT 'indexed'")
        self._add_column_if_missing(conn, "documents", "skip_reason", "TEXT")
        self._add_column_if_missing(conn, "documents", "index_fingerprint", "TEXT")
        self._add_column_if_missing(conn, "documents", "needs_repair", "INTEGER NOT NULL DEFAULT 0")
        self._add_column_if_missing(conn, "documents", "last_checked_at", "TEXT")
        self._add_column_if_missing(conn, "documents", "last_planned_action", "TEXT")
        conn.execute(
            """
            UPDATE documents
            SET index_status = CASE
                WHEN parse_status = 'error' THEN 'error'
                WHEN parse_status = 'skipped' THEN 'skipped'
                ELSE index_status
            END
            """
        )

    def upsert_document(
        self,
        file_path: str,
        file_name: str,
        extension: str,
        file_size: int,
        modified_at: float,
        content_hash: str,
        parse_status: str,
        parser_name: str,
        text_length: int,
        chunks_count: int,
        error_message: str | None,
        index_status: str | None = None,
        skip_reason: str | None = None,
        index_fingerprint: str | None = None,
        needs_repair: int = 0,
        last_planned_action: str | None = None,
    ) -> int:
        """Insert or update document and return document id."""
        if index_status is None:
            if parse_status == "error":
                index_status = "error"
            elif parse_status == "skipped":
                index_status = "skipped"
            else:
                index_status = "indexed"

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT document_id FROM documents WHERE file_path = ?",
                (file_path,),
            ).fetchone()

            if existing:
                document_id = int(existing["document_id"])
                conn.execute(
                    """
                    UPDATE documents
                    SET file_name = ?, extension = ?, file_size = ?, modified_at = ?,
                        content_hash = ?, parse_status = ?, parser_name = ?, text_length = ?,
                        chunks_count = ?, index_status = ?, skip_reason = ?, index_fingerprint = ?,
                        needs_repair = ?, last_checked_at = CURRENT_TIMESTAMP,
                        last_planned_action = ?, last_indexed_at = CURRENT_TIMESTAMP, error_message = ?
                    WHERE document_id = ?
                    """,
                    (
                        file_name,
                        extension,
                        file_size,
                        modified_at,
                        content_hash,
                        parse_status,
                        parser_name,
                        text_length,
                        chunks_count,
                        index_status,
                        skip_reason,
                        index_fingerprint,
                        needs_repair,
                        last_planned_action,
                        error_message,
                        document_id,
                    ),
                )
                return document_id

            cursor = conn.execute(
                """
                INSERT INTO documents (
                    file_path, file_name, extension, file_size, modified_at, content_hash,
                    parse_status, parser_name, text_length, chunks_count, index_status,
                    skip_reason, index_fingerprint, needs_repair, last_checked_at,
                    last_planned_action, error_message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?, ?)
                """,
                (
                    file_path,
                    file_name,
                    extension,
                    file_size,
                    modified_at,
                    content_hash,
                    parse_status,
                    parser_name,
                    text_length,
                    chunks_count,
                    index_status,
                    skip_reason,
                    index_fingerprint,
                    needs_repair,
                    last_planned_action,
                    error_message,
                ),
            )
            return int(cursor.lastrowid)

    def delete_chunks_by_document(self, document_id: int) -> None:
        """Delete all chunks for a document."""
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))

    def insert_chunks(self, document_id: int, chunks: list[Chunk]) -> list[int]:
        """Insert chunks for document and return generated chunk ids."""
        if not chunks:
            return []

        with self._connect() as conn:
            chunk_ids: list[int] = []
            for chunk in chunks:
                cursor = conn.execute(
                    """
                    INSERT INTO chunks (document_id, chunk_index, text, char_start, char_end)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        chunk.chunk_index,
                        chunk.text,
                        chunk.char_start,
                        chunk.char_end,
                    ),
                )
                chunk_ids.append(int(cursor.lastrowid))
            return chunk_ids

    def get_document_by_path(self, file_path: str) -> dict[str, object] | None:
        """Return stored document row by path or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_path = ?",
                (file_path,),
            ).fetchone()
            return dict(row) if row else None

    def file_changed(self, file_path: str, current_hash: str) -> bool:
        """Return True when file is new or content hash changed."""
        document = self.get_document_by_path(file_path)
        if document is None:
            return True
        return document["content_hash"] != current_hash

    def list_documents(self) -> list[dict[str, object]]:
        """Return all stored document rows."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY document_id").fetchall()
            return [dict(row) for row in rows]

    def get_document_by_id(self, document_id: int) -> dict[str, object] | None:
        """Return a document by id or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_chunk_by_id(self, chunk_id: int) -> dict[str, object] | None:
        """Return a chunk by id or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_chunks_by_document_id(self, document_id: int) -> list[dict[str, object]]:
        """Return all chunks for a document ordered by chunk index."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index",
                (document_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def count_chunks_by_document_id(self, document_id: int) -> int:
        """Return persisted chunk count for a document."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS count FROM chunks WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            return int(row["count"] if row else 0)

    def upsert_document_metadata(self, metadata: DocumentMetadata) -> None:
        """Insert or update extracted document metadata."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO document_metadata (
                    document_id, title, authors, keywords, summary, first_page_text,
                    normalized_file_name, normalized_authors, normalized_title
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    title = excluded.title,
                    authors = excluded.authors,
                    keywords = excluded.keywords,
                    summary = excluded.summary,
                    first_page_text = excluded.first_page_text,
                    normalized_file_name = excluded.normalized_file_name,
                    normalized_authors = excluded.normalized_authors,
                    normalized_title = excluded.normalized_title,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    metadata.document_id,
                    metadata.title,
                    metadata.authors,
                    metadata.keywords,
                    metadata.summary,
                    metadata.first_page_text,
                    metadata.normalized_file_name,
                    metadata.normalized_authors,
                    metadata.normalized_title,
                ),
            )

    def upsert_documents_fts(
        self,
        *,
        document_id: int,
        file_name: str,
        file_path: str,
        metadata: DocumentMetadata,
        full_text: str,
    ) -> None:
        """Refresh FTS row for a document."""
        with self._connect() as conn:
            conn.execute("DELETE FROM documents_fts WHERE document_id = ?", (document_id,))
            conn.execute(
                """
                INSERT INTO documents_fts (
                    document_id, file_name, file_path, title, authors, keywords,
                    summary, first_page_text, full_text
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    file_name,
                    file_path,
                    metadata.title,
                    metadata.authors,
                    metadata.keywords,
                    metadata.summary,
                    metadata.first_page_text,
                    full_text,
                ),
            )

    def delete_search_index_by_document(self, document_id: int) -> None:
        """Delete document-level metadata and FTS rows."""
        with self._connect() as conn:
            conn.execute("DELETE FROM document_metadata WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents_fts WHERE document_id = ?", (document_id,))

    def document_search_index_complete(self, document_id: int) -> bool:
        """Return True when a successful document has metadata and FTS rows."""
        return self.sqlite_index_complete(document_id)

    def sqlite_index_complete(self, document_id: int) -> bool:
        """Return True when document, chunks, metadata and FTS rows are consistent."""
        with self._connect() as conn:
            document = conn.execute(
                "SELECT parse_status, chunks_count FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            if document is None:
                return False
            if str(document["parse_status"]) != "success":
                return False
            chunks_row = conn.execute(
                "SELECT COUNT(*) AS count FROM chunks WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            if int(document["chunks_count"] or 0) != int(chunks_row["count"] if chunks_row else 0):
                return False
            metadata_row = conn.execute(
                "SELECT 1 FROM document_metadata WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            fts_row = conn.execute(
                "SELECT 1 FROM documents_fts WHERE document_id = ? LIMIT 1",
                (document_id,),
            ).fetchone()
            return metadata_row is not None and fts_row is not None

    def mark_document_checked(
        self,
        *,
        document_id: int,
        file_size: int,
        modified_at: float,
        content_hash: str | None,
        reason: str,
    ) -> None:
        """Mark an unchanged document as checked during incremental planning."""
        with self._connect() as conn:
            if content_hash is None:
                conn.execute(
                    """
                    UPDATE documents
                    SET file_size = ?, modified_at = ?, last_checked_at = CURRENT_TIMESTAMP,
                        last_planned_action = ?
                    WHERE document_id = ?
                    """,
                    (file_size, modified_at, reason, document_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE documents
                    SET file_size = ?, modified_at = ?, content_hash = ?,
                        last_checked_at = CURRENT_TIMESTAMP, last_planned_action = ?
                    WHERE document_id = ?
                    """,
                    (file_size, modified_at, content_hash, reason, document_id),
                )

    def mark_document_skipped(
        self,
        *,
        file_path: str,
        file_name: str,
        extension: str,
        file_size: int,
        modified_at: float,
        content_hash: str,
        parser_name: str,
        skip_reason: str,
        index_fingerprint: str,
    ) -> int:
        """Persist a content-filter skip and remove stale SQLite index rows."""
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT document_id FROM documents WHERE file_path = ?",
                (file_path,),
            ).fetchone()
            if existing:
                document_id = int(existing["document_id"])
                conn.execute(
                    """
                    UPDATE documents
                    SET file_name = ?, extension = ?, file_size = ?, modified_at = ?,
                        content_hash = ?, parse_status = 'skipped', parser_name = ?,
                        text_length = 0, chunks_count = 0, index_status = 'skipped',
                        skip_reason = ?, index_fingerprint = ?, needs_repair = 0,
                        last_checked_at = CURRENT_TIMESTAMP,
                        last_planned_action = 'content_skipped',
                        last_indexed_at = CURRENT_TIMESTAMP,
                        error_message = NULL
                    WHERE document_id = ?
                    """,
                    (
                        file_name,
                        extension,
                        file_size,
                        modified_at,
                        content_hash,
                        parser_name,
                        skip_reason,
                        index_fingerprint,
                        document_id,
                    ),
                )
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO documents (
                        file_path, file_name, extension, file_size, modified_at, content_hash,
                        parse_status, parser_name, text_length, chunks_count, index_status,
                        skip_reason, index_fingerprint, needs_repair, last_checked_at,
                        last_planned_action, error_message
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'skipped', ?, 0, 0, 'skipped',
                            ?, ?, 0, CURRENT_TIMESTAMP, 'content_skipped', NULL)
                    """,
                    (
                        file_path,
                        file_name,
                        extension,
                        file_size,
                        modified_at,
                        content_hash,
                        parser_name,
                        skip_reason,
                        index_fingerprint,
                    ),
                )
                document_id = int(cursor.lastrowid)

            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM document_metadata WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents_fts WHERE document_id = ?", (document_id,))
            return document_id

    def mark_document_indexing_started(
        self,
        *,
        file_path: str,
        file_name: str,
        extension: str,
        file_size: int,
        modified_at: float,
        content_hash: str,
        parser_name: str,
        index_fingerprint: str,
        planned_action: str | None = None,
    ) -> int:
        """Mark a document as being replaced and repairable until vectors are written."""
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT document_id FROM documents WHERE file_path = ?",
                (file_path,),
            ).fetchone()
            if existing:
                document_id = int(existing["document_id"])
                conn.execute(
                    """
                    UPDATE documents
                    SET file_name = ?, extension = ?, file_size = ?, modified_at = ?,
                        content_hash = ?, parse_status = 'success', parser_name = ?,
                        index_status = 'indexing', skip_reason = NULL,
                        index_fingerprint = ?, needs_repair = 1,
                        last_checked_at = CURRENT_TIMESTAMP,
                        last_planned_action = ?, error_message = NULL
                    WHERE document_id = ?
                    """,
                    (
                        file_name,
                        extension,
                        file_size,
                        modified_at,
                        content_hash,
                        parser_name,
                        index_fingerprint,
                        planned_action,
                        document_id,
                    ),
                )
                return document_id

            cursor = conn.execute(
                """
                INSERT INTO documents (
                    file_path, file_name, extension, file_size, modified_at, content_hash,
                    parse_status, parser_name, text_length, chunks_count, index_status,
                    skip_reason, index_fingerprint, needs_repair, last_checked_at,
                    last_planned_action, error_message
                )
                VALUES (?, ?, ?, ?, ?, ?, 'success', ?, 0, 0, 'indexing',
                        NULL, ?, 1, CURRENT_TIMESTAMP, ?, NULL)
                """,
                (
                    file_path,
                    file_name,
                    extension,
                    file_size,
                    modified_at,
                    content_hash,
                    parser_name,
                    index_fingerprint,
                    planned_action,
                ),
            )
            return int(cursor.lastrowid)

    def mark_document_index_complete(self, document_id: int, index_fingerprint: str) -> None:
        """Mark a document fully persisted in SQLite and Chroma."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET index_status = 'indexed', needs_repair = 0, skip_reason = NULL,
                    index_fingerprint = ?, last_checked_at = CURRENT_TIMESTAMP,
                    last_planned_action = 'indexed', last_indexed_at = CURRENT_TIMESTAMP,
                    error_message = NULL
                WHERE document_id = ?
                """,
                (index_fingerprint, document_id),
            )

    def mark_document_needs_repair(self, document_id: int, reason: str | None = None) -> None:
        """Mark a document for repair by the next incremental run."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET index_status = 'indexing', needs_repair = 1,
                    last_planned_action = COALESCE(?, last_planned_action)
                WHERE document_id = ?
                """,
                (reason, document_id),
            )

    def replace_document_sqlite_index(
        self,
        *,
        document_id: int,
        file_path: str,
        file_name: str,
        extension: str,
        file_size: int,
        modified_at: float,
        content_hash: str,
        parser_name: str,
        text_length: int,
        chunks_count: int,
        chunks: list[Chunk],
        metadata: DocumentMetadata,
        full_text: str,
        index_fingerprint: str,
    ) -> list[int]:
        """Atomically replace SQLite rows for a document while leaving repair flag set."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE documents
                SET file_path = ?, file_name = ?, extension = ?, file_size = ?,
                    modified_at = ?, content_hash = ?, parse_status = 'success',
                    parser_name = ?, text_length = ?, chunks_count = ?,
                    index_status = 'indexing', skip_reason = NULL,
                    index_fingerprint = ?, needs_repair = 1,
                    last_checked_at = CURRENT_TIMESTAMP,
                    last_planned_action = 'replace_sqlite_index',
                    last_indexed_at = CURRENT_TIMESTAMP,
                    error_message = NULL
                WHERE document_id = ?
                """,
                (
                    file_path,
                    file_name,
                    extension,
                    file_size,
                    modified_at,
                    content_hash,
                    parser_name,
                    text_length,
                    chunks_count,
                    index_fingerprint,
                    document_id,
                ),
            )
            if cursor.rowcount == 0:
                conn.execute(
                    """
                    INSERT INTO documents (
                        document_id, file_path, file_name, extension, file_size, modified_at,
                        content_hash, parse_status, parser_name, text_length, chunks_count,
                        index_status, skip_reason, index_fingerprint, needs_repair,
                        last_checked_at, last_planned_action, error_message
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'success', ?, ?, ?, 'indexing',
                            NULL, ?, 1, CURRENT_TIMESTAMP, 'replace_sqlite_index', NULL)
                    """,
                    (
                        document_id,
                        file_path,
                        file_name,
                        extension,
                        file_size,
                        modified_at,
                        content_hash,
                        parser_name,
                        text_length,
                        chunks_count,
                        index_fingerprint,
                    ),
                )

            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM document_metadata WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents_fts WHERE document_id = ?", (document_id,))

            chunk_ids: list[int] = []
            for chunk in chunks:
                chunk_cursor = conn.execute(
                    """
                    INSERT INTO chunks (document_id, chunk_index, text, char_start, char_end)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        chunk.chunk_index,
                        chunk.text,
                        chunk.char_start,
                        chunk.char_end,
                    ),
                )
                chunk_ids.append(int(chunk_cursor.lastrowid))

            conn.execute(
                """
                INSERT INTO document_metadata (
                    document_id, title, authors, keywords, summary, first_page_text,
                    normalized_file_name, normalized_authors, normalized_title
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metadata.document_id,
                    metadata.title,
                    metadata.authors,
                    metadata.keywords,
                    metadata.summary,
                    metadata.first_page_text,
                    metadata.normalized_file_name,
                    metadata.normalized_authors,
                    metadata.normalized_title,
                ),
            )
            conn.execute(
                """
                INSERT INTO documents_fts (
                    document_id, file_name, file_path, title, authors, keywords,
                    summary, first_page_text, full_text
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    file_name,
                    file_path,
                    metadata.title,
                    metadata.authors,
                    metadata.keywords,
                    metadata.summary,
                    metadata.first_page_text,
                    full_text,
                ),
            )
            return chunk_ids

    def get_document_metadata(self, document_id: int) -> dict[str, object] | None:
        """Return extracted metadata by document id or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM document_metadata WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            return dict(row) if row else None

    def find_metadata_search_candidates(
        self,
        *,
        raw_query: str,
        normalized_query: str,
        terms: list[str],
        limit: int = 200,
    ) -> list[dict[str, object]]:
        """Return rows that may match filename/path/document metadata query."""
        raw_query = raw_query.strip()
        normalized_query = normalized_query.strip()
        unique_terms: list[str] = []
        seen: set[str] = set()
        for term in [normalized_query, *terms]:
            term = term.strip()
            if not term or term in seen:
                continue
            seen.add(term)
            unique_terms.append(term)

        conditions: list[str] = []
        params: list[object] = []
        if raw_query:
            raw_like = f"%{raw_query}%"
            conditions.extend(["d.file_name LIKE ?", "d.file_path LIKE ?", "m.title LIKE ?", "m.authors LIKE ?"])
            params.extend([raw_like, raw_like, raw_like, raw_like])

        normalized_fields = (
            "m.normalized_file_name",
            "m.normalized_authors",
            "m.normalized_title",
            "m.keywords",
            "m.summary",
            "m.first_page_text",
            "d.file_name",
            "d.file_path",
        )
        for term in unique_terms:
            like = f"%{term}%"
            for field in normalized_fields:
                conditions.append(f"COALESCE({field}, '') LIKE ?")
                params.append(like)

        if not conditions:
            return []

        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    d.document_id AS document_id,
                    d.file_path AS file_path,
                    d.file_name AS file_name,
                    d.extension AS extension,
                    m.title AS title,
                    m.authors AS authors,
                    m.keywords AS keywords,
                    m.summary AS summary,
                    m.first_page_text AS first_page_text,
                    m.normalized_file_name AS normalized_file_name,
                    m.normalized_authors AS normalized_authors,
                    m.normalized_title AS normalized_title
                FROM documents d
                LEFT JOIN document_metadata m ON m.document_id = d.document_id
                WHERE {" OR ".join(conditions)}
                ORDER BY d.document_id
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            return [dict(row) for row in rows]

    def search_fts(self, match_query: str, limit: int = 50) -> list[dict[str, object]]:
        """Search the FTS5 table with MATCH syntax."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    documents_fts.document_id AS document_id,
                    COALESCE(d.file_path, documents_fts.file_path) AS file_path,
                    COALESCE(d.file_name, documents_fts.file_name) AS file_name,
                    COALESCE(d.extension, '') AS extension,
                    documents_fts.title AS title,
                    documents_fts.authors AS authors,
                    documents_fts.keywords AS keywords,
                    documents_fts.summary AS summary,
                    documents_fts.first_page_text AS first_page_text,
                    documents_fts.full_text AS full_text,
                    snippet(documents_fts, -1, '', '', '...', 24) AS snippet,
                    bm25(documents_fts) AS rank
                FROM documents_fts
                LEFT JOIN documents d ON d.document_id = documents_fts.document_id
                WHERE documents_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (match_query, limit),
            ).fetchall()
            return [dict(row) for row in rows]

    def search_fts_like(self, terms: list[str], limit: int = 50) -> list[dict[str, object]]:
        """Fallback keyword search when FTS MATCH rejects a query."""
        unique_terms = [term for index, term in enumerate(terms) if term and term not in terms[:index]]
        if not unique_terms:
            return []

        fields = (
            "documents_fts.file_name",
            "documents_fts.file_path",
            "documents_fts.title",
            "documents_fts.authors",
            "documents_fts.keywords",
            "documents_fts.summary",
            "documents_fts.first_page_text",
            "documents_fts.full_text",
        )
        conditions: list[str] = []
        params: list[object] = []
        for term in unique_terms:
            like = f"%{term}%"
            for field in fields:
                conditions.append(f"COALESCE({field}, '') LIKE ?")
                params.append(like)

        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    documents_fts.document_id AS document_id,
                    COALESCE(d.file_path, documents_fts.file_path) AS file_path,
                    COALESCE(d.file_name, documents_fts.file_name) AS file_name,
                    COALESCE(d.extension, '') AS extension,
                    documents_fts.title AS title,
                    documents_fts.authors AS authors,
                    documents_fts.keywords AS keywords,
                    documents_fts.summary AS summary,
                    documents_fts.first_page_text AS first_page_text,
                    documents_fts.full_text AS full_text,
                    documents_fts.first_page_text AS snippet,
                    0.0 AS rank
                FROM documents_fts
                LEFT JOIN documents d ON d.document_id = documents_fts.document_id
                WHERE {" OR ".join(conditions)}
                ORDER BY documents_fts.document_id
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            return [dict(row) for row in rows]

    def delete_document(self, document_id: int) -> None:
        """Delete document and its chunks from database."""
        with self._connect() as conn:
            conn.execute("DELETE FROM document_metadata WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents_fts WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))

    def clear_index_data(self) -> None:
        """Delete all indexed documents and chunks."""
        with self._connect() as conn:
            conn.execute("DELETE FROM document_metadata")
            conn.execute("DELETE FROM documents_fts")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM documents")
