CREATE TABLE IF NOT EXISTS documents (
    document_id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT NOT NULL UNIQUE,
    file_name TEXT NOT NULL,
    extension TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    modified_at REAL NOT NULL,
    content_hash TEXT NOT NULL,
    parse_status TEXT NOT NULL,
    parser_name TEXT,
    text_length INTEGER NOT NULL DEFAULT 0,
    chunks_count INTEGER NOT NULL DEFAULT 0,
    index_status TEXT NOT NULL DEFAULT 'indexed',
    skip_reason TEXT,
    index_fingerprint TEXT,
    needs_repair INTEGER NOT NULL DEFAULT 0,
    last_checked_at TEXT,
    last_planned_action TEXT,
    last_indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS document_metadata (
    document_id INTEGER PRIMARY KEY,
    title TEXT,
    authors TEXT,
    keywords TEXT,
    summary TEXT,
    first_page_text TEXT,
    normalized_file_name TEXT,
    normalized_authors TEXT,
    normalized_title TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(document_id) REFERENCES documents(document_id) ON DELETE CASCADE
);

CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    document_id UNINDEXED,
    file_name,
    file_path,
    title,
    authors,
    keywords,
    summary,
    first_page_text,
    full_text
);

CREATE INDEX IF NOT EXISTS idx_documents_file_path ON documents(file_path);
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_document_metadata_normalized_file_name ON document_metadata(normalized_file_name);
CREATE INDEX IF NOT EXISTS idx_document_metadata_normalized_authors ON document_metadata(normalized_authors);
CREATE INDEX IF NOT EXISTS idx_document_metadata_normalized_title ON document_metadata(normalized_title);
