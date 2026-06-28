from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json


PARSER_VERSION = "1"
CLEANER_VERSION = "1"
CONTENT_FILTER_VERSION = "1"
METADATA_EXTRACTOR_VERSION = "1"
INDEX_SCHEMA_VERSION = "6"


@dataclass(frozen=True)
class IndexFingerprint:
    embedding_model_name: str
    chunk_size: int
    chunk_overlap: int
    parser_version: str = PARSER_VERSION
    cleaner_version: str = CLEANER_VERSION
    content_filter_version: str = CONTENT_FILTER_VERSION
    metadata_extractor_version: str = METADATA_EXTRACTOR_VERSION
    index_schema_version: str = INDEX_SCHEMA_VERSION

    def as_dict(self) -> dict[str, object]:
        return {
            "embedding_model_name": self.embedding_model_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "parser_version": self.parser_version,
            "cleaner_version": self.cleaner_version,
            "content_filter_version": self.content_filter_version,
            "metadata_extractor_version": self.metadata_extractor_version,
            "index_schema_version": self.index_schema_version,
        }

    def digest(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
