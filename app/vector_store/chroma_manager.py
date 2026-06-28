"""Chroma vector store manager."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb

from app.models import Chunk


class ChromaManager:
    """Manages persistent Chroma collection operations."""

    def __init__(self, persist_dir: Path, collection_name: str = "documents"):
        """Initialize persistent Chroma client and collection."""
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(collection_name)

    def add_chunks(
        self,
        document_id: int,
        file_metadata: dict[str, str],
        chunks: list[Chunk],
        embeddings: list[list[float]],
        sqlite_chunk_ids: list[int],
    ) -> None:
        """Upsert chunks with vectors and metadata into Chroma."""
        ids: list[str] = []
        metadatas: list[dict[str, str | int]] = []
        documents: list[str] = []

        for chunk, embedding, chunk_id in zip(chunks, embeddings, sqlite_chunk_ids, strict=True):
            _ = embedding
            ids.append(str(chunk_id))
            documents.append(chunk.text)
            metadatas.append(
                {
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "file_path": file_metadata["file_path"],
                    "file_name": file_metadata["file_name"],
                    "extension": file_metadata["extension"],
                    "chunk_index": chunk.chunk_index,
                }
            )

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def delete_document_chunks(self, document_id: int) -> None:
        """Delete all vectors associated with document id."""
        self._collection.delete(where={"document_id": document_id})

    def count_document_chunks(self, document_id: int) -> int:
        """Return count of vectors associated with document id."""
        try:
            result = self._collection.get(
                where={"document_id": document_id},
                include=["metadatas"],
            )
            return len(result.get("ids", []) or [])
        except Exception:
            return 0

    def document_chunks_exist(self, document_id: int, expected_count: int) -> bool:
        """Return True when Chroma has the expected vector count for a document."""
        return self.count_document_chunks(document_id) == expected_count

    def get_collection_count(self) -> int:
        """Return count of vectors in collection."""
        return self._collection.count()

    def search(self, query_embedding: list[float], top_k: int = 5) -> dict[str, Any]:
        """Search similar chunks by embedding and return Chroma raw response."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        try:
            if self._collection.count() == 0:
                return {
                    "ids": [[]],
                    "metadatas": [[]],
                    "distances": [[]],
                    "documents": [[]],
                }
        except Exception:
            return {
                "ids": [[]],
                "metadatas": [[]],
                "distances": [[]],
                "documents": [[]],
            }

        try:
            return self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["metadatas", "distances", "documents"],
            )
        except Exception:
            return {
                "ids": [[]],
                "metadatas": [[]],
                "distances": [[]],
                "documents": [[]],
            }

    def clear_index_data(self) -> None:
        """Clear all vectors from the managed collection."""
        collection_name = self._collection.name
        self._client.delete_collection(collection_name)
        self._collection = self._client.get_or_create_collection(collection_name)
