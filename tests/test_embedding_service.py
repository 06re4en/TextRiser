from __future__ import annotations

import pytest

from app.embeddings.embedding_service import EmbeddingService

from tests.conftest import FakeEmbeddingModel


def test_embedding_service_encodes_single_text():
    service = EmbeddingService(model_name="fake", model=FakeEmbeddingModel())
    vector = service.encode_text("hello")

    assert isinstance(vector, list)
    assert len(vector) == 3


def test_embedding_service_encodes_batch_with_same_dimensions():
    service = EmbeddingService(model_name="fake", model=FakeEmbeddingModel())
    vectors = service.encode_batch(["a", "ab", "abc"])

    assert len(vectors) == 3
    assert len(vectors[0]) == len(vectors[1]) == len(vectors[2])


def test_embedding_service_embed_query_returns_single_vector():
    service = EmbeddingService(model_name="fake", model=FakeEmbeddingModel())
    vector = service.embed_query("machine learning")

    assert isinstance(vector, list)
    assert len(vector) == 3


class BrokenEmbeddingModel:
    def encode(self, payload):
        _ = payload
        raise RuntimeError("model error")


def test_embedding_service_raises_model_error_on_query_embedding():
    service = EmbeddingService(model_name="fake", model=BrokenEmbeddingModel())

    with pytest.raises(RuntimeError, match="model error"):
        service.embed_query("query")
