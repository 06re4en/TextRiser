"""Sentence-transformers based embedding service."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence


class EmbeddingService:
    """Generates vector embeddings for text inputs."""

    def __init__(
        self,
        model_name: str,
        model: object | None = None,
        cache_dir: Path | None = None,
        models_dir: Path | None = None,
    ):
        """Initialize service with model name or injected model for tests."""
        self.model_name = model_name
        if model is not None:
            self._model = model
            return

        from app.config import get_settings
        settings = get_settings()

        # Force transformers/sentence-transformers to avoid TensorFlow imports
        # (prevents tf-keras/Keras 3 compatibility issues on Windows setups).
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

        env_hf_home = os.getenv("HF_HOME")
        default_cache_dir = settings.log_dir.parent / "hf_cache"
        resolved_cache_dir = cache_dir or (Path(env_hf_home) if env_hf_home else default_cache_dir)
        resolved_cache_dir = resolved_cache_dir.resolve()
        resolved_cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(resolved_cache_dir))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(resolved_cache_dir / "hub"))

        from sentence_transformers import SentenceTransformer

        try:
            self._model = SentenceTransformer(model_name)
        except OSError as exc:
            message = str(exc).lower()
            if "winerror 1314" not in message and "symlink" not in message:
                raise

            from huggingface_hub import snapshot_download

            repo_id = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
            resolved_models_dir = models_dir or (settings.log_dir.parent / "models")
            local_model_dir = resolved_models_dir.resolve() / repo_id.replace("/", "--")
            local_model_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_model_dir,
                local_dir_use_symlinks=False,
            )
            self._model = SentenceTransformer(str(local_model_dir))

    def encode_text(self, text: str) -> list[float]:
        """Encode a single text and return vector."""
        vector = self._model.encode(text)
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)

    def encode_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode multiple texts and return vectors."""
        vectors = self._model.encode(list(texts))
        return vectors.tolist() if hasattr(vectors, "tolist") else [list(item) for item in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Encode user query text with the same model used for chunks."""
        return self.encode_text(query)
