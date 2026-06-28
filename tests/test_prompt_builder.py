from __future__ import annotations

from app.models import ContextChunk
from app.prompt_builder import PromptBuilder


def test_prompt_builder_contains_query_files_and_context_text():
    builder = PromptBuilder(response_language="ru")
    chunks = [
        ContextChunk(
            document_id=1,
            chunk_id=101,
            file_path="C:/docs/ml_intro.docx",
            file_name="ml_intro.docx",
            extension=".docx",
            chunk_index=4,
            text="Neural networks are discussed here.",
            relevance_score=0.8123,
            is_best_chunk=True,
        )
    ]

    prompt = builder.build_answer_prompt(query="Что есть по нейронным сетям?", context_chunks=chunks)

    assert "Что есть по нейронным сетям?" in prompt
    assert "ml_intro.docx" in prompt
    assert "Neural networks are discussed here." in prompt
    assert "Do not invent facts." in prompt
    assert "Answer strictly in Russian language." in prompt
    assert prompt.strip()
