from pathlib import Path

import pytest
from pydantic import ValidationError

from medical_chatbot.config import Settings


def test_defaults_match_the_existing_index_and_models(monkeypatch):
    for name in ("RAG_RERANKER_MODEL", "LLM_MODEL", "APP_HOME"):
        monkeypatch.delenv(name, raising=False)

    settings = Settings()

    assert settings.retrieval.embedding_model == "qwen3-embedding-8b"
    assert settings.retrieval.query_model == "qwen-3.6-27b"
    assert settings.retrieval.reranker_model == "qwen3-reranker-0.6b"
    assert settings.generation.model == "qwen-3.8-27b"
    assert settings.vector_dir.parts[-2:] == ("DB", "vectordb")


def test_default_folder_is_the_project_and_ignores_home(monkeypatch, tmp_path):
    monkeypatch.delenv("APP_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    assert Settings().app_home == Path(__file__).resolve().parent.parent


def test_reads_environment_variables(monkeypatch):
    monkeypatch.setenv("RAG_RERANKER_TOP_N", "3")
    monkeypatch.setenv("LLM_MODEL", "other")
    monkeypatch.setenv("APP_HOME", "somewhere")

    settings = Settings()

    assert settings.retrieval.reranker_top_n == 3
    assert settings.generation.model == "other"
    assert settings.data_dir == Path("somewhere") / "data"


def test_api_key_is_required_and_never_printed(monkeypatch):
    assert "test-key" not in repr(Settings())

    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValidationError):
        Settings()
