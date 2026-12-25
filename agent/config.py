import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Holds .env, data/ and DB/
APP_HOME = Path(os.environ.get("APP_HOME", PROJECT_ROOT))

MODEL_ENDPOINT = "https://api.siemens.com/llm/v1"


class RetrievalSettings(BaseSettings):
    """Indexing and retrieval settings. Override with RAG_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="RAG_", frozen=True)

    # Changing the embedding model requires rebuilding the vector index
    embedding_model: str = "qwen3-embedding-8b"
    embedding_base_url: str = MODEL_ENDPOINT
    query_model: str = "qwen-3.6-27b"
    query_base_url: str = MODEL_ENDPOINT
    reranker_model: str = "qwen3-reranker-0.6b"
    reranker_base_url: str = MODEL_ENDPOINT
    reranker_timeout: float = Field(default=30.0, gt=0)
    reranker_top_n: int = Field(default=6, ge=1)
    max_query_concurrency: int = Field(default=5, ge=1)


class GenerationSettings(BaseSettings):
    """Answer generation settings. Override with LLM_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="LLM_", frozen=True)

    model: str = "qwen-3.8-27b"
    base_url: str = MODEL_ENDPOINT
    timeout: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=2, ge=0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        frozen=True, populate_by_name=True, hide_input_in_errors=True
    )

    home: Path = Field(default=APP_HOME, validation_alias="APP_HOME")
    api_key: SecretStr = Field(validation_alias="OPENAI_API_KEY")
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)

    @property
    def data_dir(self) -> Path:
        return self.home / "data"

    @property
    def vector_dir(self) -> Path:
        return self.home / "DB" / "vectordb"

    @property
    def chunks_file(self) -> Path:
        return self.home / "DB" / "chunks.jsonl"


def load_settings() -> Settings:
    """Reads the environment, after adding any missing variables from .env."""
    load_dotenv(APP_HOME / ".env")
    return Settings()
