import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent
WEB_DIR = PACKAGE_DIR / "web"
# Holds .env, data/ and DB/. An installed wheel must set it, as the default is the repo
APP_HOME = Path(os.environ.get("APP_HOME", PACKAGE_DIR.parent.parent))

MODEL_ENDPOINT = "https://api.siemens.com/llm/v1"


class RetrievalSettings(BaseSettings):
    """Indexing and retrieval settings. Override with RAG_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="RAG_", frozen=True)

    # Changing the embedding model requires rebuilding the vector index
    embedding_model: str = "qwen3-embedding-8b"
    embedding_base_url: str = MODEL_ENDPOINT
    query_model: str = "qwen-3.6-27b"
    query_base_url: str = MODEL_ENDPOINT
    query_timeout: float = Field(default=30.0, gt=0)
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
    model_config = SettingsConfigDict(frozen=True, hide_input_in_errors=True)

    # Field names are also variable names, so "home" would read HOME
    app_home: Path = APP_HOME
    openai_api_key: SecretStr
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)

    @property
    def data_dir(self) -> Path:
        return self.app_home / "data"

    @property
    def vector_dir(self) -> Path:
        return self.app_home / "DB" / "vectordb"

    @property
    def chunks_file(self) -> Path:
        return self.app_home / "DB" / "chunks.jsonl"


def load_settings() -> Settings:
    """Reads the environment, after adding any missing variables from .env."""
    load_dotenv(APP_HOME / ".env")
    return Settings()
