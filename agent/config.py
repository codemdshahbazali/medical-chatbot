from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class RetrievalSettings(BaseSettings):
    """Retrieval settings. Override with RAG_* environment variables or in .env."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",
    )

    reranker_model: str = "qwen3-reranker-0.6b"
    reranker_base_url: str = "https://api.siemens.com/llm/v1"
    reranker_timeout: float = Field(default=30.0, gt=0)
    reranker_top_n: int = Field(default=6, ge=1)
    max_query_concurrency: int = Field(default=5, ge=1)
