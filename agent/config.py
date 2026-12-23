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

    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    reranker_top_n: int = Field(default=6, ge=1)
    reranker_cache_dir: Path = PROJECT_ROOT / ".cache" / "flashrank"
    max_query_concurrency: int = Field(default=5, ge=1)
