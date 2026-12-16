"""Centralized configuration and feature flags loaded via pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings, paths, model configs, and feature flags."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_model: str = Field(default="gemini-2.5-flash", alias="LLM_MODEL")

    # Embedding model (CPU-friendly default)
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        alias="EMBEDDING_MODEL",
    )

    # Retrieval & semantic cache parameters
    cache_similarity_threshold: float = Field(
        default=0.91,
        ge=0.0,
        le=1.0,
        alias="CACHE_SIMILARITY_THRESHOLD",
    )
    top_k: int = Field(default=5, ge=1, alias="TOP_K")
    chunk_size: int = Field(default=500, ge=50, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=50, ge=0, alias="CHUNK_OVERLAP")

    # Feature flags
    enable_security: bool = Field(default=False, alias="ENABLE_SECURITY")
    enable_cache: bool = Field(default=True, alias="ENABLE_CACHE")
    enable_hybrid_search: bool = Field(default=True, alias="ENABLE_HYBRID_SEARCH")

    # Local storage paths
    chroma_persist_dir: Path = Field(
        default=PROJECT_ROOT / "data" / "chroma_db",
        alias="CHROMA_PERSIST_DIR",
    )
    cache_db_path: Path = Field(
        default=PROJECT_ROOT / "data" / "semantic_cache.db",
        alias="CACHE_DB_PATH",
    )

    @property
    def clean_docs_dir(self) -> Path:
        """Directory containing trusted baseline documents."""
        return PROJECT_ROOT / "data" / "clean_docs"

    @property
    def poisoned_docs_dir(self) -> Path:
        """Directory containing adversarial/poisoned test documents."""
        return PROJECT_ROOT / "data" / "poisoned_docs"

    @property
    def reports_dir(self) -> Path:
        """Directory for evaluation and benchmark outputs."""
        return PROJECT_ROOT / "reports"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
