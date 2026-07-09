from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, overridable via GS_-prefixed environment variables."""

    model_config = SettingsConfigDict(env_prefix="GS_")

    chunk_size_words: int = 220
    chunk_overlap_words: int = 40
    dense_embedding_dim: int = 100
    rrf_k: int = 60
    default_top_k: int = 5
    entity_similarity_threshold: float = 0.82


settings = Settings()
