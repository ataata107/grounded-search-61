from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, overridable via GS_-prefixed environment variables."""

    model_config = SettingsConfigDict(env_prefix="GS_")

    chunk_size_words: int = 220
    chunk_overlap_words: int = 40


settings = Settings()
