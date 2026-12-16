from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM: any OpenAI-compatible endpoint.
    llm_api_key: SecretStr = SecretStr("")
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    # --- Upload limits: protect memory and keep the demo fast.
    max_upload_mb: int = Field(default=25, gt=0)
    max_files_per_session: int = Field(default=10, gt=0)

    # --- Query limits: cap rows returned so one query can't flood the UI or the LLM context.
    query_max_rows: int = Field(default=1000, gt=0)

    # --- Logging
    log_level: str = "INFO"
    log_json: bool = False

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Build Settings once and reuse it (it reads the env and .env file on creation).

    Tests can call get_settings.cache_clear() after changing env vars.
    """
    return Settings()
