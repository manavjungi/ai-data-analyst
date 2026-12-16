from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    llm_api_key: SecretStr = SecretStr("")
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_fallback_models: str = "gemini-flash-latest,gemini-3.5-flash"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_s: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)

    agent_max_steps: int = Field(default=8, gt=0)
    agent_history_turns: int = Field(default=10, ge=0)
    agent_preview_rows: int = Field(default=30, gt=0)
    agent_verify_numbers: bool = True

    max_upload_mb: int = Field(default=25, gt=0)
    max_files_per_session: int = Field(default=10, gt=0)
    query_max_rows: int = Field(default=1000, gt=0)
    query_timeout_s: float = Field(default=10.0, gt=0)
    db_memory_limit: str = "1GB"

    session_ttl_minutes: int = Field(default=60, gt=0)
    max_sessions: int = Field(default=50, gt=0)
    samples_dir: Path = PROJECT_DIR / "data" / "samples"

    log_level: str = "INFO"
    log_json: bool = False

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def llm_models(self) -> list[str]:
        """Primary model followed by fallbacks, without duplicates."""
        fallbacks = [m.strip() for m in self.llm_fallback_models.split(",") if m.strip()]
        return list(dict.fromkeys([self.llm_model, *fallbacks]))


@lru_cache
def get_settings() -> Settings:
    return Settings()
