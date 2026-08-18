"""Environment configuration loaded via pydantic-settings."""

from functools import lru_cache

from pydantic import Field, ValidationError, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Defaults target a local open-source model via Ollama's OpenAI-compatible API.
DEFAULT_LLM_BASE_URL = "http://localhost:11434/v1"
DEFAULT_LLM_API_KEY = "ollama"
DEFAULT_LLM_MODEL = "qwen2.5:7b"


class ConfigurationError(Exception):
    """Raised when required application settings are missing or invalid."""


class Settings(BaseSettings):
    """Runtime settings sourced from environment variables and an optional `.env` file.

    By default this project talks to a local open-source model through Ollama.
    Any OpenAI-compatible server works if you change ``llm_base_url`` / ``llm_model``.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = Field(
        default=DEFAULT_LLM_BASE_URL,
        min_length=1,
        description="OpenAI-compatible API base URL (Ollama, LM Studio, vLLM, etc.)",
    )
    llm_api_key: str = Field(
        default=DEFAULT_LLM_API_KEY,
        min_length=1,
        description="API key for the LLM server (Ollama ignores this; any non-empty value works)",
    )
    llm_model: str = Field(
        default=DEFAULT_LLM_MODEL,
        min_length=1,
        description="Local / open-source model name",
    )

    @field_validator("llm_base_url", "llm_api_key", "llm_model", mode="before")
    @classmethod
    def blank_uses_default(cls, value: object, info: ValidationInfo) -> object:
        """Treat blank `.env` values as unset so defaults apply."""
        if isinstance(value, str) and not value.strip():
            defaults = {
                "llm_base_url": DEFAULT_LLM_BASE_URL,
                "llm_api_key": DEFAULT_LLM_API_KEY,
                "llm_model": DEFAULT_LLM_MODEL,
            }
            return defaults[info.field_name]
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache application settings.

    Raises:
        ConfigurationError: If required settings are missing or invalid.
    """
    try:
        return Settings()
    except ValidationError as exc:
        raise ConfigurationError(
            "Invalid configuration. Check LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL "
            "in the environment or a `.env` file. "
            f"Details: {exc}"
        ) from exc
