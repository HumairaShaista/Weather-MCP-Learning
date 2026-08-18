"""Tests for configuration loading."""

from __future__ import annotations

import pytest

from app.config import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    Settings,
    get_settings,
)


def test_settings_use_local_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)
    assert settings.llm_base_url == DEFAULT_LLM_BASE_URL
    assert settings.llm_model == DEFAULT_LLM_MODEL
    assert settings.llm_api_key == "ollama"


def test_settings_loads_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1")
    monkeypatch.setenv("LLM_API_KEY", "local-key")
    monkeypatch.setenv("LLM_MODEL", "mistral")
    settings = Settings(_env_file=None)
    assert settings.llm_base_url == "http://127.0.0.1:1234/v1"
    assert settings.llm_api_key == "local-key"
    assert settings.llm_model == "mistral"


def test_blank_env_values_fall_back_to_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_MODEL", "")
    settings = Settings(_env_file=None)
    assert settings.llm_base_url == DEFAULT_LLM_BASE_URL
    assert settings.llm_model == DEFAULT_LLM_MODEL
    assert settings.llm_api_key == "ollama"


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("LLM_MODEL", "phi3")
    first = get_settings()
    second = get_settings()
    assert first is second
    assert first.llm_model == "phi3"
    get_settings.cache_clear()
