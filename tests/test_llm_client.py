"""Tests for the LLM client wrapper."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from app.config import Settings
from app.llm_client import LLMClient, LLMClientError


def _settings() -> Settings:
    return Settings(
        llm_base_url="http://localhost:11434/v1",
        llm_api_key="ollama",
        llm_model="mistral",
        _env_file=None,
    )


def test_complete_rejects_empty_prompt() -> None:
    client = LLMClient(_settings())
    with pytest.raises(ValueError, match="non-empty"):
        client.complete("   ")


def test_complete_returns_assistant_text(monkeypatch: pytest.MonkeyPatch) -> None:
    client = LLMClient(_settings())

    def fake_create(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  hello  "))]
        )

    monkeypatch.setattr(client._client.chat.completions, "create", fake_create)
    assert client.complete("hi") == "hello"


def test_complete_raises_on_empty_response(monkeypatch: pytest.MonkeyPatch) -> None:
    client = LLMClient(_settings())

    def fake_create(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=""))]
        )

    monkeypatch.setattr(client._client.chat.completions, "create", fake_create)
    with pytest.raises(LLMClientError, match="empty response"):
        client.complete("hi")
