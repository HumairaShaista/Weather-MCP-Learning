"""Thin wrapper around an OpenAI-compatible local / open-source LLM server."""

from __future__ import annotations

from openai import APIConnectionError, APIError, APIStatusError, OpenAI, RateLimitError

from app.config import Settings


class LLMClientError(Exception):
    """Raised when an LLM request fails in a recoverable application context."""


class LLMClient:
    """Synchronous chat client for OpenAI-compatible servers (e.g. Ollama)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
        )

    def complete(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Send a prompt to the configured model and return the assistant text.

        Args:
            prompt: User message content.
            system_prompt: Optional system message to steer the model.

        Returns:
            The assistant's response text.

        Raises:
            LLMClientError: If the LLM API call fails or returns an empty response.
            ValueError: If ``prompt`` is empty or whitespace-only.
        """
        if not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self._client.chat.completions.create(
                model=self._settings.llm_model,
                messages=messages,
            )
        except RateLimitError as exc:
            raise LLMClientError("LLM rate limit exceeded. Try again shortly.") from exc
        except APIConnectionError as exc:
            raise LLMClientError(
                "Failed to connect to the LLM server. "
                "Is Ollama running? Try: ollama serve && ollama pull "
                f"{self._settings.llm_model}"
            ) from exc
        except APIStatusError as exc:
            raise LLMClientError(
                f"LLM server returned HTTP {exc.status_code}: {exc.message}"
            ) from exc
        except APIError as exc:
            raise LLMClientError(f"LLM API error: {exc.message}") from exc

        try:
            content = response.choices[0].message.content
        except (IndexError, AttributeError) as exc:
            raise LLMClientError("LLM returned an unexpected response shape.") from exc

        if content is None or not content.strip():
            raise LLMClientError("LLM returned an empty response.")

        return content.strip()
