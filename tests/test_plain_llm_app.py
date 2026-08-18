"""Tests for the plain LLM application helpers."""

from __future__ import annotations

import pytest

from app.config import ConfigurationError
from app.plain_llm_app import build_parser, main


def test_build_parser_default_prompt() -> None:
    parser = build_parser()
    args = parser.parse_args([])
    assert "LLM application" in args.prompt


def test_main_reports_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(_prompt: str) -> str:
        raise ConfigurationError("missing key")

    monkeypatch.setattr("app.plain_llm_app.run", boom)
    exit_code = main(["hello"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Configuration error" in captured.err
