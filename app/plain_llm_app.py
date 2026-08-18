"""Stage 1: a plain LLM application with no tools, weather APIs, or MCP."""

from __future__ import annotations

import argparse
import sys

from app.config import ConfigurationError, get_settings
from app.llm_client import LLMClient, LLMClientError

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer clearly and concisely. "
    "You do not have access to live weather data or external tools."
)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the plain LLM app."""
    parser = argparse.ArgumentParser(
        description="Plain LLM demo (no tools / weather / MCP).",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default="Explain what an LLM application is in two sentences.",
        help="Prompt to send to the model",
    )
    return parser


def run(prompt: str) -> str:
    """Load settings, call the LLM, and return the response text."""
    settings = get_settings()
    client = LLMClient(settings)
    return client.complete(prompt, system_prompt=DEFAULT_SYSTEM_PROMPT)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        reply = run(args.prompt)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 1
    except LLMClientError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 1

    print(reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
