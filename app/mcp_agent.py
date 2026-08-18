"""Stage 4B: OpenAI Responses agent that discovers and invokes MCP tools.

Flow:

    user question
      → connect MCP server (stdio)
      → list_tools (discovery)
      → translate MCP tools → OpenAI Responses function tools
      → Responses API (model may request tools)
      → validate + execute via MCP
      → submit function_call_output
      → final textual answer

No keyword routing and no hardcoded get_current_weather calls.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from typing import Any

from mcp import Client, MCPError
from mcp.client.stdio import stdio_client
from mcp.types import Tool
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)
from openai.types.responses import Response, ResponseFunctionToolCall

from app.basic_mcp_client import (
    McpConnectionError,
    McpSessionError,
    McpTimeoutError,
    build_stdio_server_parameters,
)
from app.config import ConfigurationError, Settings, get_settings

logger = logging.getLogger("mcp_agent")

DEFAULT_MCP_TIMEOUT_SECONDS = 60.0
DEFAULT_LLM_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_TOOL_ITERATIONS = 5

AGENT_INSTRUCTIONS = (
    "You are a helpful assistant with access to optional tools discovered at runtime. "
    "Use a tool only when it is necessary to answer the user's question with live or "
    "external data that you do not already know. "
    "For general knowledge, definitions, and explanations, answer directly without tools. "
    "Never invent live weather observations. "
    "Never attempt to run code, shell commands, browse arbitrary URLs, or access files."
)


class AgentError(Exception):
    """Base error for the Stage 4B MCP agent."""


class AgentLLMError(AgentError):
    """The OpenAI Responses API request failed."""


class AgentToolValidationError(AgentError):
    """A model-requested tool call failed validation."""


class AgentIterationLimitError(AgentError):
    """The agent exceeded the allowed number of tool-call rounds."""


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for the MCP agent."""
    parser = argparse.ArgumentParser(
        description=(
            "Stage 4B: OpenAI Responses agent that discovers MCP tools and may "
            "invoke them. No hardcoded weather routing."
        ),
    )
    parser.add_argument(
        "question",
        help="Natural-language user question",
    )
    parser.add_argument(
        "--max-tool-iterations",
        type=int,
        default=DEFAULT_MAX_TOOL_ITERATIONS,
        help=f"Maximum tool-call rounds (default: {DEFAULT_MAX_TOOL_ITERATIONS})",
    )
    parser.add_argument(
        "--mcp-timeout",
        type=float,
        default=DEFAULT_MCP_TIMEOUT_SECONDS,
        help=f"MCP read timeout seconds (default: {DEFAULT_MCP_TIMEOUT_SECONDS})",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=DEFAULT_LLM_TIMEOUT_SECONDS,
        help=f"LLM request timeout seconds (default: {DEFAULT_LLM_TIMEOUT_SECONDS})",
    )
    return parser


def configure_logging() -> None:
    """Configure concise agent logs on stderr (never log secrets)."""
    if logger.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[mcp-agent] %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def mcp_tools_to_openai_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    """Translate MCP tool definitions into OpenAI Responses function tools."""
    openai_tools: list[dict[str, Any]] = []
    for tool in tools:
        parameters = dict(tool.input_schema or {"type": "object", "properties": {}})
        # Responses function tools expect a JSON Schema object.
        if parameters.get("type") != "object":
            parameters = {
                "type": "object",
                "properties": {"value": parameters},
                "additionalProperties": True,
            }
        parameters.setdefault("additionalProperties", True)
        openai_tools.append(
            {
                "type": "function",
                "name": tool.name,
                "description": (tool.description or "").strip() or tool.name,
                "parameters": parameters,
                "strict": False,
            }
        )
    return openai_tools


def extract_function_calls(response: Response) -> list[ResponseFunctionToolCall]:
    """Return all function_call items from a Responses API output list."""
    calls: list[ResponseFunctionToolCall] = []
    for item in response.output:
        if getattr(item, "type", None) == "function_call":
            calls.append(item)  # type: ignore[arg-type]
    return calls


def parse_tool_arguments(raw_arguments: str) -> dict[str, Any]:
    """Parse and validate model-produced JSON tool arguments."""
    try:
        parsed = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as exc:
        raise AgentToolValidationError(
            f"Model produced invalid JSON tool arguments: {exc.msg}"
        ) from None
    if not isinstance(parsed, dict):
        raise AgentToolValidationError(
            "Tool arguments must be a JSON object."
        )
    # Reject nested execution-style payloads the model might invent.
    forbidden = {"__python__", "code", "shell", "command", "url", "path", "filename"}
    overlap = forbidden.intersection(parsed)
    if overlap:
        raise AgentToolValidationError(
            f"Tool arguments contain forbidden keys: {sorted(overlap)}"
        )
    return parsed


def serialize_mcp_tool_result(result: Any) -> str:
    """Serialize an MCP CallToolResult for Responses function_call_output.

    Prefers structured_content so the model sees typed JSON rather than a
    prematurely flattened string.
    """
    if getattr(result, "is_error", False):
        texts: list[str] = []
        for block in getattr(result, "content", []) or []:
            text = getattr(block, "text", None)
            if text:
                texts.append(text)
        payload = {
            "ok": False,
            "error": texts[0] if texts else "MCP tool returned an error.",
        }
        return json.dumps(payload)

    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return json.dumps({"ok": True, "result": structured})

    texts = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            texts.append(text)
    return json.dumps({"ok": True, "result": texts[0] if len(texts) == 1 else texts})


def create_openai_client(settings: Settings, *, timeout: float) -> OpenAI:
    """Build an official OpenAI SDK client (Responses API capable)."""
    return OpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=timeout,
    )


def call_responses_api(
    openai_client: OpenAI,
    *,
    model: str,
    input_payload: Any,
    tools: list[dict[str, Any]],
    previous_response_id: str | None = None,
) -> Response:
    """Invoke ``client.responses.create`` with safe error mapping."""
    kwargs: dict[str, Any] = {
        "model": model,
        "input": input_payload,
        "instructions": AGENT_INSTRUCTIONS,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0,
    }
    if previous_response_id:
        kwargs["previous_response_id"] = previous_response_id

    try:
        return openai_client.responses.create(**kwargs)
    except APITimeoutError as exc:
        raise AgentLLMError("Timed out waiting for the language model.") from exc
    except RateLimitError as exc:
        raise AgentLLMError("Language model rate limit exceeded. Try again shortly.") from exc
    except APIConnectionError as exc:
        raise AgentLLMError(
            "Failed to connect to the language model server. "
            "Check LLM_BASE_URL / that Ollama (or OpenAI) is running."
        ) from exc
    except APIStatusError as exc:
        # Never include request headers / API key material.
        raise AgentLLMError(
            f"Language model returned HTTP {exc.status_code}."
        ) from exc
    except APIError as exc:
        raise AgentLLMError("Language model API error.") from exc


async def execute_mcp_tool(
    mcp_client: Client[Any],
    *,
    allowed_tools: dict[str, Tool],
    name: str,
    arguments: dict[str, Any],
) -> Any:
    """Validate and execute one MCP tool call discovered at runtime."""
    if name not in allowed_tools:
        raise AgentToolValidationError(
            f"Rejected unknown tool name {name!r}. "
            f"Allowed tools: {sorted(allowed_tools)}"
        )

    started = time.perf_counter()
    logger.info(
        "tool_call start name=%s arguments=%s",
        name,
        json.dumps(arguments, sort_keys=True),
    )
    try:
        result = await mcp_client.call_tool(name, arguments)
    except MCPError as exc:
        duration_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "tool_call outcome=protocol_error name=%s duration_ms=%s",
            name,
            duration_ms,
        )
        raise AgentError(f"MCP protocol error while calling {name!r}.") from exc
    except Exception as exc:  # noqa: BLE001
        duration_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "tool_call outcome=failure name=%s duration_ms=%s",
            name,
            duration_ms,
        )
        raise AgentError(f"Failed to execute MCP tool {name!r}.") from exc

    duration_ms = int((time.perf_counter() - started) * 1000)
    outcome = "error" if result.is_error else "success"
    logger.info(
        "tool_call outcome=%s name=%s duration_ms=%s",
        outcome,
        name,
        duration_ms,
    )
    return result


async def run_agent_loop(
    *,
    question: str,
    mcp_client: Client[Any],
    openai_client: OpenAI,
    model: str,
    max_tool_iterations: int,
) -> str:
    """Discover MCP tools and run the Responses API tool loop."""
    if max_tool_iterations < 1:
        raise ValueError("max_tool_iterations must be >= 1")

    listed = await mcp_client.list_tools()
    discovered = list(listed.tools)
    allowed = {tool.name: tool for tool in discovered}
    openai_tools = mcp_tools_to_openai_tools(discovered)

    logger.info(
        "mcp_tools_discovered count=%s names=%s",
        len(discovered),
        [tool.name for tool in discovered],
    )
    for tool in discovered:
        logger.info(
            "mcp_tool name=%s description=%s",
            tool.name,
            (tool.description or "").splitlines()[0] if tool.description else "",
        )

    if not openai_tools:
        logger.info("no_tools_available; model will answer without tools")

    response = call_responses_api(
        openai_client,
        model=model,
        input_payload=question,
        tools=openai_tools,
    )
    logger.info(
        "llm_response id=%s output_types=%s",
        response.id,
        [getattr(item, "type", "?") for item in response.output],
    )

    for iteration in range(1, max_tool_iterations + 1):
        function_calls = extract_function_calls(response)
        if not function_calls:
            final_text = (response.output_text or "").strip()
            if not final_text:
                raise AgentLLMError("Model returned an empty final response.")
            logger.info(
                "final_response_without_tools iteration=%s chars=%s",
                iteration,
                len(final_text),
            )
            return final_text

        logger.info(
            "model_requested_tools iteration=%s count=%s names=%s",
            iteration,
            len(function_calls),
            [call.name for call in function_calls],
        )

        tool_outputs: list[dict[str, Any]] = []
        for call in function_calls:
            arguments = parse_tool_arguments(call.arguments)
            mcp_result = await execute_mcp_tool(
                mcp_client,
                allowed_tools=allowed,
                name=call.name,
                arguments=arguments,
            )
            tool_outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": serialize_mcp_tool_result(mcp_result),
                }
            )

        response = call_responses_api(
            openai_client,
            model=model,
            input_payload=tool_outputs,
            tools=openai_tools,
            previous_response_id=response.id,
        )
        logger.info(
            "llm_response_after_tools id=%s output_types=%s",
            response.id,
            [getattr(item, "type", "?") for item in response.output],
        )

    raise AgentIterationLimitError(
        f"Exceeded maximum tool-call iterations ({max_tool_iterations})."
    )


async def run(
    question: str,
    *,
    settings: Settings | None = None,
    max_tool_iterations: int = DEFAULT_MAX_TOOL_ITERATIONS,
    mcp_timeout: float = DEFAULT_MCP_TIMEOUT_SECONDS,
    llm_timeout: float = DEFAULT_LLM_TIMEOUT_SECONDS,
) -> str:
    """Connect to MCP over stdio and answer ``question`` via the Responses agent loop."""
    if not question or not question.strip():
        raise ValueError("question must be a non-empty string")

    configure_logging()
    resolved = settings or get_settings()
    openai_client = create_openai_client(resolved, timeout=llm_timeout)
    params = build_stdio_server_parameters()

    logger.info("connecting_mcp_server transport=stdio")
    try:
        async with Client(
            stdio_client(params),
            read_timeout_seconds=mcp_timeout,
        ) as mcp_client:
            if mcp_client.server_info is not None:
                logger.info(
                    "mcp_session_ready server=%s protocol=%s",
                    mcp_client.server_info.name,
                    mcp_client.protocol_version,
                )
            answer = await run_agent_loop(
                question=question.strip(),
                mcp_client=mcp_client,
                openai_client=openai_client,
                model=resolved.llm_model,
                max_tool_iterations=max_tool_iterations,
            )
    except (McpConnectionError, McpSessionError, McpTimeoutError):
        raise
    except MCPError as exc:
        raise McpSessionError("MCP session/protocol failure.") from exc
    except TimeoutError as exc:
        raise McpTimeoutError("Timed out talking to the MCP server.") from exc
    except AgentError:
        raise
    except OSError as exc:
        raise McpConnectionError("Failed to launch or connect to the MCP server.") from exc

    logger.info("mcp_session_closed")
    return answer


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        answer = asyncio.run(
            run(
                args.question,
                max_tool_iterations=args.max_tool_iterations,
                mcp_timeout=args.mcp_timeout,
                llm_timeout=args.llm_timeout,
            )
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 1
    except McpTimeoutError as exc:
        print(f"Timeout: {exc}", file=sys.stderr)
        return 1
    except McpConnectionError as exc:
        print(f"Connection error: {exc}", file=sys.stderr)
        return 1
    except McpSessionError as exc:
        print(f"MCP session error: {exc}", file=sys.stderr)
        return 1
    except AgentToolValidationError as exc:
        print(f"Tool validation error: {exc}", file=sys.stderr)
        return 1
    except AgentIterationLimitError as exc:
        print(f"Agent limit: {exc}", file=sys.stderr)
        return 1
    except AgentLLMError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 1
    except AgentError as exc:
        print(f"Agent error: {exc}", file=sys.stderr)
        return 1

    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
