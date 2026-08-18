"""Stage 4A: basic MCP client that connects to the local weather MCP server.

Architecture (no LLM):

    basic_mcp_client
        → list_tools
        → get_current_weather   (invoked explicitly by this app)
        → MCP server (stdio)
        → Open-Meteo

The LLM has not yet chosen the tool; this client hardcodes the call.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import Client, MCPError, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

DEFAULT_READ_TIMEOUT_SECONDS = 60.0
WEATHER_TOOL_NAME = "get_current_weather"


class BasicMcpClientError(Exception):
    """Base error for the Stage 4A MCP client application."""


class McpConnectionError(BasicMcpClientError):
    """Failed to launch or connect to the MCP server subprocess."""


class McpSessionError(BasicMcpClientError):
    """MCP session initialization or protocol failure."""


class McpTimeoutError(BasicMcpClientError):
    """Timed out waiting for the MCP server."""


class McpToolError(BasicMcpClientError):
    """The MCP tool call failed or returned ``is_error=True``."""


def project_root() -> Path:
    """Return the repository root (parent of the ``app`` package)."""
    return Path(__file__).resolve().parent.parent


def build_stdio_server_parameters(
    *,
    python_executable: str | None = None,
    root: Path | None = None,
) -> StdioServerParameters:
    """Build stdio launch parameters for ``python -m app.mcp_server``."""
    root_path = root or project_root()
    command = python_executable or sys.executable
    # stdio children get a minimal env allow-list; pass PYTHONPATH explicitly.
    env = {
        "PYTHONPATH": str(root_path),
    }
    # Preserve PATH so the chosen interpreter's dynamic linker / deps still work.
    if path := os.environ.get("PATH"):
        env["PATH"] = path
    return StdioServerParameters(
        command=command,
        args=["-m", "app.mcp_server"],
        cwd=str(root_path),
        env=env,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the basic MCP client."""
    parser = argparse.ArgumentParser(
        description=(
            "Stage 4A: connect to the local weather MCP server over stdio, "
            "list tools, then explicitly call get_current_weather (no LLM)."
        ),
    )
    parser.add_argument(
        "city",
        help='City name passed to get_current_weather (example: "San Francisco")',
    )
    parser.add_argument(
        "--state",
        "--region",
        dest="state_or_region",
        default=None,
        help="Optional state or administrative region",
    )
    parser.add_argument(
        "--country",
        default=None,
        help="Optional country name or ISO-3166-1 alpha-2 code",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_READ_TIMEOUT_SECONDS,
        help=f"MCP read timeout in seconds (default: {DEFAULT_READ_TIMEOUT_SECONDS})",
    )
    return parser


def format_tool(tool: Tool) -> str:
    """Render one discovered tool for terminal output."""
    schema = tool.input_schema or {}
    schema_text = json.dumps(schema, indent=2, sort_keys=True)
    lines = [
        f"Name: {tool.name}",
        f"Description: {(tool.description or '').strip() or '(none)'}",
        "Input schema:",
        schema_text,
    ]
    return "\n".join(lines)


def format_structured_result(result: CallToolResult) -> str:
    """Render the structured tool payload (fallback to text content)."""
    if result.structured_content is not None:
        return json.dumps(result.structured_content, indent=2, sort_keys=True)
    texts: list[str] = []
    for block in result.content:
        if isinstance(block, TextContent):
            texts.append(block.text)
    if texts:
        return "\n".join(texts)
    return json.dumps({"content": [block.model_dump() for block in result.content]}, indent=2)


def build_weather_arguments(
    city: str,
    *,
    state_or_region: str | None = None,
    country: str | None = None,
) -> dict[str, str]:
    """Build MCP tool arguments for ``get_current_weather``."""
    if not city or not city.strip():
        raise ValueError("city must be a non-empty string")
    arguments: dict[str, str] = {"city": city.strip()}
    if state_or_region and state_or_region.strip():
        arguments["state_or_region"] = state_or_region.strip()
    if country and country.strip():
        arguments["country"] = country.strip()
    return arguments


async def list_and_print_tools(client: Client[Any]) -> ListToolsResult:
    """List MCP tools and print name / description / input schema for each."""
    listed = await client.list_tools()
    print("=== Discovered MCP tools ===")
    if not listed.tools:
        print("(no tools)")
    for index, tool in enumerate(listed.tools, start=1):
        print(f"\n--- Tool {index} ---")
        print(format_tool(tool))
    print()
    return listed


async def call_current_weather(
    client: Client[Any],
    city: str,
    *,
    state_or_region: str | None = None,
    country: str | None = None,
) -> CallToolResult:
    """Explicitly invoke ``get_current_weather`` (not chosen by an LLM)."""
    arguments = build_weather_arguments(
        city,
        state_or_region=state_or_region,
        country=country,
    )
    result = await client.call_tool(WEATHER_TOOL_NAME, arguments)
    if result.is_error:
        message = format_structured_result(result)
        raise McpToolError(f"Tool {WEATHER_TOOL_NAME!r} failed:\n{message}")
    return result


def _map_transport_error(exc: BaseException) -> BasicMcpClientError:
    """Convert low-level failures into domain client errors."""
    name = type(exc).__name__
    message = str(exc) or name
    lowered = message.casefold()
    if "timeout" in name.casefold() or "timeout" in lowered:
        return McpTimeoutError(f"Timed out talking to the MCP server: {message}")
    if isinstance(exc, MCPError):
        return McpSessionError(f"MCP protocol error: {message}")
    if isinstance(exc, (ConnectionError, OSError, BrokenPipeError)):
        return McpConnectionError(f"Failed to connect to the MCP server: {message}")
    return McpConnectionError(f"MCP connection failed: {message}")


async def run_with_client(
    client: Client[Any],
    city: str,
    *,
    state_or_region: str | None = None,
    country: str | None = None,
) -> CallToolResult:
    """Run list-tools + explicit weather call against an already-opened client."""
    try:
        if client.server_info is not None:
            print(
                f"Connected to MCP server: {client.server_info.name}"
                + (f" ({client.server_info.title})" if client.server_info.title else "")
            )
        if client.protocol_version:
            print(f"Protocol version: {client.protocol_version}")
        print()

        await list_and_print_tools(client)
        print(
            "=== Invoking tool explicitly "
            f"(application-controlled, not LLM-chosen): {WEATHER_TOOL_NAME} ==="
        )
        result = await call_current_weather(
            client,
            city,
            state_or_region=state_or_region,
            country=country,
        )
        print("\n=== Structured MCP tool result ===")
        print(format_structured_result(result))
        return result
    except BasicMcpClientError:
        raise
    except MCPError as exc:
        raise McpSessionError(f"MCP protocol error: {exc}") from exc
    except TimeoutError as exc:
        raise McpTimeoutError(f"Timed out talking to the MCP server: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - map unexpected transport failures
        # Tool failures are already raised as McpToolError above.
        if isinstance(exc, BasicMcpClientError):
            raise
        mapped = _map_transport_error(exc)
        raise mapped from exc


async def run(
    city: str,
    *,
    state_or_region: str | None = None,
    country: str | None = None,
    timeout_seconds: float = DEFAULT_READ_TIMEOUT_SECONDS,
    server_parameters: StdioServerParameters | None = None,
) -> CallToolResult:
    """Launch the local MCP server over stdio, discover tools, call weather."""
    params = server_parameters or build_stdio_server_parameters()
    try:
        async with Client(
            stdio_client(params),
            read_timeout_seconds=timeout_seconds,
        ) as client:
            # Exiting this block cleanly closes the MCP session and child process.
            return await run_with_client(
                client,
                city,
                state_or_region=state_or_region,
                country=country,
            )
    except BasicMcpClientError:
        raise
    except MCPError as exc:
        raise McpSessionError(f"MCP initialization/protocol error: {exc}") from exc
    except TimeoutError as exc:
        raise McpTimeoutError(f"Timed out connecting to the MCP server: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - wrap spawn/connect failures
        raise _map_transport_error(exc) from exc


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        asyncio.run(
            run(
                args.city,
                state_or_region=args.state_or_region,
                country=args.country,
                timeout_seconds=args.timeout,
            )
        )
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
        print(f"Session/protocol error: {exc}", file=sys.stderr)
        return 1
    except McpToolError as exc:
        print(f"Tool error: {exc}", file=sys.stderr)
        return 1
    except BasicMcpClientError as exc:
        print(f"MCP client error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
