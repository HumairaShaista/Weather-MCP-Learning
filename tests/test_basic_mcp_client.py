"""Tests for Stage 4A basic MCP client (no uncontrolled subprocess launches)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from mcp import Client
from mcp.types import CallToolResult, TextContent, Tool

from app import mcp_server
from app.basic_mcp_client import (
    McpToolError,
    build_parser,
    build_stdio_server_parameters,
    build_weather_arguments,
    call_current_weather,
    format_structured_result,
    format_tool,
    list_and_print_tools,
    main,
    project_root,
    run_with_client,
)
from app.mcp_server import mcp
from app.weather_client import (
    CurrentWeather,
    Location,
    LocationNotFoundError,
    WeatherResult,
)


def _sample_weather() -> WeatherResult:
    return WeatherResult(
        location=Location(
            name="San Francisco",
            latitude=37.7749,
            longitude=-122.4194,
            admin_region="California",
            country="United States",
            country_code="US",
            timezone="America/Los_Angeles",
        ),
        current=CurrentWeather(
            temperature=18.0,
            temperature_unit="°C",
            apparent_temperature=17.0,
            apparent_temperature_unit="°C",
            wind_speed=10.0,
            wind_speed_unit="km/h",
            weather_code=2,
            condition="Partly cloudy",
            observed_at="2026-08-12T12:00",
            timezone="America/Los_Angeles",
        ),
    )


def test_build_parser_requires_city() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_build_weather_arguments() -> None:
    assert build_weather_arguments("San Francisco") == {"city": "San Francisco"}
    assert build_weather_arguments(
        " Springfield ",
        state_or_region=" Illinois ",
        country=" US ",
    ) == {
        "city": "Springfield",
        "state_or_region": "Illinois",
        "country": "US",
    }
    with pytest.raises(ValueError, match="non-empty"):
        build_weather_arguments("  ")


def test_build_stdio_server_parameters_targets_mcp_module() -> None:
    params = build_stdio_server_parameters(python_executable="/usr/bin/python3")
    assert params.command == "/usr/bin/python3"
    assert params.args == ["-m", "app.mcp_server"]
    assert params.cwd == str(project_root())
    assert params.env is not None
    assert params.env["PYTHONPATH"] == str(project_root())


def test_format_tool_includes_name_description_schema() -> None:
    tool = Tool(
        name="get_current_weather",
        description="Get live/current weather for a city.",
        input_schema={
            "type": "object",
            "required": ["city"],
            "properties": {"city": {"type": "string"}},
        },
    )
    text = format_tool(tool)
    assert "Name: get_current_weather" in text
    assert "Get live/current weather" in text
    assert '"city"' in text


def test_format_structured_result_prefers_structured_content() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text="ignored")],
        structured_content={"resolved_location": "San Francisco", "temperature": 18.0},
        is_error=False,
    )
    text = format_structured_result(result)
    payload = json.loads(text)
    assert payload["resolved_location"] == "San Francisco"
    assert payload["temperature"] == 18.0


@pytest.mark.asyncio
async def test_list_and_call_with_in_memory_server(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def fake_fetch(
        city: str,
        state_or_region: str | None = None,
        country: str | None = None,
    ) -> WeatherResult:
        assert city == "San Francisco"
        return _sample_weather()

    monkeypatch.setattr(mcp_server, "fetch_current_weather", fake_fetch)

    async with Client(mcp, raise_exceptions=True) as client:
        result = await run_with_client(client, "San Francisco")

    captured = capsys.readouterr()
    assert "get_current_weather" in captured.out
    assert "Input schema:" in captured.out
    assert "application-controlled, not LLM-chosen" in captured.out
    assert result.is_error is False
    assert result.structured_content is not None
    assert result.structured_content["resolved_location"] == "San Francisco"


@pytest.mark.asyncio
async def test_call_current_weather_raises_on_tool_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_fetch(*_args: object, **_kwargs: object) -> WeatherResult:
        raise LocationNotFoundError("No location found for 'Atlantis'.")

    monkeypatch.setattr(mcp_server, "fetch_current_weather", fake_fetch)

    async with Client(mcp, raise_exceptions=True) as client:
        with pytest.raises(McpToolError, match="failed"):
            await call_current_weather(client, "Atlantis")


@pytest.mark.asyncio
async def test_list_and_print_tools_empty(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class FakeClient:
        async def list_tools(self) -> SimpleNamespace:
            return SimpleNamespace(tools=[])

    await list_and_print_tools(FakeClient())  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert "(no tools)" in captured.out


def test_main_reports_tool_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def boom(*_args: object, **_kwargs: object) -> CallToolResult:
        raise McpToolError("tool blew up")

    monkeypatch.setattr("app.basic_mcp_client.run", boom)
    exit_code = main(["Atlantis"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Tool error" in captured.err
