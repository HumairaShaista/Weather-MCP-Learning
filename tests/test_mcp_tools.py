"""Tests for Stage 3 MCP weather tools (mocked weather client; no live Open-Meteo)."""

from __future__ import annotations

import pytest
from mcp import Client

from app import mcp_server
from app.mcp_server import SERVER_NAME, mcp
from app.weather_client import (
    CurrentWeather,
    Location,
    LocationNotFoundError,
    WeatherProviderUnavailableError,
    WeatherResult,
)


def _sample_weather_result() -> WeatherResult:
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
            apparent_temperature=17.2,
            apparent_temperature_unit="°C",
            humidity=72.0,
            humidity_unit="%",
            wind_speed=14.0,
            wind_speed_unit="km/h",
            weather_code=2,
            condition="Partly cloudy",
            observed_at="2026-08-07T12:00",
            timezone="America/Los_Angeles",
        ),
    )


@pytest.mark.asyncio
async def test_server_name_and_tool_registration() -> None:
    assert SERVER_NAME == "weather-learning-server"
    tools = await mcp.list_tools()
    names = {tool.name for tool in tools}
    assert "get_current_weather" in names

    tool = next(t for t in tools if t.name == "get_current_weather")
    assert tool.description is not None
    assert "live" in tool.description.lower() or "current" in tool.description.lower()
    assert tool.input_schema is not None
    props = tool.input_schema.get("properties", {})
    assert "city" in props
    assert "state_or_region" in props
    assert "country" in props
    assert "city" in tool.input_schema.get("required", [])


@pytest.mark.asyncio
async def test_get_current_weather_tool_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _sample_weather_result()

    async def fake_fetch(
        city: str,
        state_or_region: str | None = None,
        country: str | None = None,
    ) -> WeatherResult:
        assert city == "San Francisco"
        assert state_or_region == "California"
        assert country == "US"
        return sample

    monkeypatch.setattr(mcp_server, "fetch_current_weather", fake_fetch)

    async with Client(mcp, raise_exceptions=True) as client:
        result = await client.call_tool(
            "get_current_weather",
            {
                "city": "San Francisco",
                "state_or_region": "California",
                "country": "US",
            },
        )

    assert result.is_error is False
    assert result.structured_content is not None
    payload = result.structured_content
    assert payload["resolved_location"] == "San Francisco"
    assert payload["region"] == "California"
    assert payload["country"] == "United States"
    assert payload["latitude"] == pytest.approx(37.7749)
    assert payload["longitude"] == pytest.approx(-122.4194)
    assert payload["temperature"] == pytest.approx(18.0)
    assert payload["apparent_temperature"] == pytest.approx(17.2)
    assert payload["condition"] == "Partly cloudy"
    assert payload["wind_speed"] == pytest.approx(14.0)
    assert payload["observation_time"] == "2026-08-07T12:00"
    assert payload["timezone"] == "America/Los_Angeles"
    assert payload["units"]["temperature"] == "°C"
    assert payload["units"]["wind_speed"] == "km/h"
    assert payload["units"]["apparent_temperature"] == "°C"


@pytest.mark.asyncio
async def test_get_current_weather_location_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_fetch(*_args: object, **_kwargs: object) -> WeatherResult:
        raise LocationNotFoundError("No location found for 'Atlantis'.")

    monkeypatch.setattr(mcp_server, "fetch_current_weather", fake_fetch)

    async with Client(mcp, raise_exceptions=True) as client:
        result = await client.call_tool(
            "get_current_weather",
            {"city": "Atlantis"},
        )

    assert result.is_error is True
    text = result.content[0].text if result.content else ""
    assert "No location found" in text
    assert "Traceback" not in text


@pytest.mark.asyncio
async def test_get_current_weather_provider_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_fetch(*_args: object, **_kwargs: object) -> WeatherResult:
        raise WeatherProviderUnavailableError("Timed out while contacting provider.")

    monkeypatch.setattr(mcp_server, "fetch_current_weather", fake_fetch)

    async with Client(mcp, raise_exceptions=True) as client:
        result = await client.call_tool(
            "get_current_weather",
            {"city": "Berlin"},
        )

    assert result.is_error is True
    text = result.content[0].text if result.content else ""
    assert "temporarily unavailable" in text.lower()
    # Internal provider detail / stack traces must not leak.
    assert "Timed out while contacting provider" not in text
    assert "Traceback" not in text
