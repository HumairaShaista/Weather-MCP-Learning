"""Stage 3: MCP server exposing live weather via the existing weather client.

Uses the official ``mcp`` Python SDK (v2 ``MCPServer`` API) over stdio transport.
No LLM calls and no duplicated Open-Meteo integration.
"""

from __future__ import annotations

from typing import Annotated

from mcp.server import MCPServer
from pydantic import BaseModel, Field

from app.weather_client import (
    AmbiguousLocationError,
    InvalidWeatherResponseError,
    LocationNotFoundError,
    WeatherClientError,
    WeatherProviderUnavailableError,
    WeatherResult,
    get_current_weather as fetch_current_weather,
)

SERVER_NAME = "weather-learning-server"

mcp = MCPServer(
    SERVER_NAME,
    title="Weather Learning Server",
    instructions=(
        "Exposes live current-weather capabilities backed by Open-Meteo. "
        "Use get_current_weather for real-time conditions. "
        "This server provides tools only; it does not run an LLM or hold a conversation."
    ),
)


class WeatherUnits(BaseModel):
    """Units accompanying numeric weather fields."""

    temperature: str = Field(description="Unit for temperature values, e.g. °C")
    wind_speed: str | None = Field(
        default=None,
        description="Unit for wind speed when wind_speed is present, e.g. km/h",
    )
    apparent_temperature: str | None = Field(
        default=None,
        description="Unit for apparent temperature when that value is present",
    )


class GetCurrentWeatherResult(BaseModel):
    """Structured current-weather payload returned by the MCP tool."""

    resolved_location: str = Field(description="Canonical place name from geocoding")
    region: str | None = Field(
        default=None,
        description="Administrative region / state when available",
    )
    country: str = Field(description="Country name")
    latitude: float
    longitude: float
    temperature: float
    apparent_temperature: float | None = Field(
        default=None,
        description="Apparent (feels-like) temperature when the provider returns it",
    )
    condition: str = Field(description="Human-readable weather condition")
    wind_speed: float | None = None
    observation_time: str = Field(description="Observation timestamp from the provider")
    timezone: str
    units: WeatherUnits


GetCurrentWeatherResult.model_rebuild()


def weather_result_to_tool_payload(result: WeatherResult) -> GetCurrentWeatherResult:
    """Map an internal ``WeatherResult`` to the MCP tool's public schema."""
    loc = result.location
    cur = result.current
    return GetCurrentWeatherResult(
        resolved_location=loc.name,
        region=loc.admin_region,
        country=loc.country,
        latitude=loc.latitude,
        longitude=loc.longitude,
        temperature=cur.temperature,
        apparent_temperature=cur.apparent_temperature,
        condition=cur.condition,
        wind_speed=cur.wind_speed,
        observation_time=cur.observed_at,
        timezone=cur.timezone,
        units=WeatherUnits(
            temperature=cur.temperature_unit,
            wind_speed=cur.wind_speed_unit,
            apparent_temperature=cur.apparent_temperature_unit,
        ),
    )


def _safe_tool_error(exc: BaseException) -> Exception:
    """Convert domain failures into safe tool errors (no secrets / stack traces)."""
    if isinstance(exc, LocationNotFoundError):
        return ValueError(str(exc))
    if isinstance(exc, AmbiguousLocationError):
        candidates = "; ".join(exc.candidates[:5]) if exc.candidates else "none"
        return ValueError(
            f"{exc}. Candidates: {candidates}. "
            "Retry with state_or_region and/or country."
        )
    if isinstance(exc, WeatherProviderUnavailableError):
        return RuntimeError(
            "Weather provider is temporarily unavailable. Please try again later."
        )
    if isinstance(exc, InvalidWeatherResponseError):
        return RuntimeError(
            "Weather provider returned an invalid response. Please try again later."
        )
    if isinstance(exc, WeatherClientError):
        return RuntimeError("Weather lookup failed. Please try again later.")
    if isinstance(exc, ValueError):
        return ValueError(str(exc))
    return RuntimeError("Unexpected weather tool failure. Please try again later.")


@mcp.tool(
    name="get_current_weather",
    title="Get current weather",
)
async def get_current_weather(
    city: Annotated[
        str,
        Field(description="City or place name to look up (required)."),
    ],
    state_or_region: Annotated[
        str | None,
        Field(
            description=(
                "Optional state or first-level administrative region used to "
                "disambiguate the city (for example 'California' or 'Illinois')."
            ),
        ),
    ] = None,
    country: Annotated[
        str | None,
        Field(
            description=(
                "Optional country name or ISO-3166-1 alpha-2 code "
                "(for example 'United States' or 'US')."
            ),
        ),
    ] = None,
) -> GetCurrentWeatherResult:
    """Get live/current weather for a city.

    This tool returns real-time current conditions from the Open-Meteo weather
    provider (not a forecast summary and not model-invented weather). Provide a
    city name; optionally add state_or_region and/or country when the city name
    is ambiguous. The response includes the resolved location, coordinates,
    temperature, condition, wind, observation time, timezone, and units.
    """
    try:
        result = await fetch_current_weather(
            city,
            state_or_region=state_or_region,
            country=country,
        )
    except Exception as exc:  # noqa: BLE001 - convert to safe MCP tool errors
        raise _safe_tool_error(exc) from None

    return weather_result_to_tool_payload(result)


def main() -> None:
    """Run the MCP server over stdio (local learning POC transport)."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
