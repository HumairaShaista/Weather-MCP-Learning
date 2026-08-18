"""Tests for the Open-Meteo weather client (all HTTP mocked)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.weather_client import (
    AmbiguousLocationError,
    InvalidWeatherResponseError,
    LocationNotFoundError,
    WeatherClient,
    WeatherProviderUnavailableError,
    weather_condition_from_code,
)


def _geocode_berlin() -> dict[str, Any]:
    return {
        "results": [
            {
                "id": 2950159,
                "name": "Berlin",
                "latitude": 52.52437,
                "longitude": 13.41053,
                "country_code": "DE",
                "timezone": "Europe/Berlin",
                "country": "Germany",
                "admin1": "Berlin",
            }
        ]
    }


def _geocode_springfield_ambiguous() -> dict[str, Any]:
    return {
        "results": [
            {
                "id": 1,
                "name": "Springfield",
                "latitude": 39.78,
                "longitude": -89.64,
                "country_code": "US",
                "timezone": "America/Chicago",
                "country": "United States",
                "admin1": "Illinois",
            },
            {
                "id": 2,
                "name": "Springfield",
                "latitude": 37.21,
                "longitude": -93.29,
                "country_code": "US",
                "timezone": "America/Chicago",
                "country": "United States",
                "admin1": "Missouri",
            },
        ]
    }


def _forecast_berlin() -> dict[str, Any]:
    return {
        "latitude": 52.52,
        "longitude": 13.41,
        "timezone": "Europe/Berlin",
        "current": {
            "time": "2026-08-07T12:00",
            "interval": 900,
            "temperature_2m": 22.5,
            "apparent_temperature": 21.0,
            "relative_humidity_2m": 55,
            "weather_code": 2,
            "wind_speed_10m": 12.3,
        },
        "current_units": {
            "time": "iso8601",
            "interval": "seconds",
            "temperature_2m": "°C",
            "apparent_temperature": "°C",
            "relative_humidity_2m": "%",
            "weather_code": "wmo code",
            "wind_speed_10m": "km/h",
        },
    }


def _mock_client(handler: Any) -> httpx.AsyncClient:
    transport = httpx.MockTransport(handler)
    return httpx.AsyncClient(transport=transport, base_url="https://example.test")


@pytest.mark.asyncio
async def test_get_current_weather_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            assert request.url.params["name"] == "Berlin"
            # httpx URL-encodes params; spaces become %20 or +.
            assert "name=Berlin" in str(request.url)
            return httpx.Response(200, json=_geocode_berlin())
        if "api.open-meteo.com" in str(request.url):
            assert request.url.params["latitude"] == "52.52437"
            assert request.url.params["longitude"] == "13.41053"
            assert request.url.params["timezone"] == "Europe/Berlin"
            assert "temperature_2m" in request.url.params["current"]
            return httpx.Response(200, json=_forecast_berlin())
        return httpx.Response(404, json={"error": True, "reason": "unexpected URL"})

    async with WeatherClient(client=_mock_client(handler)) as client:
        result = await client.get_current_weather("Berlin")

    assert result.location.name == "Berlin"
    assert result.location.latitude == pytest.approx(52.52437)
    assert result.location.longitude == pytest.approx(13.41053)
    assert result.location.admin_region == "Berlin"
    assert result.location.country == "Germany"
    assert result.location.timezone == "Europe/Berlin"
    assert result.current.temperature == pytest.approx(22.5)
    assert result.current.temperature_unit == "°C"
    assert result.current.apparent_temperature == pytest.approx(21.0)
    assert result.current.apparent_temperature_unit == "°C"
    assert result.current.humidity == pytest.approx(55)
    assert result.current.humidity_unit == "%"
    assert result.current.wind_speed == pytest.approx(12.3)
    assert result.current.wind_speed_unit == "km/h"
    assert result.current.weather_code == 2
    assert result.current.condition == "Partly cloudy"
    assert result.current.observed_at == "2026-08-07T12:00"
    assert result.current.timezone == "Europe/Berlin"


@pytest.mark.asyncio
async def test_url_encodes_user_supplied_city() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            seen["raw"] = str(request.url)
            seen["name"] = request.url.params["name"]
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": 5128581,
                            "name": "New York",
                            "latitude": 40.71427,
                            "longitude": -74.00597,
                            "country_code": "US",
                            "timezone": "America/New_York",
                            "country": "United States",
                            "admin1": "New York",
                        }
                    ]
                },
            )
        return httpx.Response(200, json=_forecast_berlin())

    async with WeatherClient(client=_mock_client(handler)) as client:
        await client.get_current_weather("New York", state_or_region="New York")

    assert seen["name"] == "New York, New York"
    # Encoded form must appear in the request URL (space → %20 or +).
    assert "New%20York" in seen["raw"] or "New+York" in seen["raw"]


@pytest.mark.asyncio
async def test_blank_city_raises_value_error() -> None:
    async with WeatherClient(client=_mock_client(lambda _r: httpx.Response(500))) as client:
        with pytest.raises(ValueError, match="non-empty"):
            await client.get_current_weather("   ")


@pytest.mark.asyncio
async def test_location_not_found() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(200, json={})
        return httpx.Response(500, json={"error": True})

    async with WeatherClient(client=_mock_client(handler)) as client:
        with pytest.raises(LocationNotFoundError, match="No location found"):
            await client.get_current_weather("Atlantis")


@pytest.mark.asyncio
async def test_unfiltered_multi_match_uses_top_ranked_result() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(200, json=_geocode_springfield_ambiguous())
        return httpx.Response(200, json=_forecast_berlin())

    async with WeatherClient(client=_mock_client(handler)) as client:
        result = await client.get_current_weather("Springfield")

    # Open-Meteo ranking is preserved: first result wins when no filters are given.
    assert result.location.admin_region == "Illinois"


@pytest.mark.asyncio
async def test_filtered_multi_match_prefers_highest_population() -> None:
    payload = _geocode_springfield_ambiguous()
    payload["results"][0]["population"] = 1000
    payload["results"][1]["population"] = 50000

    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(200, json=payload)
        return httpx.Response(200, json=_forecast_berlin())

    async with WeatherClient(client=_mock_client(handler)) as client:
        result = await client.get_current_weather("Springfield", country="US")

    assert result.location.admin_region == "Missouri"


@pytest.mark.asyncio
async def test_ambiguous_location_when_filters_leave_multiple_without_population() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(200, json=_geocode_springfield_ambiguous())
        return httpx.Response(500, json={"error": True})

    async with WeatherClient(client=_mock_client(handler)) as client:
        with pytest.raises(AmbiguousLocationError) as exc_info:
            await client.get_current_weather("Springfield", country="US")

    assert len(exc_info.value.candidates) == 2
    assert "Illinois" in exc_info.value.candidates[0]


@pytest.mark.asyncio
async def test_disambiguates_with_state() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(200, json=_geocode_springfield_ambiguous())
        return httpx.Response(200, json=_forecast_berlin())

    async with WeatherClient(client=_mock_client(handler)) as client:
        result = await client.get_current_weather(
            "Springfield",
            state_or_region="Illinois",
            country="US",
        )

    assert result.location.admin_region == "Illinois"
    assert result.location.country_code == "US"


@pytest.mark.asyncio
async def test_malformed_forecast_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(200, json=_geocode_berlin())
        return httpx.Response(
            200,
            content=json.dumps({"current": {"temperature_2m": 20}}).encode(),
            headers={"content-type": "application/json"},
        )

    async with WeatherClient(client=_mock_client(handler)) as client:
        with pytest.raises(InvalidWeatherResponseError):
            await client.get_current_weather("Berlin")


@pytest.mark.asyncio
async def test_provider_timeout() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connection timed out")

    async with WeatherClient(client=_mock_client(handler)) as client:
        with pytest.raises(WeatherProviderUnavailableError, match="Timed out"):
            await client.get_current_weather("Berlin")


@pytest.mark.asyncio
async def test_provider_http_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    async with WeatherClient(client=_mock_client(handler)) as client:
        with pytest.raises(WeatherProviderUnavailableError, match="Failed to reach"):
            await client.get_current_weather("Berlin")


@pytest.mark.asyncio
async def test_provider_server_error_status() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": True, "reason": "unavailable"})

    async with WeatherClient(client=_mock_client(handler)) as client:
        with pytest.raises(WeatherProviderUnavailableError, match="HTTP 503"):
            await client.get_current_weather("Berlin")


def test_weather_condition_translation_centralized() -> None:
    assert weather_condition_from_code(0) == "Clear sky"
    assert weather_condition_from_code(95) == "Thunderstorm"
    assert "Unknown weather code" in weather_condition_from_code(12345)
