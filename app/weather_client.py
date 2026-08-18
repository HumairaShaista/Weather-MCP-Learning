"""Open-Meteo weather client (Stage 2A).

Resolves a city name via the Open-Meteo Geocoding API, then fetches current
conditions from the Forecast API. No LLM or MCP usage.
"""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DEFAULT_TIMEOUT = httpx.Timeout(10.0, connect=5.0)

# WMO Weather interpretation codes (WW) — single translation table.
# Source: https://open-meteo.com/en/docs
WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def weather_condition_from_code(code: int) -> str:
    """Translate a WMO weather code into a human-readable condition."""
    return WMO_WEATHER_CODES.get(code, f"Unknown weather code ({code})")


class Location(BaseModel):
    """A resolved geographic location."""

    name: str
    latitude: float
    longitude: float
    admin_region: str | None = None
    country: str
    country_code: str | None = None
    timezone: str


class CurrentWeather(BaseModel):
    """Normalized current weather observation."""

    temperature: float
    temperature_unit: str
    apparent_temperature: float | None = None
    apparent_temperature_unit: str | None = None
    humidity: float | None = None
    humidity_unit: str | None = None
    wind_speed: float | None = None
    wind_speed_unit: str | None = None
    weather_code: int
    condition: str
    observed_at: str = Field(description="Observation timestamp from the provider")
    timezone: str


class WeatherResult(BaseModel):
    """Location plus current weather for a successful lookup."""

    location: Location
    current: CurrentWeather


class WeatherClientError(Exception):
    """Base class for weather client domain errors."""


class LocationNotFoundError(WeatherClientError):
    """No matching location was found for the given search."""


class AmbiguousLocationError(WeatherClientError):
    """Multiple locations matched; the caller must disambiguate."""

    def __init__(self, message: str, candidates: list[str]) -> None:
        super().__init__(message)
        self.candidates = candidates


class WeatherProviderUnavailableError(WeatherClientError):
    """The weather provider could not be reached or returned a server error."""


class InvalidWeatherResponseError(WeatherClientError):
    """The provider response was missing required fields or malformed."""


class WeatherClient:
    """Async Open-Meteo client with geocoding + current forecast retrieval."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: httpx.Timeout | float = DEFAULT_TIMEOUT,
        geocoding_url: str = GEOCODING_URL,
        forecast_url: str = FORECAST_URL,
    ) -> None:
        self._timeout = timeout
        self._geocoding_url = geocoding_url
        self._forecast_url = forecast_url
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def aclose(self) -> None:
        """Close the underlying HTTP client when this instance owns it."""
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> WeatherClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def get_current_weather(
        self,
        city: str,
        state_or_region: str | None = None,
        country: str | None = None,
    ) -> WeatherResult:
        """Resolve ``city`` and return normalized current weather.

        Args:
            city: City or place name (required, non-blank).
            state_or_region: Optional admin region / state to narrow results.
            country: Optional country name or ISO-3166-1 alpha-2 code.

        Returns:
            A ``WeatherResult`` with location metadata and current conditions.

        Raises:
            ValueError: If ``city`` is blank.
            LocationNotFoundError: If no location matches.
            AmbiguousLocationError: If multiple locations match after filtering.
            WeatherProviderUnavailableError: On network / HTTP provider failures.
            InvalidWeatherResponseError: If provider JSON cannot be interpreted.
        """
        if not city or not city.strip():
            raise ValueError("city must be a non-empty string")

        location = await self._resolve_location(
            city.strip(),
            state_or_region=self._optional_text(state_or_region),
            country=self._optional_text(country),
        )
        current = await self._fetch_current_weather(location)
        return WeatherResult(location=location, current=current)

    @staticmethod
    def _optional_text(value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    async def _resolve_location(
        self,
        city: str,
        *,
        state_or_region: str | None,
        country: str | None,
    ) -> Location:
        # Open-Meteo accepts "City, AdminOrCountry" as a name qualifier.
        search_name = city
        if state_or_region:
            search_name = f"{city}, {state_or_region}"
        elif country and len(country) != 2:
            search_name = f"{city}, {country}"

        params: dict[str, str | int] = {
            "name": search_name,
            "count": 10,
            "language": "en",
        }
        if country and len(country) == 2:
            params["countryCode"] = country.upper()

        payload = await self._get_json(self._geocoding_url, params)
        results = payload.get("results")
        if results is None:
            # Empty search typically omits "results" entirely.
            raise LocationNotFoundError(f"No location found for '{city}'.")
        if not isinstance(results, list):
            raise InvalidWeatherResponseError(
                "Geocoding response 'results' was not a list."
            )
        if not results:
            raise LocationNotFoundError(f"No location found for '{city}'.")

        matches = [
            item
            for item in results
            if isinstance(item, dict)
            and self._matches_filters(item, state_or_region=state_or_region, country=country)
        ]
        if not matches:
            raise LocationNotFoundError(
                f"No location found for '{city}' with the given filters."
            )
        # With no caller filters, trust Open-Meteo's ranking and take the top hit.
        # With filters still leaving multiple matches, prefer the most populous place
        # when population is available; otherwise ask the caller to narrow further.
        if len(matches) > 1 and (state_or_region or country):
            with_population = [
                item
                for item in matches
                if isinstance(item.get("population"), (int, float))
            ]
            if with_population:
                matches = [
                    max(with_population, key=lambda item: float(item["population"]))
                ]
            else:
                candidates = [self._format_candidate(item) for item in matches]
                raise AmbiguousLocationError(
                    f"Multiple locations matched '{city}'. "
                    "Provide a more specific state_or_region and/or country.",
                    candidates=candidates,
                )

        return self._location_from_geocoding(matches[0])

    @staticmethod
    def _matches_filters(
        item: dict[str, Any],
        *,
        state_or_region: str | None,
        country: str | None,
    ) -> bool:
        if state_or_region:
            admin1 = str(item.get("admin1") or "")
            if state_or_region.casefold() not in admin1.casefold():
                return False
        if country:
            if len(country) == 2:
                code = str(item.get("country_code") or "")
                if code.casefold() != country.casefold():
                    return False
            else:
                country_name = str(item.get("country") or "")
                if country.casefold() not in country_name.casefold():
                    return False
        return True

    @staticmethod
    def _format_candidate(item: dict[str, Any]) -> str:
        parts = [
            str(item.get("name") or "Unknown"),
            str(item.get("admin1") or "").strip() or None,
            str(item.get("country") or "").strip() or None,
        ]
        return ", ".join(part for part in parts if part)

    def _location_from_geocoding(self, item: dict[str, Any]) -> Location:
        try:
            name = item["name"]
            latitude = float(item["latitude"])
            longitude = float(item["longitude"])
            country = item.get("country") or item.get("country_code")
            timezone = item["timezone"]
            if not country:
                raise KeyError("country")
            admin = item.get("admin1")
            admin_region = str(admin).strip() if admin else None
            country_code = item.get("country_code")
            return Location(
                name=str(name),
                latitude=latitude,
                longitude=longitude,
                admin_region=admin_region or None,
                country=str(country),
                country_code=str(country_code) if country_code else None,
                timezone=str(timezone),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidWeatherResponseError(
                "Geocoding result was missing required location fields."
            ) from exc

    async def _fetch_current_weather(self, location: Location) -> CurrentWeather:
        params: dict[str, str | float] = {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "current": (
                "temperature_2m,apparent_temperature,relative_humidity_2m,"
                "weather_code,wind_speed_10m"
            ),
            "timezone": location.timezone,
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
        }
        payload = await self._get_json(self._forecast_url, params)
        return self._current_from_forecast(payload, fallback_timezone=location.timezone)

    def _current_from_forecast(
        self,
        payload: dict[str, Any],
        *,
        fallback_timezone: str,
    ) -> CurrentWeather:
        current = payload.get("current")
        units = payload.get("current_units")
        if not isinstance(current, dict) or not isinstance(units, dict):
            raise InvalidWeatherResponseError(
                "Forecast response was missing 'current' or 'current_units'."
            )

        try:
            temperature = float(current["temperature_2m"])
            weather_code = int(current["weather_code"])
            observed_at = str(current["time"])
            temperature_unit = str(units["temperature_2m"])
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidWeatherResponseError(
                "Forecast response was missing required current-weather fields."
            ) from exc

        apparent_temperature: float | None = None
        apparent_temperature_unit: str | None = None
        if "apparent_temperature" in current:
            try:
                apparent_temperature = float(current["apparent_temperature"])
                apparent_temperature_unit = str(
                    units.get("apparent_temperature") or temperature_unit
                )
            except (TypeError, ValueError) as exc:
                raise InvalidWeatherResponseError(
                    "Forecast response had an invalid apparent temperature value."
                ) from exc

        humidity: float | None = None
        humidity_unit: str | None = None
        if "relative_humidity_2m" in current:
            try:
                humidity = float(current["relative_humidity_2m"])
                humidity_unit = str(units.get("relative_humidity_2m") or "%")
            except (TypeError, ValueError) as exc:
                raise InvalidWeatherResponseError(
                    "Forecast response had an invalid humidity value."
                ) from exc

        wind_speed: float | None = None
        wind_speed_unit: str | None = None
        if "wind_speed_10m" in current:
            try:
                wind_speed = float(current["wind_speed_10m"])
                wind_speed_unit = str(units.get("wind_speed_10m") or "km/h")
            except (TypeError, ValueError) as exc:
                raise InvalidWeatherResponseError(
                    "Forecast response had an invalid wind speed value."
                ) from exc

        timezone = str(payload.get("timezone") or fallback_timezone)

        try:
            return CurrentWeather(
                temperature=temperature,
                temperature_unit=temperature_unit,
                apparent_temperature=apparent_temperature,
                apparent_temperature_unit=apparent_temperature_unit,
                humidity=humidity,
                humidity_unit=humidity_unit,
                wind_speed=wind_speed,
                wind_speed_unit=wind_speed_unit,
                weather_code=weather_code,
                condition=weather_condition_from_code(weather_code),
                observed_at=observed_at,
                timezone=timezone,
            )
        except ValidationError as exc:
            raise InvalidWeatherResponseError(
                "Failed to build CurrentWeather from provider data."
            ) from exc

    async def _get_json(
        self,
        url: str,
        params: dict[str, str | int | float],
    ) -> dict[str, Any]:
        try:
            response = await self._client.get(url, params=params, timeout=self._timeout)
        except httpx.TimeoutException as exc:
            raise WeatherProviderUnavailableError(
                "Timed out while contacting the weather provider."
            ) from exc
        except httpx.HTTPError as exc:
            raise WeatherProviderUnavailableError(
                "Failed to reach the weather provider."
            ) from exc

        if response.status_code >= 500:
            raise WeatherProviderUnavailableError(
                f"Weather provider returned HTTP {response.status_code}."
            )
        if response.status_code >= 400:
            # Open-Meteo returns {"error": true, "reason": "..."} for bad requests.
            reason = self._error_reason(response)
            raise InvalidWeatherResponseError(
                reason or f"Weather provider returned HTTP {response.status_code}."
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise InvalidWeatherResponseError(
                "Weather provider returned non-JSON content."
            ) from exc

        if not isinstance(payload, dict):
            raise InvalidWeatherResponseError(
                "Weather provider returned a non-object JSON payload."
            )
        if payload.get("error") is True:
            reason = str(payload.get("reason") or "Unknown provider error.")
            raise InvalidWeatherResponseError(reason)

        return payload

    @staticmethod
    def _error_reason(response: httpx.Response) -> str | None:
        try:
            payload = response.json()
        except ValueError:
            return None
        if isinstance(payload, dict) and payload.get("reason"):
            return str(payload["reason"])
        return None


async def get_current_weather(
    city: str,
    state_or_region: str | None = None,
    country: str | None = None,
) -> WeatherResult:
    """Public convenience wrapper around ``WeatherClient.get_current_weather``."""
    async with WeatherClient() as client:
        return await client.get_current_weather(
            city,
            state_or_region=state_or_region,
            country=country,
        )
