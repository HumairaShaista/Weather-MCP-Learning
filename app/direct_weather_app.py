"""Stage 2B: traditional app that explicitly calls the weather client, then the LLM.

Architecture (no MCP, no tool calling, no keyword detection):

    User
      → direct_weather_app
          → Open-Meteo (via weather_client)
          → LLM (via llm_client)
      → Response
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable

from app.config import ConfigurationError, get_settings
from app.llm_client import LLMClient, LLMClientError
from app.weather_client import (
    AmbiguousLocationError,
    InvalidWeatherResponseError,
    LocationNotFoundError,
    WeatherClientError,
    WeatherProviderUnavailableError,
    WeatherResult,
    get_current_weather,
)

LogFn = Callable[[str], None]

SYSTEM_PROMPT = (
    "You write concise, user-friendly weather summaries. "
    "The weather payload supplied by the application is AUTHORITATIVE and complete. "
    "Summarize only facts present in that payload. "
    "Do not invent temperatures, conditions, humidity, wind, locations, times, "
    "or any other details that are not in the payload. "
    "Do not add forecasts, clothing advice, or comparisons that require data "
    "absent from the payload."
)


def log_step(message: str, *, file: object = sys.stderr) -> None:
    """Print an application-controlled orchestration step."""
    print(f"[direct-weather] {message}", file=file)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the direct weather app."""
    parser = argparse.ArgumentParser(
        description=(
            "Stage 2B: application explicitly fetches weather, then asks the LLM "
            "to summarize it (no MCP / no tool calling)."
        ),
    )
    parser.add_argument(
        "city",
        help='City name to look up (example: "San Francisco")',
    )
    parser.add_argument(
        "--state",
        "--region",
        dest="state_or_region",
        default=None,
        help="Optional state or administrative region to disambiguate the city",
    )
    parser.add_argument(
        "--country",
        default=None,
        help="Optional country name or ISO-3166-1 alpha-2 code",
    )
    return parser


def format_structured_weather(result: WeatherResult) -> str:
    """Render the structured weather result for terminal display."""
    loc = result.location
    cur = result.current
    region = f", {loc.admin_region}" if loc.admin_region else ""
    lines = [
        "=== Structured weather (from Open-Meteo) ===",
        f"Location:     {loc.name}{region}, {loc.country}",
        f"Coordinates:  {loc.latitude:.4f}, {loc.longitude:.4f}",
        f"Timezone:     {loc.timezone}",
        f"Observed at:  {cur.observed_at} ({cur.timezone})",
        f"Condition:    {cur.condition} (WMO {cur.weather_code})",
        f"Temperature:  {cur.temperature} {cur.temperature_unit}",
    ]
    if cur.humidity is not None:
        unit = cur.humidity_unit or ""
        lines.append(f"Humidity:     {cur.humidity} {unit}".rstrip())
    if cur.wind_speed is not None:
        unit = cur.wind_speed_unit or ""
        lines.append(f"Wind speed:   {cur.wind_speed} {unit}".rstrip())
    return "\n".join(lines)


def build_summary_prompt(result: WeatherResult) -> str:
    """Build the user prompt that supplies authoritative weather context to the LLM."""
    payload = result.model_dump_json(indent=2)
    return (
        "The following JSON is the AUTHORITATIVE weather payload produced by the "
        "application after calling the weather provider. Treat it as the only "
        "source of truth.\n\n"
        f"{payload}\n\n"
        "Write a concise, friendly weather summary in 2–4 sentences for a human "
        "reader. Use only information present in the payload. Do not invent or "
        "infer details that are not explicitly included."
    )


async def run(
    city: str,
    *,
    state_or_region: str | None = None,
    country: str | None = None,
    log: LogFn = log_step,
) -> tuple[WeatherResult, str]:
    """Fetch weather, display orchestration steps, and summarize with the LLM."""
    log(f"Application received city: {city!r}")

    log("Application called weather provider")
    result = await get_current_weather(
        city,
        state_or_region=state_or_region,
        country=country,
    )
    log("Application received structured weather")

    settings = get_settings()
    llm = LLMClient(settings)
    prompt = build_summary_prompt(result)
    log("Application sent weather context to the LLM")
    summary = llm.complete(prompt, system_prompt=SYSTEM_PROMPT)

    return result, summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        result, summary = asyncio.run(
            run(
                args.city,
                state_or_region=args.state_or_region,
                country=args.country,
            )
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 1
    except LocationNotFoundError as exc:
        print(f"Location error: {exc}", file=sys.stderr)
        return 1
    except AmbiguousLocationError as exc:
        print(f"Ambiguous location: {exc}", file=sys.stderr)
        if exc.candidates:
            print("Candidates:", file=sys.stderr)
            for candidate in exc.candidates:
                print(f"  - {candidate}", file=sys.stderr)
        return 1
    except WeatherProviderUnavailableError as exc:
        print(f"Weather provider unavailable: {exc}", file=sys.stderr)
        return 1
    except InvalidWeatherResponseError as exc:
        print(f"Invalid weather response: {exc}", file=sys.stderr)
        return 1
    except WeatherClientError as exc:
        print(f"Weather error: {exc}", file=sys.stderr)
        return 1
    except LLMClientError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 1

    print(format_structured_weather(result))
    print()
    print("=== LLM summary ===")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
