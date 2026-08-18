"""Tests for Stage 2B direct weather application (no real network / LLM calls)."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.direct_weather_app import (
    SYSTEM_PROMPT,
    build_parser,
    build_summary_prompt,
    format_structured_weather,
    main,
    run,
)
from app.weather_client import (
    AmbiguousLocationError,
    CurrentWeather,
    Location,
    LocationNotFoundError,
    WeatherResult,
)


def _sample_result() -> WeatherResult:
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


def test_build_parser_requires_city() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_build_parser_accepts_city_and_filters() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["San Francisco", "--state", "California", "--country", "US"]
    )
    assert args.city == "San Francisco"
    assert args.state_or_region == "California"
    assert args.country == "US"


def test_summary_prompt_marks_payload_authoritative() -> None:
    prompt = build_summary_prompt(_sample_result())
    assert "AUTHORITATIVE" in prompt
    assert "San Francisco" in prompt
    assert "18.0" in prompt
    assert "Do not invent" in prompt
    assert "AUTHORITATIVE" in SYSTEM_PROMPT


def test_format_structured_weather_includes_key_fields() -> None:
    text = format_structured_weather(_sample_result())
    assert "San Francisco" in text
    assert "Partly cloudy" in text
    assert "18.0" in text
    assert "America/Los_Angeles" in text


@pytest.mark.asyncio
async def test_run_logs_orchestration_steps_and_calls_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps: list[str] = []
    result = _sample_result()

    async def fake_weather(
        city: str,
        state_or_region: str | None = None,
        country: str | None = None,
    ) -> WeatherResult:
        assert city == "San Francisco"
        assert state_or_region is None
        assert country is None
        return result

    class FakeLLM:
        def __init__(self, _settings: Settings) -> None:
            pass

        def complete(self, prompt: str, *, system_prompt: str | None = None) -> str:
            assert "AUTHORITATIVE" in prompt
            assert system_prompt == SYSTEM_PROMPT
            return "It is partly cloudy in San Francisco at 18°C."

    monkeypatch.setattr("app.direct_weather_app.get_current_weather", fake_weather)
    monkeypatch.setattr("app.direct_weather_app.get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("app.direct_weather_app.LLMClient", FakeLLM)

    weather, summary = await run("San Francisco", log=steps.append)

    assert weather is result
    assert "18°C" in summary
    assert steps == [
        "Application received city: 'San Francisco'",
        "Application called weather provider",
        "Application received structured weather",
        "Application sent weather context to the LLM",
    ]


def test_main_reports_location_not_found(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def boom(*_args: object, **_kwargs: object) -> tuple[WeatherResult, str]:
        raise LocationNotFoundError("No location found for 'Atlantis'.")

    monkeypatch.setattr("app.direct_weather_app.run", boom)
    exit_code = main(["Atlantis"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Location error" in captured.err


def test_main_reports_ambiguous_location(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def boom(*_args: object, **_kwargs: object) -> tuple[WeatherResult, str]:
        raise AmbiguousLocationError(
            "Multiple locations matched.",
            candidates=["Springfield, Illinois, United States"],
        )

    monkeypatch.setattr("app.direct_weather_app.run", boom)
    exit_code = main(["Springfield"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Ambiguous location" in captured.err
    assert "Illinois" in captured.err
