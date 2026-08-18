"""Tests for Stage 4B MCP agent helpers (no live LLM / subprocess required)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from mcp.types import CallToolResult, TextContent, Tool

from app.mcp_agent import (
    AgentIterationLimitError,
    AgentToolValidationError,
    extract_function_calls,
    mcp_tools_to_openai_tools,
    parse_tool_arguments,
    serialize_mcp_tool_result,
    build_parser,
    main,
    run_agent_loop,
)


def test_build_parser_requires_question() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_mcp_tools_to_openai_tools_translation() -> None:
    tools = [
        Tool(
            name="get_current_weather",
            description="Get live/current weather for a city.",
            input_schema={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        )
    ]
    openai_tools = mcp_tools_to_openai_tools(tools)
    assert len(openai_tools) == 1
    assert openai_tools[0]["type"] == "function"
    assert openai_tools[0]["name"] == "get_current_weather"
    assert "live/current weather" in openai_tools[0]["description"]
    assert openai_tools[0]["parameters"]["required"] == ["city"]
    assert openai_tools[0]["strict"] is False


def test_parse_tool_arguments_valid_and_invalid() -> None:
    assert parse_tool_arguments('{"city":"San Francisco"}') == {"city": "San Francisco"}
    with pytest.raises(AgentToolValidationError, match="invalid JSON"):
        parse_tool_arguments("{not-json")
    with pytest.raises(AgentToolValidationError, match="JSON object"):
        parse_tool_arguments("[1,2]")
    with pytest.raises(AgentToolValidationError, match="forbidden keys"):
        parse_tool_arguments('{"city":"X","shell":"rm -rf /"}')


def test_serialize_mcp_tool_result_prefers_structured() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text="ignored")],
        structured_content={"resolved_location": "San Francisco", "temperature": 18.0},
        is_error=False,
    )
    payload = json.loads(serialize_mcp_tool_result(result))
    assert payload["ok"] is True
    assert payload["result"]["resolved_location"] == "San Francisco"


def test_serialize_mcp_tool_error() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text="No location found")],
        structured_content=None,
        is_error=True,
    )
    payload = json.loads(serialize_mcp_tool_result(result))
    assert payload["ok"] is False
    assert "No location found" in payload["error"]


def test_extract_function_calls() -> None:
    response = SimpleNamespace(
        output=[
            SimpleNamespace(type="message"),
            SimpleNamespace(
                type="function_call",
                name="get_current_weather",
                arguments='{"city":"SF"}',
                call_id="call_1",
            ),
        ]
    )
    calls = extract_function_calls(response)  # type: ignore[arg-type]
    assert len(calls) == 1
    assert calls[0].name == "get_current_weather"


@pytest.mark.asyncio
async def test_run_agent_loop_no_tool_path(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeMcp:
        async def list_tools(self) -> SimpleNamespace:
            return SimpleNamespace(
                tools=[
                    Tool(
                        name="get_current_weather",
                        description="Get live/current weather for a city.",
                        input_schema={
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    )
                ]
            )

    class FakeResponse:
        def __init__(self) -> None:
            self.id = "resp_1"
            self.output = [SimpleNamespace(type="message")]
            self.output_text = "Dependency injection is a design pattern."

    def fake_call_responses(*_args: object, **_kwargs: object) -> FakeResponse:
        return FakeResponse()

    monkeypatch.setattr("app.mcp_agent.call_responses_api", fake_call_responses)

    answer = await run_agent_loop(
        question="Explain what dependency injection is.",
        mcp_client=FakeMcp(),  # type: ignore[arg-type]
        openai_client=object(),  # type: ignore[arg-type]
        model="test-model",
        max_tool_iterations=3,
    )
    assert "Dependency injection" in answer


@pytest.mark.asyncio
async def test_run_agent_loop_tool_then_final(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeMcp:
        async def list_tools(self) -> SimpleNamespace:
            return SimpleNamespace(
                tools=[
                    Tool(
                        name="get_current_weather",
                        description="Get live/current weather for a city.",
                        input_schema={
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    )
                ]
            )

        async def call_tool(self, name: str, arguments: dict[str, object]) -> CallToolResult:
            assert name == "get_current_weather"
            assert arguments == {"city": "San Francisco"}
            return CallToolResult(
                content=[TextContent(type="text", text="ok")],
                structured_content={
                    "resolved_location": "San Francisco",
                    "temperature": 13.8,
                    "condition": "Fog",
                },
                is_error=False,
            )

    call_count = {"n": 0}

    def fake_call_responses(*_args: object, **kwargs: object) -> SimpleNamespace:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return SimpleNamespace(
                id="resp_1",
                output=[
                    SimpleNamespace(
                        type="function_call",
                        name="get_current_weather",
                        arguments='{"city":"San Francisco"}',
                        call_id="call_abc",
                    )
                ],
                output_text="",
            )
        # Second call must submit tool results.
        assert kwargs.get("previous_response_id") == "resp_1"
        payload = kwargs.get("input_payload")
        assert isinstance(payload, list)
        assert payload[0]["type"] == "function_call_output"
        assert payload[0]["call_id"] == "call_abc"
        body = json.loads(payload[0]["output"])
        assert body["ok"] is True
        assert body["result"]["resolved_location"] == "San Francisco"
        return SimpleNamespace(
            id="resp_2",
            output=[SimpleNamespace(type="message")],
            output_text="It is foggy in San Francisco at 13.8°C.",
        )

    monkeypatch.setattr("app.mcp_agent.call_responses_api", fake_call_responses)

    answer = await run_agent_loop(
        question="What is the current weather in San Francisco?",
        mcp_client=FakeMcp(),  # type: ignore[arg-type]
        openai_client=object(),  # type: ignore[arg-type]
        model="test-model",
        max_tool_iterations=3,
    )
    assert "foggy" in answer.lower()
    assert call_count["n"] == 2


@pytest.mark.asyncio
async def test_run_agent_loop_rejects_unknown_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeMcp:
        async def list_tools(self) -> SimpleNamespace:
            return SimpleNamespace(
                tools=[
                    Tool(
                        name="get_current_weather",
                        description="weather",
                        input_schema={"type": "object", "properties": {}},
                    )
                ]
            )

    def fake_call_responses(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            id="resp_1",
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="delete_everything",
                    arguments="{}",
                    call_id="call_x",
                )
            ],
            output_text="",
        )

    monkeypatch.setattr("app.mcp_agent.call_responses_api", fake_call_responses)

    with pytest.raises(AgentToolValidationError, match="unknown tool"):
        await run_agent_loop(
            question="hi",
            mcp_client=FakeMcp(),  # type: ignore[arg-type]
            openai_client=object(),  # type: ignore[arg-type]
            model="test-model",
            max_tool_iterations=2,
        )


@pytest.mark.asyncio
async def test_run_agent_loop_iteration_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeMcp:
        async def list_tools(self) -> SimpleNamespace:
            return SimpleNamespace(
                tools=[
                    Tool(
                        name="get_current_weather",
                        description="weather",
                        input_schema={
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    )
                ]
            )

        async def call_tool(self, name: str, arguments: dict[str, object]) -> CallToolResult:
            return CallToolResult(
                content=[TextContent(type="text", text="ok")],
                structured_content={"ok": True},
                is_error=False,
            )

    def fake_call_responses(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            id="resp_loop",
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="get_current_weather",
                    arguments='{"city":"X"}',
                    call_id="call_loop",
                )
            ],
            output_text="",
        )

    monkeypatch.setattr("app.mcp_agent.call_responses_api", fake_call_responses)

    with pytest.raises(AgentIterationLimitError):
        await run_agent_loop(
            question="weather?",
            mcp_client=FakeMcp(),  # type: ignore[arg-type]
            openai_client=object(),  # type: ignore[arg-type]
            model="test-model",
            max_tool_iterations=2,
        )


def test_main_reports_validation_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def boom(*_args: object, **_kwargs: object) -> str:
        raise AgentToolValidationError("bad args")

    monkeypatch.setattr("app.mcp_agent.run", boom)
    code = main(["hello"])
    captured = capsys.readouterr()
    assert code == 1
    assert "Tool validation error" in captured.err
