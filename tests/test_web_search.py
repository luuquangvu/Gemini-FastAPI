"""Exercise OpenAI request options through the HTTP routes and Gemini session boundary."""

from unittest.mock import AsyncMock, Mock

import msgspec
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from gemini_webapi.types import Candidate, Citation, ModelOutput, ThinkingLevel

from app.server import chat
from app.server.middleware import add_exception_handlers

SEARCH = {"type": "web_search"}
IMAGE = {"type": "image_generation"}
FUNCTION = {"type": "function", "name": "get_weather"}
REQUEST = {"input": "weather", "model": "test", "tools": [SEARCH]}


def _output(*, cited: bool = True, delta: str = "Sunny [cite: 1]") -> ModelOutput:
    sources = [Citation(id=1, url="https://example.org/weather")] if cited else []
    return ModelOutput(
        metadata=["c", "r", "rc"],
        candidates=[
            Candidate(rcid="rc", text="Sunny [cite: 1]", text_delta=delta, citations=sources)
        ],
    )


@pytest.fixture
def api(monkeypatch, tmp_path):
    """Use a real FastAPI client and a session that records every Gemini call."""

    async def chunks(*args, **kwargs):
        yield session.answer
        yield _output(cited=False, delta="")

    session = Mock(answer=_output())
    session.send_message_stream.side_effect = chunks
    wrapper = Mock()
    wrapper.start_chat.return_value = session
    pool = Mock(acquire=AsyncMock(return_value=wrapper))
    monkeypatch.setattr(chat, "GeminiClientPool", lambda: pool)
    monkeypatch.setattr(chat, "LMDBConversationStore", object)
    monkeypatch.setattr(chat, "_resolve_model_name", lambda _, name: name)
    monkeypatch.setattr(chat, "_persist_conversation", lambda *args: None)
    monkeypatch.setattr(chat.g_config.gemini, "thinking_level", ThinkingLevel.LOW)
    app = FastAPI()
    app.include_router(chat.router)
    add_exception_handlers(app)
    app.dependency_overrides[chat.verify_api_key] = lambda: "key"
    app.dependency_overrides[chat.get_temp_dir] = lambda: tmp_path
    with TestClient(app) as client:
        yield client, session, pool


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("choice", ["required", "auto", SEARCH])
def test_search_and_effort(api, stream, choice):
    """A later frame without sources must not erase an earlier citation."""
    client, session, pool = api
    body = {**REQUEST, "tool_choice": choice, "reasoning": {"effort": "high"}, "stream": stream}
    response = client.post("/v1/responses", json=body)
    assert response.status_code == 200
    pool.acquire.assert_awaited_once_with(require_account=True)
    send = session.send_message_stream
    send.assert_called_once()
    options = send.call_args.kwargs
    assert options["tool"] == "search"
    assert "image_options" not in options
    assert options["thinking_level"] == "high"
    if stream:
        events = [
            msgspec.json.decode(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        assert events[-1]["type"] == "response.completed"
        payload = events[-1]["response"]
        phases = [e for e in events if e["type"].startswith("response.web_search_call.")]
        assert [e["type"].split(".")[-1] for e in phases] == [
            "in_progress",
            "searching",
            "completed",
        ]
        for event in phases:
            assert payload["output"][event["output_index"]]["id"] == event["item_id"]
    else:
        payload = response.json()
    assert payload["reasoning"] == {"effort": "high"}
    assert payload["tools"] == [SEARCH]
    message, call = payload["output"]
    assert message["content"][0]["annotations"][0]["type"] == "url_citation"
    assert call["type"] == "web_search_call"
    assert call["status"] == "completed"
    assert call["action"] == {"type": "search"}
    replay = chat.ResponseCreateRequest.model_validate({**REQUEST, "input": payload["output"]})
    assert len(chat._convert_responses_to_app_messages(replay.input)) == 1


@pytest.mark.parametrize("choice", ["none", FUNCTION])
def test_disabled_search(api, choice):
    """A disabled search never requests account access or emits a search call."""
    client, session, pool = api
    body = {**REQUEST, "tools": [SEARCH, FUNCTION], "tool_choice": choice}
    response = client.post("/v1/responses", json=body)
    assert response.status_code == (502 if choice == FUNCTION else 200)
    pool.acquire.assert_awaited_once_with(require_account=False)
    assert "tool" not in session.send_message_stream.call_args.kwargs
    assert "web_search_call" not in response.text


@pytest.mark.parametrize(
    "options",
    [
        {"tools": [], "tool_choice": SEARCH},
        {"tools": [SEARCH, IMAGE]},
        {"tools": [SEARCH, IMAGE], "tool_choice": "required"},
        {"tools": [{**SEARCH, "external_web_access": False}]},
        {"reasoning": {"effort": "xhigh"}},
    ],
)
def test_unrepresentable_options(api, options):
    """Reject incompatible choices before asking Gemini to do any work."""
    client, _, pool = api
    response = client.post("/v1/responses", json={**REQUEST, **options})
    assert response.status_code == 400
    pool.acquire.assert_not_called()


def test_explicit_search_without_sources(api):
    """Require evidence for forced search and omit unverifiable calls in auto mode."""
    client, session, _ = api
    session.answer = _output(cited=False)
    body = {**REQUEST, "tools": [SEARCH, IMAGE], "tool_choice": SEARCH}
    assert client.post("/v1/responses", json=body).status_code == 502
    assert session.send_message_stream.call_args.kwargs["tool"] == "search"
    assert "image_options" not in session.send_message_stream.call_args.kwargs
    response = client.post("/v1/responses", json=REQUEST)
    assert response.status_code == 200
    assert "web_search_call" not in response.text


@pytest.mark.parametrize("effort", ["low", "medium", "high", None, "minimal"])
def test_chat_reasoning_effort(api, effort):
    """Request overrides are local and only supported levels reach the web client."""
    client, session, _ = api
    body = {
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": effort,
    }
    response = client.post("/v1/chat/completions", json=body)
    if effort == "minimal":
        assert response.status_code == 400
        session.send_message_stream.assert_not_called()
    else:
        assert response.status_code == 200
        assert session.send_message_stream.call_args.kwargs["thinking_level"] == (effort or "low")
        assert chat.g_config.gemini.thinking_level == "low"


@pytest.mark.parametrize("stream", [False, True])
def test_forced_search_rejects_function_calls(api, stream):
    """A URL source cannot authorize a function excluded by tool_choice."""
    client, session, _ = api
    text = "[ToolCalls][Call:get_weather][/Call][/ToolCalls]"

    async def chunks(*args, **kwargs):
        chunk = _output(delta=text)
        chunk.candidates[0].text = text
        yield chunk

    session.send_message_stream.side_effect = chunks
    body = {**REQUEST, "tools": [SEARCH, FUNCTION], "tool_choice": SEARCH, "stream": stream}
    response = client.post("/v1/responses", json=body)
    assert response.status_code == (200 if stream else 502)
    assert "function call" in response.text
    assert "response.completed" not in response.text
    assert '"type":"function_call"' not in response.text
