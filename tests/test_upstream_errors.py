"""HTTP and SSE error contracts at the Gemini Web boundary."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from gemini_webapi import exceptions as upstream
from gemini_webapi.types import Candidate, ModelOutput

from app.server import chat, gemini, images, middleware


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (upstream.TemporarilyBlockedError(), 429),
        (upstream.UsageLimitExceededError(reset_time="unknown"), 429),
        (upstream.UsageLimitExceededError(reset_time=datetime(2000, 1, 1, tzinfo=UTC)), 429),
        (upstream.TimeoutError(), 504),
        (TimeoutError(), 504),
        (upstream.ModelInvalidError(), 502),
        (upstream.AuthError("secret"), 503),
        (upstream.APIError(status_code=401), 502),
        (upstream.GeminiError(), 502),
        (RuntimeError(), 502),
    ],
)
def test_http_mapping(exc, status):
    """Upstream credentials and unparseable reset times stay out of headers."""
    error = middleware.upstream_http_error(exc)
    assert error.status_code == status
    assert "secret" not in error.detail
    assert not error.headers


def test_retry_header_from_api_error():
    """Only forward the upstream retry delay."""
    response = SimpleNamespace(headers={"Retry-After": "15", "Set-Cookie": "secret"})
    error = middleware.upstream_http_error(upstream.APIError(status_code=429, response=response))
    assert error.status_code == 429
    assert error.headers == {"Retry-After": "15"}


@pytest.fixture
def app(monkeypatch):
    """Use the real routes and first-chunk handling with an isolated fake client."""
    app = FastAPI()
    middleware.add_exception_handlers(app)
    app.dependency_overrides[middleware.verify_api_key] = lambda: ""
    app.dependency_overrides[middleware.verify_gemini_api_key] = lambda: ""
    pool = Mock(acquire=AsyncMock(return_value=Mock(id="client")))
    for module in (chat, gemini):
        app.include_router(module.router)
        monkeypatch.setattr(module, "GeminiClientPool", lambda: pool)
        monkeypatch.setattr(module, "LMDBConversationStore", Mock())
        monkeypatch.setattr(module, "_resolve_model_name", Mock(return_value="test"))
        monkeypatch.setattr(
            module, "_find_reusable_session", AsyncMock(return_value=(None, None, [], None))
        )
    monkeypatch.setattr(
        chat.GeminiClientWrapper, "process_conversation", AsyncMock(return_value=("hi", []))
    )
    return app


@pytest.mark.parametrize("surface", ["chat", "responses", "gemini"])
@pytest.mark.parametrize("phase", ["nonstream", "first", "later"])
def test_quota_error_on_each_surface(app, monkeypatch, surface, phase):
    """Quota failures retain timing and the API's envelope before and after commitment."""
    stream = phase != "nonstream"
    if surface == "chat":
        path = "/v1/chat/completions"
        messages = [{"role": "user", "content": "hi"}]
        body = {"model": "test", "messages": messages, "stream": stream}
    elif surface == "responses":
        path = "/v1/responses"
        body = {"model": "test", "input": "hi", "stream": stream}
    else:
        method = "streamGenerateContent" if stream else "generateContent"
        path = f"/v1/models/test:{method}"
        body = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}

    reset = datetime.now(UTC) + timedelta(days=1)
    exc = upstream.UsageLimitExceededError("quota", reset_time=reset)

    async def chunks():
        if phase == "later":
            yield ModelOutput(
                metadata=["c", "r", "rc"],
                candidates=[Candidate(rcid="rc", text="partial", text_delta="partial")],
            )
        raise exc

    send = AsyncMock(return_value=chunks()) if stream else AsyncMock(side_effect=exc)
    monkeypatch.setattr(chat, "_send_with_split", send)
    with TestClient(app) as client:
        response = client.post(path, json=body)
    if phase != "later":
        assert response.status_code == 429
        assert 0 < int(response.headers["Retry-After"]) <= 86400
        error = response.json()["error"]
    else:
        assert response.status_code == 200
        frames = [
            msgspec.json.decode(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        error = frames[-1]["error"]
        if surface == "chat":
            assert response.text.endswith("data: [DONE]\n\n")
        elif surface == "responses":
            assert frames[-1]["type"] == "error"
            for field in ("code", "message", "param"):
                assert frames[-1][field] == error[field]
            assert "response.completed" not in response.text
        if surface == "gemini":
            assert error["details"][0]["retryDelay"].endswith("s")
        else:
            assert 0 < error["retry_after"] <= 86400
    assert "quota" in error["message"]
    if surface == "gemini":
        assert error["code"] == 429
        assert error["status"] == "RESOURCE_EXHAUSTED"
    else:
        assert error["type"] == "rate_limit_error"
        assert error["code"] == "rate_limit_exceeded"


def test_image_generation_limit(app, monkeypatch):
    """Image generation shares the OpenAI quota response."""
    app.include_router(images.router)
    reset = datetime.now(UTC) + timedelta(minutes=1)
    exc = upstream.UsageLimitExceededError(reset_time=reset)
    session = Mock(send_message=AsyncMock(side_effect=exc))
    wrapper = Mock(start_chat=Mock(return_value=session))
    pool = Mock(acquire=AsyncMock(return_value=wrapper))
    monkeypatch.setattr(images, "GeminiClientPool", lambda: pool)
    with TestClient(app) as client:
        response = client.post("/v1/images/generations", json={"prompt": "sunrise"})
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "rate_limit_exceeded"
    assert 0 < int(response.headers["Retry-After"]) <= 60
