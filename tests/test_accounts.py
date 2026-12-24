"""Tests for Cookie-header account credentials."""

import pytest
from loguru import logger
from pydantic import ValidationError

import app.utils.config as config_module
from app.utils.config import Config, GeminiClientSettings


def test_cookie_header_is_accepted():
    """A Cookie header naming __Secure-1PSID is a valid credential."""
    settings = GeminiClientSettings(id="a", cookies="__Secure-1PSID=x; SID=y")

    assert settings.cookies == "__Secure-1PSID=x; SID=y"


def test_cookie_header_without_secure_1psid_is_rejected():
    """A Cookie header that does not name __Secure-1PSID cannot sign anyone in."""
    with pytest.raises(ValidationError):
        GeminiClientSettings(id="a", cookies="SID=y")


def test_blank_cookies_is_a_guest():
    """An empty header is a deliberate guest, not a malformed credential."""
    assert GeminiClientSettings(id="a", cookies="").cookies is None
    assert GeminiClientSettings(id="a", cookies="   ").cookies is None
    assert GeminiClientSettings(id="a").cookies is None


def test_authuser_defaults_to_none_and_accepts_non_negative_indices():
    """Authuser is optional; any non-negative account index is accepted."""
    assert GeminiClientSettings(id="a").authuser is None
    assert GeminiClientSettings(id="a", authuser=0).authuser == 0
    assert GeminiClientSettings(id="a", authuser=1).authuser == 1
    assert GeminiClientSettings(id="a", authuser=2).authuser == 2
    assert GeminiClientSettings.model_validate({"id": "a", "authuser": "2"}).authuser == 2


def test_authuser_blank_string_is_none_and_negative_is_rejected():
    """Blank authuser falls back to the library default; negative indices are invalid."""
    assert GeminiClientSettings.model_validate({"id": "a", "authuser": ""}).authuser is None
    assert GeminiClientSettings.model_validate({"id": "a", "authuser": "   "}).authuser is None
    with pytest.raises(ValidationError):
        GeminiClientSettings(id="a", authuser=-1)


def test_wrapper_omits_authuser_when_none_and_forwards_explicit_index(monkeypatch):
    """None must not be passed upstream; explicit indices are passed to GeminiClient.init."""
    import asyncio

    from gemini_webapi import GeminiClient

    from app.services.client import GeminiClientWrapper

    captured: list[dict[str, object]] = []

    async def fake_init(self, **kwargs):
        captured.append(kwargs)

    monkeypatch.setattr(GeminiClient, "init", fake_init)

    default_client = GeminiClientWrapper("a", "__Secure-1PSID=x", authuser=None, impersonate=None)
    explicit_client = GeminiClientWrapper("b", "__Secure-1PSID=y", authuser=2, impersonate=None)
    asyncio.run(default_client.init())
    asyncio.run(explicit_client.init())

    assert "authuser" not in captured[0]
    assert captured[1]["authuser"] == 2


def test_legacy_secure_1psid_key_is_rejected():
    """The removed secure_1psid key stops startup instead of leaving a guest client."""
    with pytest.raises(ValidationError):
        GeminiClientSettings.model_validate({"id": "a", "secure_1psid": "x"})


def test_config_validation_error_does_not_echo_the_cookie_value(monkeypatch):
    """The startup error names the field and reason, never the rejected Cookie header."""
    secret = "COOKIE_VALUE_THAT_MUST_NOT_LEAK"
    messages: list[str] = []

    def bad_settings() -> Config:
        GeminiClientSettings.model_validate({"id": "a", "cookies": f"SID={secret}"})
        raise RuntimeError("GeminiClientSettings should have rejected the cookie header")

    monkeypatch.setattr(config_module, "extract_gemini_clients_env", dict)
    monkeypatch.setattr(config_module, "Config", bad_settings)
    sink = logger.add(
        lambda message: messages.append(str(message.record["message"])), level="ERROR"
    )
    try:
        with pytest.raises(SystemExit):
            config_module.initialize_config()
    finally:
        logger.remove(sink)

    logged = " ".join(messages)
    assert "cookies" in logged
    assert secret not in logged
