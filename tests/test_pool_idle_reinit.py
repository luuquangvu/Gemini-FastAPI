"""Tests for idle client reinitialization in the Gemini client pool."""

import asyncio
from collections import deque
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from app.services import pool as pool_module
from app.services.pool import GeminiClientPool
from app.utils import g_config
from app.utils.config import GeminiClientSettings, GeminiConfig

IDLE_REINIT_SECONDS = 24 * 60 * 60


class _FakeClient:
    def __init__(self, client_id: str, init_time: float) -> None:
        self.id = client_id
        self.last_prompt_time: float | None = None
        self.last_init_time = init_time
        self._running = True
        self.close_calls = 0
        self.init_calls = 0
        self._clock_now: Callable[[], float] | None = None

    def running(self) -> bool:
        return self._running

    def is_guest(self) -> bool:
        return False

    async def close(self) -> None:
        self.close_calls += 1
        self._running = False

    async def init(self) -> None:
        self.init_calls += 1
        await asyncio.sleep(0)
        self._running = True
        if self._clock_now is not None:
            self.last_init_time = self._clock_now()


def _make_pool(client: Any) -> GeminiClientPool:
    pool = object.__new__(GeminiClientPool)
    pool._clients = [client]
    pool._id_map = {client.id: client}
    pool._round_robin = deque([client])
    pool._restart_locks = {client.id: asyncio.Lock()}
    return pool


def _install_clock_and_threshold(monkeypatch, initial: float = 1_000_000.0) -> SimpleNamespace:
    clock = SimpleNamespace(now=initial, time=lambda: clock.now)
    monkeypatch.setattr(pool_module, "time", clock)
    monkeypatch.setattr(g_config.gemini, "client_idle_reinit_seconds", IDLE_REINIT_SECONDS)
    return clock


def _make_client(clock: SimpleNamespace) -> _FakeClient:
    client = _FakeClient("client-a", init_time=clock.now)
    client._clock_now = lambda: clock.now
    return client


def test_idle_client_is_closed_and_reinitialized(monkeypatch):
    """A client idle for more than 24h is closed and reinitialized before the next prompt."""
    clock = _install_clock_and_threshold(monkeypatch)
    client = _make_client(clock)
    pool = _make_pool(client)

    asyncio.run(pool.acquire("client-a"))
    assert client.close_calls == 0
    assert client.init_calls == 0
    assert client.last_prompt_time == clock.now

    clock.now += IDLE_REINIT_SECONDS + 1
    asyncio.run(pool.acquire("client-a"))

    assert client.close_calls == 1
    assert client.init_calls == 1
    assert client.last_prompt_time == clock.now


def test_client_idle_since_startup_is_reinitialized_before_first_prompt(monkeypatch):
    """A client initialized at startup is refreshed before its first prompt after a long idle."""
    clock = _install_clock_and_threshold(monkeypatch)
    client = _make_client(clock)
    pool = _make_pool(client)
    clock.now += IDLE_REINIT_SECONDS + 1

    asyncio.run(pool.acquire("client-a"))

    assert client.close_calls == 1
    assert client.init_calls == 1
    assert client.last_prompt_time == clock.now


def test_stopped_idle_client_is_reinitialized_without_close(monkeypatch):
    """A stopped idle client only needs init to refresh its session."""
    clock = _install_clock_and_threshold(monkeypatch)
    client = _make_client(clock)
    pool = _make_pool(client)
    client._running = False
    client.last_init_time = clock.now - IDLE_REINIT_SECONDS - 1
    client.last_prompt_time = clock.now - IDLE_REINIT_SECONDS - 1

    asyncio.run(pool.acquire("client-a"))

    assert client.close_calls == 0
    assert client.init_calls == 1
    assert client.last_prompt_time == clock.now


def test_idle_reinit_can_be_disabled_with_zero_threshold(monkeypatch):
    """Setting the idle reinit threshold to 0 disables proactive reinitialization."""
    clock = _install_clock_and_threshold(monkeypatch)
    g_config.gemini.client_idle_reinit_seconds = 0
    client = _make_client(clock)
    pool = _make_pool(client)
    client.last_init_time = clock.now - IDLE_REINIT_SECONDS - 1
    client.last_prompt_time = clock.now - IDLE_REINIT_SECONDS - 1

    asyncio.run(pool.acquire("client-a"))

    assert client.close_calls == 0
    assert client.init_calls == 0
    assert client.last_prompt_time == clock.now


def test_continuous_requests_refresh_last_prompt_time_without_reinit(monkeypatch):
    """Requests within the idle window keep updating activity and never trigger reinit."""
    clock = _install_clock_and_threshold(monkeypatch)
    client = _make_client(clock)
    pool = _make_pool(client)

    asyncio.run(pool.acquire("client-a"))
    clock.now += IDLE_REINIT_SECONDS - 1
    asyncio.run(pool.acquire("client-a"))
    clock.now += IDLE_REINIT_SECONDS - 1
    asyncio.run(pool.acquire("client-a"))

    assert client.close_calls == 0
    assert client.init_calls == 0
    assert client.last_prompt_time == clock.now


def test_concurrent_idle_acquires_reinitialize_only_once(monkeypatch):
    """The per-client lock prevents concurrent requests racing to close and reinitialize."""
    clock = _install_clock_and_threshold(monkeypatch)
    client = _make_client(clock)
    pool = _make_pool(client)
    client.last_init_time = clock.now - 2 * IDLE_REINIT_SECONDS
    client.last_prompt_time = clock.now - IDLE_REINIT_SECONDS - 1

    async def acquire_concurrently() -> None:
        await asyncio.gather(*(pool.acquire("client-a") for _ in range(5)))

    asyncio.run(acquire_concurrently())

    assert client.close_calls == 1
    assert client.init_calls == 1
    assert client.last_prompt_time == clock.now


def test_client_idle_reinit_config_defaults_and_validation():
    """The idle reinit threshold defaults to 24h and accepts 0 but not negative values."""
    default_config = GeminiConfig(
        clients=[GeminiClientSettings(id="a", cookies="__Secure-1PSID=x")],
        auto_refresh=True,
    )
    assert default_config.client_idle_reinit_seconds == IDLE_REINIT_SECONDS

    disabled_config = GeminiConfig(clients=[], auto_refresh=True, client_idle_reinit_seconds=0)
    assert disabled_config.client_idle_reinit_seconds == 0

    with pytest.raises(ValidationError):
        GeminiConfig(clients=[], auto_refresh=True, client_idle_reinit_seconds=-1)
