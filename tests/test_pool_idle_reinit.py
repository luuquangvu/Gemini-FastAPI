"""Tests for idle client reinitialization in the Gemini client pool."""

import asyncio
from collections import deque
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
        self.guest = False
        self.account_healthy = True
        self.active_prompts = 0
        self.cookies = ""
        self.close_calls = 0
        self.init_calls = 0

    def running(self) -> bool:
        return self._running

    def is_guest(self) -> bool:
        return self.guest

    def is_healthy(self) -> bool:
        return not self.guest and self.account_healthy

    def has_active_prompt(self) -> bool:
        return self.active_prompts > 0

    async def close(self) -> None:
        self.close_calls += 1
        self._running = False

    async def init(self) -> None:
        self.init_calls += 1
        await asyncio.sleep(0)
        self._running = True
        self.last_init_time = pool_module.time.time()


def _make_pool(*clients: Any) -> GeminiClientPool:
    pool = object.__new__(GeminiClientPool)
    pool._clients = list(clients)
    pool._id_map = {client.id: client for client in clients}
    pool._round_robin = deque(clients)
    pool._idle_reinit_lock = asyncio.Lock()
    pool._idle_queue = {}
    pool._served_this_round = set()
    pool._cid_waiters = {}
    pool._next_idle_reinit_at = 0.0
    pool._recoveries = {}
    pool._retry_after = {}
    cookies: dict[str, str | None] = {client.id: "__Secure-1PSID=x" for client in clients}
    pool._configured_cookies = cookies
    return pool


def _install_clock_and_threshold(monkeypatch, initial: float = 1_000_000.0) -> SimpleNamespace:
    clock = SimpleNamespace(now=initial, time=lambda: clock.now, monotonic=lambda: clock.now)
    monkeypatch.setattr(pool_module, "time", clock)
    monkeypatch.setattr(g_config.gemini, "client_idle_reinit_seconds", IDLE_REINIT_SECONDS)
    return clock


def _make_client(clock: SimpleNamespace) -> _FakeClient:
    return _FakeClient("client-a", init_time=clock.now)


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
    """Concurrent requests share one close and reinitialization."""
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


async def test_idle_reinit_staggers_concurrent_clients(monkeypatch):
    """Only idle clients wait, and the next close happens after the previous init."""
    clock = _install_clock_and_threshold(monkeypatch)
    first = _make_client(clock)
    second = _make_client(clock)
    second.id = "client-b"
    clock.now += IDLE_REINIT_SECONDS + 1
    active = _make_client(clock)
    active.id = "client-c"
    pool = _make_pool(active, first, second)
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        assert first.running()
        assert first.init_calls == 1
        assert second.close_calls == 0
        assert await pool.acquire(active.id) is active
        delays.append(delay)
        clock.now += delay

    monkeypatch.setattr(pool_module, "sleep", sleep)
    monkeypatch.setattr(pool_module.random, "uniform", lambda low, high: low)
    assert await pool.acquire() is active
    assert await pool.acquire() is active
    assert len(pool._recoveries) == 2
    await asyncio.gather(*pool._recoveries.values())

    assert delays == [pool_module.INIT_STAGGER_MIN_SECONDS]
    assert first.init_calls == second.init_calls == 1
    assert first.last_prompt_time is second.last_prompt_time is None
    assert active.init_calls == 0


async def test_idle_reinit_waits_only_for_remaining_delay(monkeypatch):
    """Elapsed time between prompts counts toward the stagger interval."""
    clock = _install_clock_and_threshold(monkeypatch)
    client = _make_client(clock)
    pool = _make_pool(client)
    clock.now += IDLE_REINIT_SECONDS + 1
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)
        clock.now += delay

    monkeypatch.setattr(pool_module, "sleep", sleep)
    monkeypatch.setattr(pool_module.random, "uniform", lambda low, high: high)
    await pool.acquire(client.id)
    clock.now += 20
    client._running = False
    await pool.acquire(client.id)
    clock.now += pool_module.INIT_STAGGER_MAX_SECONDS + 1
    client._running = False
    await pool.acquire(client.id)
    assert delays == [pool_module.INIT_STAGGER_MAX_SECONDS - 20]


@pytest.mark.parametrize("cancel_first", [False, True])
async def test_cid_priority_during_stagger(monkeypatch, cancel_first: bool):
    """CID requests can promote queued clients until close starts, in request order."""
    clock = _install_clock_and_threshold(monkeypatch)
    clients = [_FakeClient(name, clock.now) for name in "abcd"]
    clock.now += IDLE_REINIT_SECONDS + 1
    active = _FakeClient("active", clock.now)
    pool = _make_pool(*clients, active)
    order: list[str] = []
    delays: list[float] = []
    stagger = asyncio.Event()
    resume = asyncio.Event()
    init = _FakeClient.init

    async def record_init(client: _FakeClient) -> None:
        order.append(client.id)
        await init(client)
        client.last_init_time = clock.now

    async def sleep(delay: float) -> None:
        delays.append(delay)
        stagger.set()
        await resume.wait()
        clock.now += delay

    monkeypatch.setattr(_FakeClient, "init", record_init)
    monkeypatch.setattr(pool_module, "sleep", sleep)
    monkeypatch.setattr(pool_module.random, "uniform", lambda low, high: low)
    async with asyncio.timeout(2):
        assert await pool.acquire() is active
        await stagger.wait()
        assert order == ["a"]
        first = asyncio.create_task(pool.acquire("d"))
        second = asyncio.create_task(pool.acquire("c"))
        await asyncio.sleep(0)
        if cancel_first:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        resume.set()
        if not cancel_first:
            assert await first is clients[3]
        assert await second is clients[2]
        await asyncio.gather(*pool._recoveries.values())

    assert order == list("acbd" if cancel_first else "adcb")
    assert delays == [pool_module.INIT_STAGGER_MIN_SECONDS] * 3
    assert not pool._idle_queue
    assert not pool._cid_waiters


async def test_cancel_cid_at_stagger_handoff(monkeypatch):
    """Cancelling a CID waiter drops priority but preserves the shared recovery."""
    clock = _install_clock_and_threshold(monkeypatch)
    background = _make_client(clock)
    clock.now += IDLE_REINIT_SECONDS + 1
    owner = _FakeClient("owner", clock.now - IDLE_REINIT_SECONDS)
    active = _FakeClient("active", clock.now)
    pool = _make_pool(background, active, owner)
    pool._next_idle_reinit_at = clock.now + 60
    stagger = asyncio.Event()
    resume = asyncio.Event()

    async def sleep(delay: float) -> None:
        stagger.set()
        await resume.wait()
        clock.now += delay

    monkeypatch.setattr(pool_module, "sleep", sleep)
    async with asyncio.timeout(2):
        assert await pool.acquire() is active
        recovery = pool._recoveries[background.id]
        await stagger.wait()
        clock.now += 1
        request = asyncio.create_task(pool.acquire(owner.id))
        await asyncio.sleep(0)
        resume.set()
        asyncio.get_running_loop().call_soon(request.cancel)
        with pytest.raises(asyncio.CancelledError):
            await request
        await recovery
        await asyncio.gather(*pool._recoveries.values())

    assert background.init_calls == 1
    assert owner.close_calls == owner.init_calls == 1
    assert not pool._idle_queue
    assert not pool._cid_waiters


async def test_guest_recovery_does_not_block_round_robin(monkeypatch):
    """A healthy peer serves repeated requests while one guest recovery is pending."""
    clock = _install_clock_and_threshold(monkeypatch)
    guest = _make_client(clock)
    guest.guest = True
    clock.now += IDLE_REINIT_SECONDS + 1
    active = _FakeClient("b", clock.now)
    pool = _make_pool(guest, active)
    release = asyncio.Event()
    started = asyncio.Event()
    init = guest.init

    async def recover() -> None:
        started.set()
        await release.wait()
        await init()
        guest.guest = False

    monkeypatch.setattr(guest, "init", recover)
    async with asyncio.timeout(2):
        assert await pool.acquire() is active
        await started.wait()
        assert await pool.acquire(require_account=True) is active
        release.set()
        await asyncio.gather(*pool._recoveries.values())
    assert guest.close_calls == guest.init_calls == 1
    assert guest.cookies == "__Secure-1PSID=x"
    assert guest.last_prompt_time is None
    assert not pool._recoveries
    assert await pool.acquire() is guest


async def test_failed_guest_recovery_observes_idle_threshold(monkeypatch):
    """A failed init must not trigger another background retry on every prompt."""
    clock = _install_clock_and_threshold(monkeypatch)
    guest = _make_client(clock)
    guest.guest = True
    clock.now += IDLE_REINIT_SECONDS + 1
    active = _FakeClient("b", clock.now)
    pool = _make_pool(guest, active)

    async def fail() -> None:
        raise RuntimeError("init failed")

    monkeypatch.setattr(guest, "init", fail)
    assert await pool.acquire() is active
    await asyncio.gather(*pool._recoveries.values())
    assert guest.close_calls == 1
    assert await pool.acquire() is active
    assert not pool._recoveries
    assert guest.last_prompt_time is None


async def test_intentional_guest_refreshes_in_background(monkeypatch):
    """A guest without configured cookies also gets a fresh session after a long idle."""
    clock = _install_clock_and_threshold(monkeypatch)
    guest = _make_client(clock)
    guest.guest = True
    clock.now += IDLE_REINIT_SECONDS + 1
    active = _FakeClient("b", clock.now)
    pool = _make_pool(guest, active)
    pool._configured_cookies[guest.id] = None
    assert await pool.acquire() is active
    await asyncio.gather(*pool._recoveries.values())
    assert guest.init_calls == 1
    assert guest.last_prompt_time is None


async def test_wait_for_first_account_without_waiting_for_entire_pool(monkeypatch):
    """A ready guest waits behind recovering accounts; one account is enough to proceed."""
    clock = _install_clock_and_threshold(monkeypatch)
    first = _make_client(clock)
    second = _FakeClient("second", clock.now)
    clock.now += IDLE_REINIT_SECONDS + 1
    guest = _FakeClient("guest", clock.now)
    guest.guest = True
    pool = _make_pool(guest, first, second)
    async with asyncio.timeout(2):
        try:
            results = await asyncio.gather(pool.acquire(), pool.acquire(require_account=True))
            assert results == [first, first]
            assert first.init_calls == 1
            assert second.id in pool._recoveries
            assert guest.last_prompt_time is None
        finally:
            await pool.close()
    assert not pool._recoveries


async def test_fallback_after_account_failure_waits_for_guest(monkeypatch):
    """A stopped guest can serve text after the only account fails to restart."""
    clock = _install_clock_and_threshold(monkeypatch)
    account = _make_client(clock)
    guest = _FakeClient("guest", clock.now)
    account._running = guest._running = False
    guest.guest = True
    pool = _make_pool(account, guest)
    pool._configured_cookies[guest.id] = None

    async def fail() -> None:
        raise RuntimeError("unavailable")

    async def sleep(delay: float) -> None:
        clock.now += delay

    monkeypatch.setattr(pool_module, "sleep", sleep)
    monkeypatch.setattr(account, "init", fail)
    assert await pool.acquire() is guest
    assert guest.init_calls == 1
    with pytest.raises(RuntimeError, match="No authenticated"):
        await pool.acquire(require_account=True)


async def test_cid_waiters_share_background_failure(monkeypatch):
    """Concurrent CID requests observe one failed attempt, even if a waiter cancels."""
    clock = _install_clock_and_threshold(monkeypatch)
    owner = _make_client(clock)
    clock.now += IDLE_REINIT_SECONDS + 1
    active = _FakeClient("active", clock.now)
    pool = _make_pool(owner, active)
    started = asyncio.Event()
    release = asyncio.Event()

    async def fail() -> None:
        owner.init_calls += 1
        started.set()
        await release.wait()
        raise RuntimeError("unavailable")

    monkeypatch.setattr(owner, "init", fail)
    async with asyncio.timeout(2):
        assert await pool.acquire() is active
        await started.wait()
        requests = [asyncio.create_task(pool.acquire(owner.id)) for _ in range(6)]
        await asyncio.sleep(0)
        assert pool._cid_waiters[owner.id] == 6
        requests.pop().cancel()
        release.set()
        results = await asyncio.gather(*requests, return_exceptions=True)
    assert all(isinstance(result, RuntimeError) for result in results)
    assert owner.init_calls == 1
    assert not pool._cid_waiters
    assert not pool._recoveries


@pytest.mark.parametrize(("guest", "cookies"), [(False, True), (True, True), (True, False)])
async def test_failed_init_cooldown_without_healthy_peer(monkeypatch, guest, cookies):
    """Stopped clients cannot bypass retry throttling via CID or round-robin requests."""
    clock = _install_clock_and_threshold(monkeypatch)
    client = _make_client(clock)
    client.guest = guest
    pool = _make_pool(client)
    if not cookies:
        pool._configured_cookies[client.id] = None
    clock.now += IDLE_REINIT_SECONDS + 1
    init = client.init

    async def fail() -> None:
        client.init_calls += 1
        raise RuntimeError("unavailable")

    monkeypatch.setattr(client, "init", fail)
    monkeypatch.setattr(pool_module.random, "uniform", lambda low, high: low)
    for key in (None, client.id, None):
        with pytest.raises(RuntimeError):
            await pool.acquire(key)
    assert client.init_calls == 1
    assert not pool._recoveries
    clock.now += IDLE_REINIT_SECONDS if guest and cookies else pool_module.INIT_STAGGER_MIN_SECONDS
    monkeypatch.setattr(client, "init", init)
    assert await pool.acquire() is client
    assert client.init_calls == 2
    assert not pool._retry_after


async def test_guest_fallback_does_not_wait_for_later_retry(monkeypatch):
    """A new request retrying A during B's init cannot extend the original wait."""
    clock = _install_clock_and_threshold(monkeypatch)
    a = _make_client(clock)
    b = _FakeClient("b", clock.now)
    clock.now += IDLE_REINIT_SECONDS + 1
    guest = _FakeClient("guest", clock.now)
    guest.guest = True
    pool = _make_pool(a, b, guest)
    second_started = asyncio.Event()
    release_second = asyncio.Event()
    release_retry = asyncio.Event()

    async def fail_a() -> None:
        a.init_calls += 1
        if a.init_calls > 1:
            await release_retry.wait()
        raise RuntimeError("a unavailable")

    async def fail_b() -> None:
        second_started.set()
        await release_second.wait()
        raise RuntimeError("b unavailable")

    async def sleep(delay: float) -> None:
        clock.now += delay

    monkeypatch.setattr(pool_module, "sleep", sleep)
    monkeypatch.setattr(pool_module.random, "uniform", lambda low, high: low)
    monkeypatch.setattr(a, "init", fail_a)
    monkeypatch.setattr(b, "init", fail_b)
    async with asyncio.timeout(2):
        original = asyncio.create_task(pool.acquire())
        await second_started.wait()
        later = asyncio.create_task(pool.acquire())
        await asyncio.sleep(0)
        assert a.id in pool._recoveries
        release_second.set()
        assert await original is guest
        assert not later.done()
        release_retry.set()
        assert await later is guest
    assert a.init_calls == 2


async def test_cid_retry_during_stagger_cannot_starve_first_attempt(monkeypatch):
    """A's CID retry becomes eligible before B's slot but cannot take that slot."""
    clock = _install_clock_and_threshold(monkeypatch)
    a, b = (_FakeClient(key, clock.now) for key in ("a", "b"))
    clock.now += IDLE_REINIT_SECONDS + 1
    guest = _FakeClient("guest", clock.now)
    guest.guest = True
    pool = _make_pool(a, b, guest)
    stagger_started = asyncio.Event()
    finish_stagger = asyncio.Event()
    release_retry = asyncio.Event()
    order: list[str] = []
    delays = iter([60, 120, 60, 120, 60, 120])

    async def fail(client: _FakeClient) -> None:
        order.append(client.id)
        if order.count(client.id) > 1:
            await release_retry.wait()
        raise RuntimeError("unavailable")

    async def sleep(delay: float) -> None:
        if not stagger_started.is_set():
            assert delay == 120
            clock.now += 61
            stagger_started.set()
            await finish_stagger.wait()
            delay -= 61
        clock.now += delay

    monkeypatch.setattr(pool_module, "sleep", sleep)
    monkeypatch.setattr(pool_module.random, "uniform", lambda low, high: next(delays))
    monkeypatch.setattr(_FakeClient, "init", fail)
    async with asyncio.timeout(2):
        original = asyncio.create_task(pool.acquire())
        await stagger_started.wait()
        retry = asyncio.create_task(pool.acquire(a.id))
        await asyncio.sleep(0)
        assert a.id in pool._cid_waiters
        finish_stagger.set()
        assert await original is guest
        assert order[:2] == ["a", "b"]
        release_retry.set()
        with pytest.raises(RuntimeError, match="could not be restarted"):
            await retry
    assert order == ["a", "b", "a"]


async def test_cid_alone_schedules_idle_peers_and_prioritizes_owner(monkeypatch):
    """The first pinned request promotes its owner before the initial background slot."""
    clock = _install_clock_and_threshold(monkeypatch)
    peer, guest, owner = [_FakeClient(key, clock.now) for key in ("peer", "guest", "owner")]
    guest.guest = True
    clock.now += IDLE_REINIT_SECONDS + 1
    pool = _make_pool(peer, guest, owner)
    order: list[str] = []
    init = _FakeClient.init

    async def record(client: _FakeClient) -> None:
        order.append(client.id)
        await init(client)

    async def sleep(delay: float) -> None:
        clock.now += delay

    monkeypatch.setattr(pool_module, "sleep", sleep)
    monkeypatch.setattr(_FakeClient, "init", record)
    assert await pool.acquire(owner.id) is owner
    await asyncio.gather(*pool._recoveries.values())
    assert order == [owner.id, peer.id, guest.id]
    assert peer.last_prompt_time is guest.last_prompt_time is None


@pytest.mark.parametrize("threshold", [0, IDLE_REINIT_SECONDS])
async def test_stopped_peer_rejoins_rotation_while_healthy_client_serves(monkeypatch, threshold):
    """Normal stops recover in the background independently of the idle setting."""
    clock = _install_clock_and_threshold(monkeypatch)
    monkeypatch.setattr(g_config.gemini, "client_idle_reinit_seconds", threshold)
    active = _make_client(clock)
    stopped = _FakeClient("stopped", clock.now)
    stopped._running = False
    pool = _make_pool(active, stopped)
    assert await pool.acquire() is active
    assert stopped.id in pool._recoveries
    await asyncio.gather(*pool._recoveries.values())
    assert await pool.acquire() is stopped
    assert stopped.init_calls == 1


async def test_active_prompt_prevents_idle_reinit(monkeypatch):
    """An in-flight generation is activity, not idleness, even past the threshold."""
    clock = _install_clock_and_threshold(monkeypatch)
    client = _make_client(clock)
    pool = _make_pool(client)
    client.active_prompts = 1

    assert await pool.acquire() is client
    await asyncio.gather(*pool._recoveries.values())

    assert client.close_calls == 0
    assert client.init_calls == 0
    assert not pool._recoveries


async def test_client_crossing_idle_threshold_while_waiting_is_recovered(monkeypatch):
    """A request waits for a client that becomes idle while another recovery is pending."""
    clock = _install_clock_and_threshold(monkeypatch)
    account = _make_client(clock)
    account.last_init_time = clock.now - IDLE_REINIT_SECONDS - 1
    guest = _FakeClient("guest", clock.now - IDLE_REINIT_SECONDS + 10)
    guest.guest = True
    pool = _make_pool(account, guest)
    pool._configured_cookies[guest.id] = None

    async def fail_after_idle_crossing() -> None:
        account.init_calls += 1
        clock.now += 20
        raise RuntimeError("unavailable")

    async def sleep(delay: float) -> None:
        clock.now += delay

    monkeypatch.setattr(account, "init", fail_after_idle_crossing)
    monkeypatch.setattr(pool_module, "sleep", sleep)
    monkeypatch.setattr(pool_module.random, "uniform", lambda low, high: low)

    assert await pool.acquire() is guest
    assert guest.init_calls == 1
    assert not pool._recoveries


async def test_unhealthy_non_guest_client_is_rejected_everywhere(monkeypatch):
    """A non-guest account with a rejected/unavailable status cannot be acquired."""
    clock = _install_clock_and_threshold(monkeypatch)
    client = _make_client(clock)
    client.account_healthy = False
    pool = _make_pool(client)

    for require_account in (False, True):
        with pytest.raises(RuntimeError):
            await pool.acquire(require_account=require_account)
        with pytest.raises(RuntimeError):
            await pool.acquire(client.id, require_account=require_account)

    assert client.last_prompt_time is None


async def test_wrapper_tracks_active_generation_until_completion(monkeypatch):
    """The wrapper clears the active prompt flag when a generation finishes."""
    from gemini_webapi import GeminiClient

    from app.services.client import GeminiClientWrapper

    client = GeminiClientWrapper("a", "__Secure-1PSID=x", impersonate=None)

    async def fake_generate(self: Any, *args: Any, **kwargs: Any) -> str:
        assert self.has_active_prompt()
        return "output"

    monkeypatch.setattr(GeminiClient, "generate_content", fake_generate)
    assert await client.generate_content("hi") == "output"
    assert not client.has_active_prompt()
    assert client.last_prompt_time is not None


async def test_wrapper_tracks_active_stream_until_closed(monkeypatch):
    """A streaming response remains active until the stream finishes or is closed."""
    from gemini_webapi import GeminiClient

    from app.services.client import GeminiClientWrapper

    client = GeminiClientWrapper("a", "__Secure-1PSID=x", impersonate=None)

    async def fake_stream(self: Any, *args: Any, **kwargs: Any):
        assert self.has_active_prompt()
        yield "chunk"

    monkeypatch.setattr(GeminiClient, "generate_content_stream", fake_stream)
    stream = client.generate_content_stream("hi")
    assert not client.has_active_prompt()
    assert await anext(stream) == "chunk"
    assert client.has_active_prompt()
    await stream.aclose()
    assert not client.has_active_prompt()
    assert client.last_prompt_time is not None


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
