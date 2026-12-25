"""GeminiClient pool management with round-robin selection and health tracking."""

import asyncio
import random
import time
from asyncio import sleep
from collections import deque

from loguru import logger

from app.utils import g_config
from app.utils.singleton import Singleton

from .client import GeminiClientWrapper

INIT_STAGGER_MIN_SECONDS = 60
INIT_STAGGER_MAX_SECONDS = 120


class GeminiClientPool(metaclass=Singleton):
    """Pool of GeminiClient instances identified by unique ids."""

    def __init__(self) -> None:
        """Initialize client pool from global configuration."""
        self._clients: list[GeminiClientWrapper] = []
        self._id_map: dict[str, GeminiClientWrapper] = {}
        self._round_robin: deque[GeminiClientWrapper] = deque()
        self._idle_reinit_lock = asyncio.Lock()
        self._idle_queue: dict[str, asyncio.Event] = {}
        self._served_this_round: set[str] = set()
        self._cid_waiters: dict[str, int] = {}
        self._next_idle_reinit_at = 0.0
        self._recoveries: dict[str, asyncio.Task[bool]] = {}
        self._retry_after: dict[str, float] = {}
        self._configured_cookies = {c.id: c.cookies for c in g_config.gemini.clients}

        if len(g_config.gemini.clients) == 0:
            raise ValueError("No Gemini clients configured")

        for c in g_config.gemini.clients:
            client = GeminiClientWrapper(
                client_id=c.id,
                **c.model_dump(exclude={"id"}),
            )
            self._clients.append(client)
            self._id_map[c.id] = client
            self._round_robin.append(client)

    @staticmethod
    def _stagger_delay() -> float:
        """Space initialization attempts to reduce HTTP 429 responses."""
        return random.uniform(INIT_STAGGER_MIN_SECONDS, INIT_STAGGER_MAX_SECONDS)

    async def _init_attempt(self, client: GeminiClientWrapper) -> bool:
        """Run library init; returns True on success."""
        try:
            await client.init()
            self._retry_after.pop(client.id, None)
            return True
        except Exception:
            self._defer_retry(client)
            return False

    def _defer_retry(self, client: GeminiClientWrapper) -> None:
        """Throttle failed attempts independently of normal stops and prompt activity."""
        delay = self._stagger_delay()
        if client.is_guest() and self._configured_cookies.get(client.id):
            delay = max(delay, g_config.gemini.client_idle_reinit_seconds)
        self._retry_after[client.id] = time.monotonic() + delay

    async def init(self) -> None:
        """Initialize all clients in the pool with staggered start times."""
        clients_to_init = [c for c in self._clients if not c.running()]
        for i, client in enumerate(clients_to_init):
            await self._init_attempt(client)

            if i < len(clients_to_init) - 1:
                delay = self._stagger_delay()
                logger.info(f"Staggering next initialization by {delay:.2f}s")
                await sleep(delay)

        success_count = sum(bool(client.running()) for client in self._clients)
        if success_count == 0:
            raise RuntimeError("Failed to initialize any Gemini clients")

    async def acquire(
        self, client_id: str | None = None, require_account: bool = False
    ) -> GeminiClientWrapper:
        """Return a healthy client by id or using round-robin.

        `require_account` excludes guest sessions, for requests they cannot serve at all - file
        uploads. Otherwise a guest is used only once no authenticated client is left.
        """
        if not self._round_robin:
            raise RuntimeError("No Gemini clients configured")

        if client_id and client_id not in self._id_map:
            raise ValueError(f"Client id {client_id} not found")

        # Even pinned traffic should bring idle and stopped peers back into rotation.
        self._schedule_due_recoveries()

        if client_id:
            return await self._acquire_owner(self._id_map[client_id], require_account)

        # Clients that can serve now can cross the idle threshold while this request waits.
        # Recover those within this generation instead of failing on the next readiness check.
        watched = {
            client.id
            for client in self._round_robin
            if client.running()
            and not self._idle_due(client)
            and client.id not in self._retry_after
            and client.id not in self._recoveries
        }
        # Only wait for this generation. Later requests may retry a failed client while
        # another member of this batch is still waiting for its stagger slot.
        pending = self._recoveries.copy()
        while True:
            for key, task in self._schedule_newly_idle(watched).items():
                pending[key] = task
            if ready := self._take_ready(guest=False):
                return ready
            pending = {key: task for key, task in pending.items() if not task.done()}
            if not any(self._can_authenticate(self._id_map[key]) for key in pending):
                if require_account:
                    break
                if ready := self._take_ready(guest=True):
                    logger.warning("No authenticated Gemini client available; using a guest.")
                    return ready
                if not pending:
                    break
            await asyncio.wait(pending.values(), return_when=asyncio.FIRST_COMPLETED)

        if require_account:
            raise RuntimeError(
                "No authenticated Gemini client is available. This request needs a file upload, "
                "which a guest session cannot do - refresh the client cookies."
            )
        raise RuntimeError("No Gemini clients are currently available")

    async def _acquire_owner(
        self, client: GeminiClientWrapper, require_account: bool
    ) -> GeminiClientWrapper:
        """Pin a conversation to its owner and share even a failed recovery result."""
        key = client.id
        task = self._recoveries.get(key)
        if task is not None:
            self._cid_waiters[key] = self._cid_waiters.get(key, 0) + 1
            try:
                if not await asyncio.shield(task):
                    raise RuntimeError(f"Gemini client {key} could not be restarted")
            finally:
                self._cid_waiters[key] -= 1
                if not self._cid_waiters[key]:
                    del self._cid_waiters[key]
        if (
            not client.running()
            or key in self._recoveries
            or key in self._retry_after
            or self._idle_due(client)
        ):
            raise RuntimeError(f"Gemini client {key} is unavailable")
        if require_account and not client.is_healthy():
            raise RuntimeError(f"Gemini client {key} needs an authenticated account")
        if not client.is_healthy() and not client.is_guest():
            raise RuntimeError(f"Gemini client {key} is unavailable")
        client.last_prompt_time = time.time()
        return client

    def _idle_seconds(self, client: GeminiClientWrapper) -> float:
        last_activity = max(
            client.last_init_time,
            client.last_prompt_time or 0.0,
        )
        return time.time() - last_activity

    def _idle_due(self, client: GeminiClientWrapper) -> bool:
        threshold = g_config.gemini.client_idle_reinit_seconds
        return (
            threshold > 0
            and not client.has_active_prompt()
            and self._idle_seconds(client) > threshold
        )

    def _can_authenticate(self, client: GeminiClientWrapper) -> bool:
        return not client.is_guest() or bool(self._configured_cookies.get(client.id))

    def _recovery_priority(self, client: GeminiClientWrapper) -> tuple[bool, bool]:
        return not self._can_authenticate(client), client.is_guest()

    def _take_ready(self, *, guest: bool) -> GeminiClientWrapper | None:
        """Select without yielding so a queued restart cannot race the prompt timestamp."""
        for _ in range(len(self._round_robin)):
            client = self._round_robin[0]
            self._round_robin.rotate(-1)
            if (
                client.id in self._recoveries
                or client.id in self._retry_after
                or not client.running()
                or self._idle_due(client)
            ):
                continue
            if client.is_guest() if guest else client.is_healthy():
                client.last_prompt_time = time.time()
                return client
        return None

    def _schedule_due_recoveries(self) -> None:
        """Schedule recovery for every client that currently needs it."""
        for client in sorted(self._round_robin, key=self._recovery_priority):
            if client.id in self._retry_after or not client.running() or self._idle_due(client):
                self._schedule_recovery(client)

    def _schedule_newly_idle(self, candidates: set[str]) -> dict[str, asyncio.Task[bool]]:
        """Schedule watched clients that became idle or stopped while waiting."""
        scheduled: dict[str, asyncio.Task[bool]] = {}
        for client in sorted(
            (client for client in self._round_robin if client.id in candidates),
            key=self._recovery_priority,
        ):
            if client.running() and not self._idle_due(client):
                continue
            candidates.discard(client.id)
            before = self._recoveries.get(client.id)
            self._schedule_recovery(client)
            task = self._recoveries.get(client.id)
            if before is None and task is not None:
                scheduled[client.id] = task
        return scheduled

    def _schedule_recovery(self, client: GeminiClientWrapper) -> None:
        if client.id in self._recoveries or time.monotonic() < self._retry_after.get(client.id, 0):
            return
        # Register before yielding so a CID can claim the first slot of a new batch.
        turn = asyncio.Event()
        self._idle_queue[client.id] = turn
        if len(self._idle_queue) == 1:
            self._served_this_round.clear()
            turn.set()
        self._recoveries[client.id] = asyncio.create_task(self._recover(client))

    async def _recover(self, client: GeminiClientWrapper) -> bool:
        """Refresh a client without recording prompt activity."""
        try:
            return await self._reinit_idle_client(client)
        except Exception:
            self._defer_retry(client)
            logger.exception(f"Failed to recover Gemini client {client.id}")
            return False
        finally:
            self._recoveries.pop(client.id, None)

    def _next_idle_turn(self) -> asyncio.Event:
        """Prioritize CID waiters within a round, without letting retries starve peers."""
        if self._served_this_round.issuperset(self._idle_queue):
            self._served_this_round.clear()
        for client_id in self._cid_waiters:
            if client_id in self._idle_queue and client_id not in self._served_this_round:
                return self._idle_queue[client_id]
        return next(
            turn for key, turn in self._idle_queue.items() if key not in self._served_this_round
        )

    async def _reinit_idle_client(self, client: GeminiClientWrapper) -> bool:
        """Choose the next client after the stagger so CID requests can move ahead."""
        turn = self._idle_queue[client.id]
        try:
            while True:
                await turn.wait()
                turn.clear()
                async with self._idle_reinit_lock:
                    remaining = self._next_idle_reinit_at - time.monotonic()
                    if remaining > 0:
                        logger.info(f"Staggering next idle re-init by {remaining:.2f}s")
                        await sleep(remaining)
                    next_turn = self._next_idle_turn()
                    if next_turn is not turn:
                        next_turn.set()
                        continue
                    self._served_this_round.add(client.id)
                    try:
                        return await self._restart_idle_session(client)
                    finally:
                        self._next_idle_reinit_at = time.monotonic() + self._stagger_delay()
        finally:
            del self._idle_queue[client.id]
            # A cancelled waiter may already have received the next turn.
            if self._idle_queue and not self._idle_reinit_lock.locked():
                self._next_idle_turn().set()

    async def _restart_idle_session(self, client: GeminiClientWrapper) -> bool:
        if client.running():
            try:
                await client.close()
            except Exception:
                logger.exception(
                    f"Failed to close idle Gemini client {client.id}; "
                    "attempting reinitialization anyway."
                )
        # Guest fallback can detach the library session from its shared cookie jar.
        cookies = self._configured_cookies.get(client.id)
        if client.is_guest() and cookies:
            client.cookies = cookies
        return await self._init_attempt(client)

    @property
    def clients(self) -> list[GeminiClientWrapper]:
        """Return managed clients."""
        return self._clients

    async def close(self) -> None:
        """Close all clients in the pool."""
        if not self._clients:
            return

        logger.info(f"Closing {len(self._clients)} Gemini clients...")
        recoveries = list(self._recoveries.values())
        for task in recoveries:
            task.cancel()
        await asyncio.gather(*recoveries, return_exceptions=True)
        self._recoveries.clear()
        self._idle_queue.clear()
        await asyncio.gather(
            *(client.close() for client in self._clients if client.running()),
            return_exceptions=True,
        )
        logger.info("All Gemini clients closed.")

    def status(self) -> dict[str, bool]:
        """Return healthy status for each client."""
        return {client.id: client.is_healthy() for client in self._clients}

    async def delete_chat(self, client_id: str, cid: str) -> bool:
        """Delete a remote chat from Google for a given client."""
        client = self._id_map.get(client_id)
        if not client:
            logger.warning(
                f"Cannot delete chat {cid}: client {client_id} not found in pool. "
                "Dropping pending deletion."
            )
            return True
        if client.is_guest():
            logger.warning(
                f"Cannot delete remote chat {cid}: client {client_id} "
                "is currently unauthenticated (guest session)"
            )
            return False
        try:
            if not client.running():
                self._schedule_recovery(client)
            task = self._recoveries.get(client_id)
            if task is not None and not await asyncio.shield(task):
                return False
            if not client.running() or client.is_guest():
                return False
            await client.delete_chat(cid)
            if client.latest_chat_cid == cid:
                client.latest_chat_cid = None
            logger.info(f"Deleted remote chat {cid} on Google for client {client_id}")
            return True
        except Exception as e:
            logger.warning(f"Failed to delete remote chat {cid} for client {client_id}: {e}")
            return False
