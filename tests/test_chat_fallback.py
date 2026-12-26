"""Exercise history replay at the boundary where processSession reports errors."""

from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from gemini_webapi.constants import ErrorCode
from gemini_webapi.exceptions import (
    APIError,
    AuthError,
    ModelInvalidError,
    TemporarilyBlockedError,
    UsageLimitExceededError,
)
from gemini_webapi.types import Candidate, ModelOutput
from gemini_webapi.utils.error_handling import raise_if_error

from app.models.core import AppMessage, ConversationInStore
from app.server.chat import _send_with_internal_fallback
from app.services.client import GeminiClientWrapper


def _error(code: ErrorCode | str, expected: type[Exception] = APIError) -> Exception:
    """Decode a WebChannel frame using the same parser as the upstream stream reader."""
    with pytest.raises(expected) as caught:
        raise_if_error({"error": {"details": [{"code": code, "message": "Rejected turn"}]}})
    return caught.value


def _chunk(text: str) -> ModelOutput:
    return ModelOutput(metadata=["c", "r", "rc"], candidates=[Candidate(rcid="rc", text=text)])


async def _stream(*events: ModelOutput | Exception):
    for event in events:
        if isinstance(event, Exception):
            raise event
        yield event


class _Turn:
    """A cached prefix, a follow-up, and two independent upstream sessions."""

    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.stored = ConversationInStore(
            model="gemini-3-pro",
            client_id="original",
            metadata=["c_old", "r_old", "rc_old"],
            messages=[
                AppMessage(role="user", content="Remember seven"),
                AppMessage(role="assistant", content="OK"),
            ],
        )
        self.tail = [AppMessage(role="user", content="Which number?")]
        self.history = self.stored.messages + self.tail
        self.db = Mock()
        self.session = Mock(send_message=AsyncMock())
        self.client = Mock()
        self.fresh = Mock(send_message=AsyncMock())
        self.replacement = Mock()
        self.replacement.start_chat.return_value = self.fresh
        self.pool = Mock(acquire=AsyncMock(return_value=self.replacement))

    async def send(self, *, stream: bool, reuse: bool = True):
        return await _send_with_internal_fallback(
            pool=self.pool,
            db=self.db,
            resolved_model=self.stored.model,
            session=self.session,
            client=self.client,
            current_input="Which number?",
            files=[],
            full_prepared_messages=self.history,
            prepared_messages=self.tail if reuse else self.history,
            stored_conversation=self.stored if reuse else None,
            tmp_dir=self.tmp_path,
            stream=stream,
            temporary=True,
            thinking_level="low",
            tool="image",
            image_options={"aspect_ratio": "1:1"},
        )

    def assert_no_replay(self):
        self.db.evict.assert_not_called()
        self.pool.acquire.assert_not_called()
        assert (
            self.session.send_message.call_count + self.session.send_message_stream.call_count == 1
        )


@pytest.fixture
def turn(tmp_path: Path) -> _Turn:
    """Isolate each attempt from the network and persistent storage."""
    return _Turn(tmp_path)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (ErrorCode.MISMATCHED_BARD_MODE, ModelInvalidError),
        (ErrorCode.MODEL_HEADER_INVALID, ModelInvalidError),
    ],
)
async def test_rejected_reuse_replays_full_history_once(turn: _Turn, stream, code, expected):
    """A rejection before output must switch sessions and preserve options and chunk order."""
    error = _error(code, expected)
    first, last = _chunk("Se"), _chunk("Seven")
    turn.session.send_message.side_effect = error
    turn.session.send_message_stream.return_value = _stream(error)
    turn.fresh.send_message.return_value = last
    turn.fresh.send_message_stream.return_value = _stream(first, last)

    output, session, client, messages = await turn.send(stream=stream)

    turn.db.evict.assert_called_once_with(turn.stored)
    turn.pool.acquire.assert_awaited_once_with(require_account=True)
    turn.replacement.usable_model.assert_called_once_with(turn.stored.model)
    turn.replacement.start_chat.assert_called_once_with(
        model=turn.replacement.usable_model.return_value
    )
    assert session is turn.fresh
    assert client is turn.replacement
    assert messages == turn.history
    if stream:
        assert not isinstance(output, ModelOutput)
        assert [chunk async for chunk in output] == [first, last]
        original, replay = turn.session.send_message_stream, turn.fresh.send_message_stream
    else:
        assert output is last
        original, replay = turn.session.send_message, turn.fresh.send_message
    original.assert_called_once()
    assert original.call_args.args == ("Which number?",)
    text, files = await GeminiClientWrapper.process_conversation(turn.history, turn.tmp_path)
    replay.assert_called_once_with(
        text,
        files=files,
        temporary=True,
        thinking_level="low",
        tool="image",
        image_options={"aspect_ratio": "1:1"},
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (ErrorCode.USER_OUT_OF_GENERATION_QUOTA, UsageLimitExceededError),
        (ErrorCode.RESOURCE_EXHAUSTED, TemporarilyBlockedError),
        (ErrorCode.UNAUTHENTICATED, AuthError),
        (ErrorCode.INTERNAL, APIError),
        (ErrorCode.REQUESTED_PARENT_ID_NOT_IN_HISTORY, APIError),
        ("REQUESTED_PARENT_ID_NOT_IN_HISTORY", APIError),
        (ErrorCode.INVALID_REQUEST_ID, APIError),
        (ErrorCode.INVALID_RESPONSE_ID, APIError),
        (ErrorCode.NOT_AVAILABLE_IN_LOCATION, APIError),
    ],
)
async def test_unrelated_failure_preserves_cached_turn(turn: _Turn, stream, code, expected):
    """Quota, authentication and server errors must propagate without a second send."""
    error = _error(code, expected)
    turn.session.send_message.side_effect = error
    turn.session.send_message_stream.return_value = _stream(error)
    with pytest.raises(expected) as caught:
        await turn.send(stream=stream)
    assert caught.value is error
    turn.assert_no_replay()


async def test_history_code_in_unrelated_error_message_does_not_trigger_replay(turn: _Turn):
    """Only the upstream status should identify a stale turn."""
    with pytest.raises(APIError) as caught:
        raise_if_error({"error": {"code": 1013, "message": "Request 1097 failed"}})
    turn.session.send_message.side_effect = caught.value
    with pytest.raises(APIError) as propagated:
        await turn.send(stream=False)
    assert propagated.value is caught.value
    turn.assert_no_replay()


async def test_no_replay_without_cached_metadata(turn: _Turn):
    """Only a reused conversation can have a stale prefix to discard."""
    error = _error(ErrorCode.MISMATCHED_BARD_MODE, ModelInvalidError)
    turn.session.send_message.side_effect = error
    with pytest.raises(ModelInvalidError) as caught:
        await turn.send(stream=False, reuse=False)
    assert caught.value is error
    turn.assert_no_replay()


async def test_no_replay_after_first_chunk(turn: _Turn):
    """Once output has started, switching conversations would duplicate the answer."""
    first = _chunk("Se")
    error = _error(ErrorCode.MODEL_HEADER_INVALID, ModelInvalidError)
    turn.session.send_message_stream.return_value = _stream(first, error)
    output, session, client, messages = await turn.send(stream=True)
    assert session is turn.session
    assert client is turn.client
    assert messages == turn.tail
    assert not isinstance(output, ModelOutput)
    assert await anext(output) is first
    with pytest.raises(ModelInvalidError) as caught:
        await anext(output)
    assert caught.value is error
    turn.assert_no_replay()


async def test_replay_failure_propagates_before_stream_is_returned(turn: _Turn):
    """The first chunk of the replacement stream is also awaited, with no third attempt."""
    error = _error(ErrorCode.MISMATCHED_BARD_MODE, ModelInvalidError)
    turn.session.send_message_stream.return_value = _stream(error)
    second = _error(ErrorCode.INVALID_RESPONSE_ID)
    turn.fresh.send_message_stream.return_value = _stream(second)
    with pytest.raises(APIError) as caught:
        await turn.send(stream=True)
    assert caught.value is second
    turn.db.evict.assert_called_once_with(turn.stored)
    turn.pool.acquire.assert_awaited_once()
    turn.fresh.send_message_stream.assert_called_once()
