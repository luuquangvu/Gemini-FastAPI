"""Citation spans and annotation events on the two OpenAI-compatible endpoints."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import msgspec
import pytest
from fastapi import Request
from fastapi.responses import StreamingResponse
from gemini_webapi.types import Candidate, Citation, ModelOutput

from app.server import chat
from app.utils.citations import CitationIndex

URL = "https://example.org/article"
OTHER_URL = "http://example.org/other"


@pytest.mark.parametrize(
    "url", [None, "", "javascript:alert(1)", "https://", "https:///path", "https://a b"]
)
def test_invalid_citation_urls(url):
    """Reject missing, unsafe and malformed source addresses."""
    index = CitationIndex([Citation(id=1, url=url)])
    assert not index.has_sources
    index.update([Citation(id=2, url=URL)])
    assert index.has_sources


@pytest.mark.parametrize("responses", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("structured", [False, True])
async def test_citation_output(monkeypatch, tmp_path, responses, stream, structured):
    """Match grouped and repeated markers after filtering and preserve JSON literals."""
    text = '{"a":"[cite: 2]"}' if structured else "  🌍 [cite: 2, 1, 3, 4] again [cite: 2]"
    sources = [
        Citation(id=1, url=URL, title="Example"),
        Citation(id=2, url=OTHER_URL),
        Citation(id=3, url="javascript:alert(1)"),
    ]
    split = text.index("cite") + 2

    def output(full_text, delta, citations):
        return ModelOutput(
            metadata=["c", "r", "rc"],
            candidates=[
                Candidate(rcid="rc", text=full_text, text_delta=delta, citations=citations)
            ],
        )

    async def chunks():
        yield output(text[:split], text[:split], sources)
        # The final bracket arrives only in the authoritative text.
        yield output(text, text[split:-1], [])

    session = SimpleNamespace(metadata=["c", "r", "rc"])
    client = SimpleNamespace(id="client")
    messages = [chat.AppMessage(role="user", content="hi")]
    upstream = chunks() if stream else output(text, text, sources)
    monkeypatch.setattr(chat, "GeminiClientPool", object)
    monkeypatch.setattr(chat, "LMDBConversationStore", object)
    monkeypatch.setattr(chat, "_resolve_model_name", lambda _, name: name)
    monkeypatch.setattr(chat, "_persist_conversation", lambda *args: None)
    monkeypatch.setattr(
        chat, "_find_reusable_session", AsyncMock(return_value=(session, client, messages, None))
    )
    monkeypatch.setattr(
        chat,
        "_send_with_internal_fallback",
        AsyncMock(return_value=(upstream, session, client, messages)),
    )
    raw = Request({"type": "http", "scheme": "http", "path": "/", "headers": []})
    body = {"model": "gemini-3-pro", "stream": stream}
    if structured:
        body["response_format"] = {"type": "json_object"}
    if responses:
        body["input"] = "hi"
        result = await chat.create_response(
            chat.ResponseCreateRequest.model_validate(body), raw, tmp_dir=tmp_path
        )
    else:
        body["messages"] = [{"role": "user", "content": "hi"}]
        result = await chat.create_chat_completion(
            chat.ChatCompletionRequest.model_validate(body), raw, tmp_dir=tmp_path
        )

    if isinstance(result, StreamingResponse):
        events = []
        async for frame in result.body_iterator:
            assert isinstance(frame, str)
            for line in frame.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    events.append(msgspec.json.decode(line[6:]))
        if responses:
            types = [event["type"] for event in events]
            assert types[-1] == "response.completed"
            item = next(i for i in events[-1]["response"]["output"] if i["type"] == "message")
            part = item["content"][0]
            visible = "".join(
                e["delta"] for e in events if e["type"] == "response.output_text.delta"
            )
            assert (
                visible == part["text"] == events[types.index("response.output_text.done")]["text"]
            )
            assert events[types.index("response.content_part.done")]["part"] == part
            added = [e for e in events if e["type"] == "response.output_text.annotation.added"]
            annotations = [e["annotation"] for e in added]
            assert annotations == part["annotations"]
            for index, event in enumerate(added):
                assert event["item_id"] == item["id"]
                assert event["output_index"] == event["content_index"] == 0
                assert event["annotation_index"] == index
                assert events.index(event) < types.index("response.output_text.done")
        else:
            deltas = [event["choices"][0]["delta"] for event in events]
            visible = "".join(delta.get("content", "") for delta in deltas)
            annotations = [a for delta in deltas for a in delta.get("annotations", [])]
    elif responses:
        item = next(i for i in result.model_dump()["output"] if i["type"] == "message")
        part = item["content"][0]
        visible, annotations = part["text"], part["annotations"]
    else:
        message = result.model_dump()["choices"][0]["message"]
        visible, annotations = message["content"], message["annotations"]

    if structured:
        assert msgspec.json.decode(visible) == {"a": "[cite: 2]"}
        assert annotations == []
        return
    assert visible == (text if stream else text.strip())
    assert all(a["type"] == "url_citation" for a in annotations)
    fields = annotations if responses else [a["url_citation"] for a in annotations]
    assert [a["url"] for a in fields] == [OTHER_URL, URL, OTHER_URL]
    assert [a["title"] for a in fields] == [OTHER_URL, "Example", OTHER_URL]
    assert [visible[a["start_index"] : a["end_index"]] for a in fields] == [
        "[cite: 2, 1, 3, 4]",
        "[cite: 2, 1, 3, 4]",
        "[cite: 2]",
    ]
