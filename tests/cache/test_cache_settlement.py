"""End-to-end contracts for cache-key identity, streaming completeness gating,
idempotent usage settlement and observable success/failure/cancel outcomes.

All tests are offline: provider payloads are explicit SDK objects / plain
namespaces, and the HTTP-level test uses the OpenAI SDK mock transport.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Generator
from typing import Any

import pytest
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionChunk,
)
from openai.types.chat.chat_completion import Choice
from pydantic import BaseModel

import instructor
from instructor.cache import (
    AutoCache,
    CacheObserver,
    CallOutcome,
    CallOutcomeStatus,
    SettlementKind,
    key_fingerprint,
    make_cache_key,
    make_request_cache_key,
)
from instructor.v2.core.hooks import Hooks
from instructor.v2.core.mode import Mode
from instructor.v2.core.patch import patch
from instructor.v2.core.providers import Provider
from instructor.v2.dsl.partial import Partial


class Answer(BaseModel):
    value: int


class OtherAnswer(BaseModel):
    value: int


SECRET_PROMPT = "TOP-SECRET-PROMPT-7f3a9c2e"


# ---------------------------------------------------------------------------
# Cache key coverage and sensitive-data handling
# ---------------------------------------------------------------------------


def test_make_cache_key_covers_semantic_request_fields() -> None:
    base: dict[str, Any] = dict(
        messages=[{"role": "user", "content": "hello"}],
        model="local-model",
        response_model=None,
    )

    def key(**request_kwargs: Any) -> str:
        return make_cache_key(**base, request_kwargs=request_kwargs)

    assert key(temperature=0.0) != key(temperature=0.9)
    assert key(temperature=0.2, seed=4) == key(seed=4, temperature=0.2)

    tools_a = [
        {"type": "function", "function": {"name": "extract_a", "parameters": {}}}
    ]
    tools_b = [
        {"type": "function", "function": {"name": "extract_b", "parameters": {}}}
    ]
    assert key(tools=tools_a) != key(tools=tools_b)
    assert key(tools=tools_a) == key(tools=tools_a)

    assert key(tool_choice="auto") != key(
        tool_choice={"type": "function", "function": {"name": "extract_a"}}
    )
    assert key(response_format={"type": "json_object"}) != key(
        response_format={"type": "text"}
    )
    assert key(stream=True) != key(stream=False)
    assert key(top_p=0.9) != key(top_p=0.1)


def test_make_cache_key_identifies_response_model_class() -> None:
    def request_key(model_cls: type[BaseModel]) -> str | None:
        return make_request_cache_key(
            request={"model": "local"},
            args=(),
            response_model=model_cls,
            provider="openai",
            mode="json",
            namespace="contract",
            context=None,
            strict=True,
        )

    assert request_key(Answer) == request_key(Answer)
    # Identical JSON schema, distinct response-model identity -> no collision.
    assert request_key(Answer) != request_key(OtherAnswer)


def test_cache_key_is_opaque_hex_and_never_contains_prompt_text() -> None:
    key = make_cache_key(
        messages=[{"role": "user", "content": SECRET_PROMPT}],
        model="local-model",
        response_model=Answer,
        mode="json",
        request_kwargs={"temperature": 0.0, "tools": [{"x": 1}]},
    )
    assert re.fullmatch(r"[0-9a-f]{64}", key)
    assert SECRET_PROMPT not in key
    assert key_fingerprint(key) == key[:12]
    assert key_fingerprint(None) is None


# ---------------------------------------------------------------------------
# Observer / ledger semantics
# ---------------------------------------------------------------------------


def test_observer_settles_once_and_counts_duplicates() -> None:
    obs = CacheObserver(name="test")
    first = obs.settle_usage(
        settlement_id="call-1",
        kind=SettlementKind.MISS,
        outcome=CallOutcomeStatus.SUCCESS,
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    # A late/duplicate settlement (e.g. a final chunk arriving after close)
    # must not add tokens or records.
    duplicate = obs.settle_usage(
        settlement_id="call-1",
        kind=SettlementKind.MISS,
        outcome=CallOutcomeStatus.SUCCESS,
        usage=CompletionUsage(
            prompt_tokens=999, completion_tokens=999, total_tokens=1998
        ),
    )
    assert duplicate is first
    snap = obs.snapshot()
    assert snap.settled == 1
    assert len(snap.records) == 1
    assert snap.total_tokens == 15
    assert snap.prompt_tokens == 10
    assert snap.completion_tokens == 5
    assert snap.duplicates == 1


def test_observer_records_hit_replay_cancel_and_outcomes() -> None:
    from instructor.cache import CallOutcome

    obs = CacheObserver()
    obs.settle_usage(
        settlement_id="h1",
        kind=SettlementKind.HIT,
        outcome=CallOutcomeStatus.SUCCESS,
        usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    )
    obs.record_outcome(CallOutcome(call_id="h1", status="success", cache_status="hit"))
    obs.settle_usage(
        settlement_id="r1",
        kind=SettlementKind.REPLAY,
        outcome=CallOutcomeStatus.SUCCESS,
        usage={"input_tokens": 4, "output_tokens": 6},
    )
    obs.record_outcome(CallOutcome(call_id="r1", status="success", cache_status="hit"))
    cancel_record = obs.settle_usage(
        settlement_id="c1",
        kind=SettlementKind.CANCEL,
        outcome=CallOutcomeStatus.CANCELLED,
        usage=None,
        complete=False,
    )
    obs.record_outcome(
        CallOutcome(
            call_id="c1",
            status="cancelled",
            cache_status="miss",
            usage=cancel_record,
        )
    )
    snap = obs.snapshot()
    assert snap.hits == 0  # cache counter is driven by record_cache_hit
    assert snap.replays == 1
    assert snap.cancellations == 1
    assert snap.total_tokens == 5 + 10  # replay derived 4+6
    assert [r.kind for r in snap.records] == ["hit", "replay", "cancel"]
    assert snap.records[-1].complete is False
    assert [o.status for o in snap.outcomes] == ["success", "success", "cancelled"]


def test_observer_listeners_and_release_are_confirmable_and_idempotent() -> None:
    obs = CacheObserver()
    events: list[Any] = []
    unsubscribe = obs.subscribe(events.append)
    obs.settle_usage(
        settlement_id="x",
        kind="miss",
        outcome="success",
        usage={"total_tokens": 1},
    )
    assert len(events) == 1
    assert events[0].type == "usage:settled"

    # Unsubscribing through the returned handle stops delivery.
    unsubscribe()
    obs.settle_usage(
        settlement_id="y", kind="miss", outcome="success", usage={"total_tokens": 1}
    )
    assert len(events) == 1

    # A second listener + close detaches everything and reports the release.
    obs.subscribe(events.append)
    release = obs.close()
    assert release.released is True
    assert release.listeners_removed == 1
    assert release.records == 2
    assert release.detail
    # Repeated release is safe and does not raise or accumulate anything.
    again = obs.close()
    assert again is release
    with pytest.raises(RuntimeError, match="closed"):
        obs.subscribe(lambda _event: None)


def test_observer_event_payloads_never_contain_prompt_text() -> None:
    obs = CacheObserver()
    seen: list[dict[str, Any]] = []
    obs.subscribe(lambda event: seen.append(event.to_dict()))
    obs.record_cache_hit(key="a" * 64)
    obs.record_outcome(
        CallOutcome(
            call_id="c",
            status="success",
            cache_status="hit",
            key_fingerprint="a" * 12,
            model="local",
        )
    )
    blob = json.dumps(seen, default=str)
    assert SECRET_PROMPT not in blob


# ---------------------------------------------------------------------------
# Offline provider fakes
# ---------------------------------------------------------------------------


def _usage(prompt: int = 10, completion: int = 5, total: int = 15) -> CompletionUsage:
    return CompletionUsage(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=total
    )


def _json_completion(
    content: str, usage: CompletionUsage | None = None
) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-fake",
        created=0,
        model="local-model",
        object="chat.completion",
        choices=[
            Choice(
                finish_reason="stop",
                index=0,
                message=ChatCompletionMessage(role="assistant", content=content),
            )
        ],
        usage=usage or _usage(),
    )


def _content_chunk(
    text: str,
    *,
    finish_reason: str | None = None,
    usage: CompletionUsage | None = None,
    model: str = "local-model",
    tool_arguments: str | None = None,
) -> ChatCompletionChunk:
    if tool_arguments is not None:
        delta: Any = {
            "role": "assistant",
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "PartialAnswer", "arguments": tool_arguments},
                }
            ],
            "content": None,
        }
    else:
        delta = {"role": "assistant", "content": text}
    return ChatCompletionChunk(
        id="chatcmpl-stream",
        created=0,
        model=model,
        object="chat.completion.chunk",
        choices=[
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
        usage=usage,
    )


def _usage_only_chunk(
    usage: CompletionUsage, model: str = "local-model"
) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chatcmpl-stream",
        created=0,
        model=model,
        object="chat.completion.chunk",
        choices=[],
        usage=usage,
    )


def _sync_chunk_source(
    chunks: list[Any], closed: list[bool] | None = None
) -> Generator[Any, None, None]:
    try:
        yield from chunks
    finally:
        if closed is not None:
            closed.append(True)


async def _async_chunk_source(
    chunks: list[Any], closed: list[bool] | None = None
) -> AsyncGenerator[Any, None]:
    try:
        for chunk in chunks:
            yield chunk
    finally:
        if closed is not None:
            closed.append(True)


# ---------------------------------------------------------------------------
# Sync non-stream: hit/miss accounting, legacy usage hook, key isolation
# ---------------------------------------------------------------------------


def test_sync_miss_then_hit_settles_verifiable_usage_and_keeps_usage_hook() -> None:
    calls = {"n": 0}
    usage_events: list[int] = []
    cache_events: list[dict[str, Any]] = []
    outcome_events: list[dict[str, Any]] = []

    def fake_create(*_args: Any, **_kwargs: Any) -> ChatCompletion:
        calls["n"] += 1
        return _json_completion(Answer(value=42).model_dump_json(), _usage(10, 5, 15))

    hooks = Hooks()
    hooks.on(
        "completion:usage", lambda usage, **_kw: usage_events.append(usage.total_tokens)
    )
    hooks.on("cache:hit", lambda payload: cache_events.append(payload))
    hooks.on(
        "call:outcome",
        lambda payload: outcome_events.append(
            payload.to_dict() if hasattr(payload, "to_dict") else dict(payload)
        ),
    )

    create = patch(create=fake_create, mode=Mode.JSON, provider=Provider.OPENAI)
    cache = AutoCache(maxsize=10)
    observer = CacheObserver()
    messages = [{"role": "user", "content": "return 42"}]

    first = create(
        messages=messages,
        response_model=Answer,
        max_retries=0,
        cache=cache,
        usage_ledger=observer,
        hooks=hooks,
    )
    assert first.value == 42
    assert calls["n"] == 1
    # The legacy cumulative-usage callback still fires exactly once for the
    # live (miss) call with the provider's verifiable totals.
    assert usage_events == [15]

    second = create(
        messages=list(messages),
        response_model=Answer,
        max_retries=0,
        cache=cache,
        usage_ledger=observer,
        hooks=hooks,
    )
    assert second.value == 42
    assert calls["n"] == 1, "identical request must be served from cache"

    snap = observer.snapshot()
    assert snap.hits == 1
    assert snap.misses == 1
    assert snap.stores == 1
    assert [r.kind for r in snap.records] == ["miss", "hit"]
    hit_record = snap.records[1]
    assert hit_record.total_tokens == 15
    assert hit_record.prompt_tokens == 10
    assert hit_record.completion_tokens == 5
    assert hit_record.outcome == "success"
    assert cache_events and cache_events[0]["usage"]["total_tokens"] == 15
    # The Hooks bus observes a terminal outcome for both the miss and the hit,
    # with the hit tagged cache_status="hit".
    assert [event["status"] for event in outcome_events] == ["success", "success"]
    assert outcome_events[0]["cache_status"] == "miss"
    assert outcome_events[1]["cache_status"] == "hit"
    assert outcome_events[1]["usage"]["kind"] == "hit"
    # The cached model replays its raw usage for create_with_completion parity.
    assert second._raw_response.usage.total_tokens == 15  # type: ignore[attr-defined]


def test_sync_temperature_and_prompt_are_isolated_integrated() -> None:
    calls = {"n": 0}

    def fake_create(*_args: Any, **kwargs: Any) -> ChatCompletion:
        calls["n"] += 1
        temp = kwargs.get("temperature", 0)
        return _json_completion(
            Answer(value=int(temp * 100)).model_dump_json(), _usage(1, 1, 2)
        )

    create = patch(create=fake_create, mode=Mode.JSON, provider=Provider.OPENAI)
    cache = AutoCache()
    observer = CacheObserver()
    messages = [{"role": "user", "content": SECRET_PROMPT}]

    cool = create(
        messages=messages,
        response_model=Answer,
        max_retries=0,
        cache=cache,
        usage_ledger=observer,
        temperature=0.0,
    )
    warm = create(
        messages=list(messages),
        response_model=Answer,
        max_retries=0,
        cache=cache,
        usage_ledger=observer,
        temperature=0.9,
    )
    assert cool.value == 0
    assert warm.value == 90
    assert calls["n"] == 2
    records = observer.records
    assert records[0].key != records[1].key
    assert all(re.fullmatch(r"[0-9a-f]{64}", r.key or "") for r in records)
    assert all(SECRET_PROMPT not in (r.key or "") for r in records)
    blob = json.dumps(observer.snapshot().to_dict(), default=str)
    assert SECRET_PROMPT not in blob


def test_sync_provider_failure_records_failure_and_preserves_exception() -> None:
    from instructor.v2.core.errors import InstructorRetryException

    def fake_create(*_args: Any, **_kwargs: Any) -> ChatCompletion:
        raise RuntimeError("provider unavailable")

    create = patch(create=fake_create, mode=Mode.JSON, provider=Provider.OPENAI)
    observer = CacheObserver()
    # The retry layer preserves the established external error semantics:
    # a non-retryable provider error is wrapped in InstructorRetryException.
    with pytest.raises(InstructorRetryException) as exc_info:
        create(
            messages=[{"role": "user", "content": "hi"}],
            response_model=Answer,
            max_retries=0,
            usage_ledger=observer,
        )
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    snap = observer.snapshot()
    assert snap.failures == 1
    assert snap.outcomes[0].status == "failure"
    assert snap.outcomes[0].error_type == "RuntimeError"
    assert snap.records[0].kind == "miss"
    assert snap.records[0].outcome == "failure"


# ---------------------------------------------------------------------------
# Sync streaming: complete-only cache write, replay, cancel, truncation
# ---------------------------------------------------------------------------

PartialAnswer = Partial[Answer]


def test_sync_partial_stream_caches_only_after_complete_validation_and_replays() -> (
    None
):
    calls = {"n": 0}
    closed: list[bool] = []
    chunks = [
        _content_chunk('{"value":', model="stream-model"),
        _content_chunk("42}", model="stream-model"),
        _usage_only_chunk(_usage(11, 7, 18), model="stream-model"),
    ]

    def fake_create(*_args: Any, **_kwargs: Any) -> Generator[Any, None, None]:
        calls["n"] += 1
        return _sync_chunk_source(chunks, closed)

    create = patch(create=fake_create, mode=Mode.JSON, provider=Provider.OPENAI)
    cache = AutoCache(maxsize=10)
    observer = CacheObserver()
    messages = [{"role": "user", "content": "stream the answer"}]

    stream = create(
        messages=messages,
        response_model=PartialAnswer,
        stream=True,
        max_retries=0,
        cache=cache,
        usage_ledger=observer,
    )
    snapshots = list(stream)
    assert snapshots[-1].value == 42
    assert calls["n"] == 1
    assert closed == [True]  # the provider chunk source was released

    # The complete stream was written exactly once.
    assert len(cache._cache) == 1  # type: ignore[attr-defined]
    snap = observer.snapshot()
    assert snap.stores == 1
    miss = snap.records[0]
    assert miss.kind == "miss"
    assert miss.complete is True
    assert miss.total_tokens == 18
    assert miss.model == "stream-model"
    assert snap.outcomes[0].status == "success"

    # A second identical streaming call replays from cache without provider I/O.
    replay = create(
        messages=list(messages),
        response_model=PartialAnswer,
        stream=True,
        max_retries=0,
        cache=cache,
        usage_ledger=observer,
    )
    replayed = list(replay)
    assert replayed[-1].value == 42
    assert calls["n"] == 1
    snap = observer.snapshot()
    assert any(r.kind == "replay" and r.total_tokens == 18 for r in snap.records)
    assert len(cache._cache) == 1  # type: ignore[attr-defined]


def test_sync_partial_stream_early_close_is_cancelled_and_not_cached() -> None:
    calls = {"n": 0}
    closed: list[bool] = []
    chunks = [
        _content_chunk('{"value":1'),
        _content_chunk("}"),
        _usage_only_chunk(_usage(3, 2, 5)),
    ]

    def fake_create(*_args: Any, **_kwargs: Any) -> Generator[Any, None, None]:
        calls["n"] += 1
        return _sync_chunk_source(chunks, closed)

    create = patch(create=fake_create, mode=Mode.JSON, provider=Provider.OPENAI)
    cache = AutoCache()
    observer = CacheObserver()

    stream = create(
        messages=[{"role": "user", "content": "partial"}],
        response_model=PartialAnswer,
        stream=True,
        max_retries=0,
        cache=cache,
        usage_ledger=observer,
    )
    first = next(stream)
    assert first is not None
    stream.close()

    assert calls["n"] == 1
    assert closed == [True], "closing the stream must release the source"
    assert len(cache._cache) == 0  # type: ignore[attr-defined]
    snap = observer.snapshot()
    assert snap.cancellations == 1
    assert len(snap.records) == 1
    record = snap.records[0]
    assert record.kind == "cancel"
    assert record.outcome == "cancelled"
    assert record.complete is False
    assert snap.outcomes[0].status == "cancelled"

    # Closing again is harmless and must not settle a second time.
    stream.close()
    assert len(observer.records) == 1


def test_sync_iterable_truncated_stream_fails_and_is_not_cached() -> None:
    from instructor.v2.core.errors import IncompleteOutputException

    closed: list[bool] = []
    # A task object left open: the Iterable scanner reports truncation rather
    # than silently returning a half item.
    chunks = [_content_chunk('{"tasks":[{"value":1')]

    def fake_create(*_args: Any, **_kwargs: Any) -> Generator[Any, None, None]:
        return _sync_chunk_source(chunks, closed)

    create = patch(create=fake_create, mode=Mode.JSON, provider=Provider.OPENAI)
    cache = AutoCache()
    observer = CacheObserver()

    stream = create(
        messages=[{"role": "user", "content": "list"}],
        response_model=list[Answer],
        stream=True,
        max_retries=0,
        cache=cache,
        usage_ledger=observer,
    )
    with pytest.raises(IncompleteOutputException):
        list(stream)

    assert closed == [True]
    assert len(cache._cache) == 0  # type: ignore[attr-defined]
    snap = observer.snapshot()
    assert snap.failures == 1
    assert snap.outcomes[0].status == "failure"
    assert snap.stores == 0


# ---------------------------------------------------------------------------
# Async streaming: cancellation settlement and replay
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_partial_stream_aclose_settles_cancelled_once() -> None:
    closed: list[bool] = []
    chunks = [_content_chunk('{"value":1'), _content_chunk("}")]

    async def fake_create(*_args: Any, **_kwargs: Any) -> AsyncGenerator[Any, None]:
        return _async_chunk_source(chunks, closed)

    create = patch(create=fake_create, mode=Mode.JSON, provider=Provider.OPENAI)
    cache = AutoCache()
    observer = CacheObserver()

    stream = await create(
        messages=[{"role": "user", "content": "partial"}],
        response_model=PartialAnswer,
        stream=True,
        max_retries=0,
        cache=cache,
        usage_ledger=observer,
    )
    first = await stream.__anext__()
    assert first is not None
    await stream.aclose()

    assert closed == [True]
    assert len(cache._cache) == 0  # type: ignore[attr-defined]
    snap = observer.snapshot()
    assert snap.cancellations == 1
    assert len(snap.records) == 1
    assert snap.records[0].kind == "cancel"
    await stream.aclose()
    assert len(observer.records) == 1


@pytest.mark.asyncio
async def test_async_partial_stream_success_caches_and_replays() -> None:
    calls = {"n": 0}
    chunks = [
        _content_chunk('{"value":', model="async-model"),
        _content_chunk("7}", model="async-model"),
        _usage_only_chunk(_usage(2, 3, 5)),
    ]

    async def fake_create(*_args: Any, **_kwargs: Any) -> AsyncGenerator[Any, None]:
        calls["n"] += 1
        return _async_chunk_source(chunks)

    create = patch(create=fake_create, mode=Mode.JSON, provider=Provider.OPENAI)
    cache = AutoCache()
    observer = CacheObserver()
    messages = [{"role": "user", "content": "async stream"}]

    stream = await create(
        messages=messages,
        response_model=PartialAnswer,
        stream=True,
        max_retries=0,
        cache=cache,
        usage_ledger=observer,
    )
    items = [item async for item in stream]
    assert items[-1].value == 7
    assert calls["n"] == 1
    assert observer.records[0].total_tokens == 5

    replay = await create(
        messages=list(messages),
        response_model=PartialAnswer,
        stream=True,
        max_retries=0,
        cache=cache,
        usage_ledger=observer,
    )
    replayed = [item async for item in replay]
    assert replayed[-1].value == 7
    assert calls["n"] == 1
    assert any(r.kind == "replay" for r in observer.records)


# ---------------------------------------------------------------------------
# Real SDK + mock HTTP transport: OpenAI-compatible streaming end to end
# ---------------------------------------------------------------------------


def _sse_event(payload: dict[str, Any]) -> bytes:
    return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode()


async def _http_partial_sse() -> AsyncGenerator[bytes, None]:
    for fragment in ('{"value":', "42}"):
        yield _sse_event(
            {
                "id": "chatcmpl-http",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "local-cache-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": fragment},
                        "finish_reason": None,
                    }
                ],
            }
        )
    yield _sse_event(
        {
            "id": "chatcmpl-http",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "local-cache-model",
            "choices": [],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
    )
    yield b"data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_openai_compatible_http_stream_cache_usage_and_replay() -> None:
    import openai

    from tests import openai_http

    requests: list[Any] = []

    def transport_handler(request: Any) -> Any:
        requests.append(request)
        return openai_http.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_http_partial_sse(),
        )

    sdk = openai.AsyncOpenAI(
        api_key="local-only",
        http_client=openai_http.AsyncClient(
            transport=openai_http.MockTransport(transport_handler)
        ),
    )
    client = instructor.from_openai(sdk, mode=Mode.JSON)
    cache = AutoCache()
    observer = CacheObserver()
    messages = [{"role": "user", "content": "extract the number"}]

    try:
        stream = client.create_partial(
            response_model=Answer,
            model="local-cache",
            messages=messages,
            max_retries=0,
            cache=cache,
            usage_ledger=observer,
        )
        items = [item async for item in stream]
        assert items[-1].value == 42
        assert len(requests) == 1

        records = observer.records
        miss = next(r for r in records if r.kind == "miss")
        assert miss.total_tokens == 18
        assert miss.model == "local-cache-model"
        assert miss.complete is True

        # Second identical streaming call replays the cached complete result.
        replay = client.create_partial(
            response_model=Answer,
            model="local-cache",
            messages=list(messages),
            max_retries=0,
            cache=cache,
            usage_ledger=observer,
        )
        replayed = [item async for item in replay]
        assert replayed[-1].value == 42
        assert len(requests) == 1, "cache replay must not hit the transport"
        assert any(
            r.kind == "replay" and r.total_tokens == 18 for r in observer.records
        )

        release = observer.close()
        assert release.released is True
    finally:
        await sdk.close()


# ---------------------------------------------------------------------------
# Repeated execution hygiene: no listener/record accumulation leaks
# ---------------------------------------------------------------------------


def test_repeated_calls_with_shared_observer_settle_once_per_call() -> None:
    calls = {"n": 0}

    def fake_create(*_args: Any, **_kwargs: Any) -> ChatCompletion:
        calls["n"] += 1
        return _json_completion(
            Answer(value=calls["n"]).model_dump_json(), _usage(1, 1, 2)
        )

    create = patch(create=fake_create, mode=Mode.JSON, provider=Provider.OPENAI)
    cache = AutoCache()
    observer = CacheObserver()
    settled_events: list[Any] = []
    observer.subscribe(settled_events.append)

    for i in range(5):
        result = create(
            messages=[{"role": "user", "content": f"prompt-{i}"}],
            response_model=Answer,
            max_retries=0,
            cache=cache,
            usage_ledger=observer,
        )
        assert result.value == i + 1

    snap = observer.snapshot()
    assert snap.settled == 5
    assert len(snap.records) == 5
    assert sum(1 for e in settled_events if e.type == "usage:settled") == 5

    release = observer.close()
    assert release.listeners_removed == 1
    # The single subscription is gone; closing again is safe.
    assert observer.close() is release


def test_fresh_observer_per_call_releases_cleanly() -> None:
    def fake_create(*_args: Any, **_kwargs: Any) -> ChatCompletion:
        return _json_completion(Answer(value=1).model_dump_json())

    create = patch(create=fake_create, mode=Mode.JSON, provider=Provider.OPENAI)
    cache = AutoCache()

    releases = []
    for _ in range(10):
        observer = CacheObserver()
        create(
            messages=[{"role": "user", "content": "same"}],
            response_model=Answer,
            max_retries=0,
            cache=cache,
            usage_ledger=observer,
        )
        releases.append(observer.close())

    assert all(r.released and r.listeners_removed == 0 for r in releases)
    # The shared cache still serves the identical request after all runs.
    assert len(cache._cache) == 1  # type: ignore[attr-defined]
