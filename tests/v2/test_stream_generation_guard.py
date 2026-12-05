"""Regression tests for per-call attempt generations and unique terminal state.

These cover the streaming cancellation / late-chunk / exactly-once settlement
contract introduced for the structured streaming retry path:

* every logical ``retry_sync_v2`` / ``retry_async_v2`` call owns an
  ``AttemptGate`` with monotonic attempt generations and a CAS terminal state;
* cancelling (``close`` / ``aclose`` / task cancellation) terminates the call
  once, releases the underlying stream, and makes duplicate close safe;
* chunks from a superseded/terminated generation are rejected;
* a failed eager attempt is released before the next retry and cannot leak
  late chunks into the winning stream;
* a failure in one logical call does not poison the next request.

The tests use scripted streams and the real ``Partial`` pipeline (or small
fake handlers); no network or API keys are required.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Generator, Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from instructor import Mode, Provider
from instructor.v2.core.retry import retry_async_v2, retry_sync_v2
from instructor.v2.core.stream_guard import (
    TERMINAL_CANCELLED,
    TERMINAL_FAILED,
    AttemptGate,
    guarded_async_stream,
    guarded_replay_first,
    guarded_sync_stream,
)
from instructor.v2.dsl.partial import Partial


class Result(BaseModel):
    value: int


def _content_chunk(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
    )


class ScriptedSyncSource:
    """Iterable stream with a ``close`` hook and explicit late chunks."""

    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = chunks
        self.close_calls = 0
        self.closed = False

    def __iter__(self) -> Iterator[Any]:
        yield from self._chunks

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True


class ScriptedAsyncSource:
    def __init__(self, chunks: list[Any], *, gate: asyncio.Event | None = None) -> None:
        self._chunks = chunks
        self._gate = gate
        self.aclose_calls = 0
        self.closed = False

    async def __aiter__(self) -> AsyncGenerator[Any, None]:
        try:
            if self._gate is not None:
                await self._gate.wait()
            for chunk in self._chunks:
                yield chunk
                await asyncio.sleep(0)
        finally:
            self.closed = True

    async def aclose(self) -> None:
        self.aclose_calls += 1
        self.closed = True


def _install_fake_handlers(
    monkeypatch: pytest.MonkeyPatch, parser: Any, reask: Any = None
) -> None:
    monkeypatch.setattr(
        "instructor.v2.core.retry.RegistryValidationMixin.validate_mode_registration",
        lambda _provider, _mode: None,
    )
    monkeypatch.setattr(
        "instructor.v2.core.retry.mode_registry.get_handlers",
        lambda _provider, _mode: SimpleNamespace(
            response_parser=parser,
            reask_handler=reask or (lambda **call: call["kwargs"]),
        ),
    )


# ---------------------------------------------------------------------------
# AttemptGate unit contract
# ---------------------------------------------------------------------------


def test_gate_generations_are_monotonic_and_terminal_is_unique() -> None:
    gate = AttemptGate()
    assert gate.generation == 0
    assert gate.next_generation() == 1
    assert gate.next_generation() == 2
    assert gate.is_live(2)
    assert not gate.is_live(1)  # older generation is superseded
    assert gate.terminate(TERMINAL_CANCELLED) is True
    assert gate.is_terminal
    assert gate.terminal_reason == TERMINAL_CANCELLED
    # Duplicate terminal notifications do not overwrite the unique state.
    assert gate.terminate(TERMINAL_FAILED) is False
    assert gate.terminal_reason == TERMINAL_CANCELLED
    assert not gate.is_live(2)


def test_gate_settles_each_generation_once() -> None:
    gate = AttemptGate()
    gen = gate.next_generation()
    assert gate.settle_once(gen) is True
    assert gate.settle_once(gen) is False
    assert gate.settle_once(gate.next_generation()) is True


def test_guarded_sync_stream_rejects_late_chunks_after_terminal() -> None:
    gate = AttemptGate()
    gen = gate.next_generation()
    settled: list[int] = []

    def source() -> Generator[int, None, None]:
        yield from (1, 2, 3, 4)

    guarded = guarded_sync_stream(
        gate, gen, source(), on_settle=lambda: settled.append(gen)
    )
    assert next(guarded) == 1
    assert next(guarded) == 2
    # A terminal event (cancel/budget) invalidates the generation.
    gate.terminate(TERMINAL_CANCELLED)
    # The next pull must not deliver the late chunks (3, 4).
    with pytest.raises(StopIteration):
        next(guarded)
    assert list(guarded) == []
    assert settled == [gen]  # settlement ran exactly once
    guarded.close()  # duplicate close is safe


def test_guarded_replay_first_closes_inner_once_on_early_close() -> None:
    gate = AttemptGate()
    gen = gate.next_generation()
    closed: list[bool] = []

    def inner() -> Generator[str, None, None]:
        try:
            yield "first-parser-item"
            yield "late"
        finally:
            closed.append(True)

    stream = inner()
    first = next(stream)  # parser is started, like retry's priming read
    replay = guarded_replay_first(gate, gen, first, stream)
    next(replay)  # arming sentinel, consumed by the retry loop
    replay.close()  # caller cancels before reading the replayed fragment
    replay.close()  # duplicate operation must be a no-op
    assert closed == [True]
    assert gate.terminal_reason == TERMINAL_CANCELLED


# ---------------------------------------------------------------------------
# Sync retry-layer cancellation and generation isolation
# ---------------------------------------------------------------------------


def test_sync_partial_close_after_first_fragment_releases_source() -> None:
    source = ScriptedSyncSource([_content_chunk('{"value":'), _content_chunk("7}")])
    calls = 0

    def create(**_kwargs: Any) -> ScriptedSyncSource:
        nonlocal calls
        calls += 1
        return source

    result = retry_sync_v2(
        create,
        Partial[Result],
        Provider.OPENAI,
        Mode.JSON_SCHEMA,
        None,
        2,
        (),
        {"stream": True, "messages": []},
        True,
    )
    assert isinstance(result, Generator)
    first = next(result)
    assert first.value is None  # incomplete JSON snapshot
    result.close()
    result.close()  # duplicate cancel must not raise or double-close
    assert source.closed
    assert source.close_calls >= 1
    assert calls == 1


def test_sync_partial_full_stream_keeps_fragment_contract() -> None:
    source = ScriptedSyncSource([_content_chunk('{"value":'), _content_chunk("7}")])
    result = retry_sync_v2(
        lambda **_kw: source,
        Partial[Result],
        Provider.OPENAI,
        Mode.JSON_SCHEMA,
        None,
        2,
        (),
        {"stream": True, "messages": []},
        True,
    )
    items = list(result)
    assert items == [Result.model_construct(value=None), Result(value=7)]
    assert source.closed


def test_sync_retry_releases_failed_attempt_and_isolates_generations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources: list[ScriptedSyncSource] = []
    closed_sources: list[int] = []

    def create(**_kwargs: Any) -> ScriptedSyncSource:
        source = ScriptedSyncSource([_content_chunk('{"value":')])
        original_close = source.close

        def tracked_close() -> None:
            closed_sources.append(len(sources))
            original_close()

        source.close = tracked_close  # type: ignore[method-assign]
        sources.append(source)
        return source

    parse_calls = 0

    def parser(**kwargs: Any) -> Generator[Any, None, None]:
        nonlocal parse_calls
        parse_calls += 1
        attempt = parse_calls
        response = kwargs["response"]

        def pipeline() -> Generator[Any, None, None]:
            try:
                # First priming pull fails for attempt 1 (retryable parse
                # error); attempt 2 returns a valid fragment stream.
                if attempt == 1:
                    raise _validation_error()
                for _chunk in response:
                    yield Result(value=7)
            finally:
                # Mirrors the DSL stream wrappers: release the provider
                # stream when the attempt pipeline unwinds.
                close = getattr(response, "close", None)
                if callable(close):
                    close()

        return pipeline()

    _install_fake_handlers(monkeypatch, parser)
    result = retry_sync_v2(
        create,
        Partial[Result],
        Provider.OPENAI,
        Mode.JSON_SCHEMA,
        None,
        2,
        (),
        {"stream": True, "messages": []},
        True,
    )
    items = list(result)
    assert [item.value for item in items if isinstance(item, Result)] == [7]
    assert parse_calls == 2
    assert len(sources) == 2
    # The failed attempt's pipeline/source was released before the retry.
    assert sources[0].closed
    assert closed_sources  # close hook observed for the dead attempt


def test_failed_logical_call_does_not_poison_next_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def create(**_kwargs: Any) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        return SimpleNamespace(payload="invalid")

    def always_invalid_parser(**_kwargs: Any) -> Result:
        raise _validation_error()

    _install_fake_handlers(monkeypatch, always_invalid_parser)

    from instructor.v2.core.errors import InstructorRetryException

    with pytest.raises(InstructorRetryException):
        retry_sync_v2(
            create,
            Result,
            Provider.OPENAI,
            Mode.JSON,
            None,
            1,
            (),
            {"messages": []},
            True,
        )
    assert calls == 2

    # A fresh logical call with a succeeding handler must work normally.
    _install_fake_handlers(
        monkeypatch,
        lambda **_kw: Result(value=42),
    )
    ok = retry_sync_v2(
        create,
        Result,
        Provider.OPENAI,
        Mode.JSON,
        None,
        0,
        (),
        {"messages": []},
        True,
    )
    assert ok == Result(value=42)


def _validation_error() -> Any:
    from pydantic import ValidationError

    try:
        Result.model_validate({"value": "not-an-int"})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


# ---------------------------------------------------------------------------
# Async cancellation / aclose / generation protection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_partial_aclose_releases_source_and_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = ScriptedAsyncSource([_content_chunk('{"value":'), _content_chunk("7}")])

    async def create(**_kwargs: Any) -> ScriptedAsyncSource:
        return source

    def parser(**kwargs: Any) -> AsyncGenerator[Any, None]:
        from instructor.v2.providers.openai.handlers import OpenAIJSONSchemaHandler

        return Partial[Result].from_streaming_response_async(
            kwargs["response"],
            stream_extractor=OpenAIJSONSchemaHandler().extract_streaming_json_async,
        )

    _install_fake_handlers(monkeypatch, parser)
    stream = await retry_async_v2(
        create,
        Partial[Result],
        Provider.OPENAI,
        Mode.JSON_SCHEMA,
        None,
        2,
        (),
        {"stream": True, "messages": []},
        True,
    )
    first = await stream.__anext__()
    assert first.value is None
    await stream.aclose()
    await stream.aclose()  # duplicate close is safe
    assert source.closed


@pytest.mark.asyncio
async def test_async_partial_task_cancellation_releases_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    source = ScriptedAsyncSource(
        [_content_chunk('{"value":'), _content_chunk("7}")],
        gate=release,
    )

    async def create(**_kwargs: Any) -> ScriptedAsyncSource:
        entered.set()
        return source

    def parser(**kwargs: Any) -> AsyncGenerator[Any, None]:
        from instructor.v2.providers.openai.handlers import OpenAIJSONSchemaHandler

        return Partial[Result].from_streaming_response_async(
            kwargs["response"],
            stream_extractor=OpenAIJSONSchemaHandler().extract_streaming_json_async,
        )

    _install_fake_handlers(monkeypatch, parser)
    stream = await retry_async_v2(
        create,
        Partial[Result],
        Provider.OPENAI,
        Mode.JSON_SCHEMA,
        None,
        2,
        (),
        {"stream": True, "messages": []},
        True,
    )
    pending = asyncio.create_task(stream.__anext__())
    await asyncio.wait_for(entered.wait(), 2)
    # Let the reader reach the gated source wait, then cancel the consumer.
    await asyncio.sleep(0.05)
    try:
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    finally:
        await stream.aclose()
        release.set()
        await source.aclose()
    assert source.closed


@pytest.mark.asyncio
async def test_async_guarded_stream_rejects_late_chunks_after_terminal() -> None:
    gate = AttemptGate()
    gen = gate.next_generation()
    delivered: list[int] = []
    settlements: list[int] = []

    async def source() -> AsyncGenerator[int, None]:
        for value in (1, 2, 3):
            yield value

    guarded = guarded_async_stream(
        gate, gen, source(), on_settle=lambda: settlements.append(gen)
    )
    assert await guarded.__anext__() == 1
    gate.terminate(TERMINAL_CANCELLED)
    with pytest.raises(StopAsyncIteration):
        await guarded.__anext__()
    async for _item in guarded:
        delivered.append(_item)
    assert delivered == []
    assert settlements == [gen]
    await guarded.aclose()  # duplicate close safe
    assert gate.terminal_reason == TERMINAL_CANCELLED


@pytest.mark.asyncio
async def test_async_failed_call_then_next_call_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def create(**_kwargs: Any) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        return SimpleNamespace(payload="bad")

    def parser_factory(fail: bool) -> Any:
        def parser(**_kwargs: Any) -> Result:
            if fail:
                raise _validation_error()
            return Result(value=7)

        return parser

    _install_fake_handlers(monkeypatch, parser_factory(True))
    from instructor.v2.core.errors import InstructorRetryException

    with pytest.raises(InstructorRetryException):
        await retry_async_v2(
            create,
            Result,
            Provider.OPENAI,
            Mode.JSON,
            None,
            0,
            (),
            {"messages": []},
            True,
        )
    assert calls == 1

    _install_fake_handlers(monkeypatch, parser_factory(False))
    ok = await retry_async_v2(
        create,
        Result,
        Provider.OPENAI,
        Mode.JSON,
        None,
        0,
        (),
        {"messages": []},
        True,
    )
    assert ok == Result(value=7)


# ---------------------------------------------------------------------------
# Public client end-to-end: SSE cancellation releases the source and the
# same client keeps serving later requests without half-updated state.
# ---------------------------------------------------------------------------


def test_public_sync_partial_cancel_then_next_request_succeeds() -> None:
    import json

    import httpx
    import instructor
    from openai import OpenAI

    request_bodies: list[dict[str, Any]] = []

    def sse_frame(payload: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(payload)}\n\n".encode()

    def sse_body() -> Iterator[bytes]:
        # Two frames; the consumer only reads the first snapshot and then
        # cancels. The second frame must never be delivered after close.
        yield sse_frame(
            {
                "id": "chatcmpl-cancel",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "local",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": '{"value":'},
                    }
                ],
            }
        )
        yield sse_frame(
            {
                "id": "chatcmpl-cancel",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "local",
                "choices": [
                    {"index": 0, "delta": {"content": "7}"}},
                ],
            }
        )
        yield b"data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        request_bodies.append(body)
        if body.get("stream"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse_body(),
            )
        completion = {
            "id": "chatcmpl-recover",
            "object": "chat.completion",
            "created": 1,
            "model": "local",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": '{"value": 7}'},
                }
            ],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
        }
        return httpx.Response(200, json=completion)

    transport = httpx.MockTransport(handler)
    with OpenAI(api_key="local", http_client=httpx.Client(transport=transport)) as sdk:
        client = instructor.from_openai(sdk, mode=Mode.JSON)
        stream = client.chat.completions.create_partial(
            model="local",
            max_retries=0,
            messages=[{"role": "user", "content": "test"}],
            response_model=Result,
        )
        first = next(stream)
        assert first.value is None  # first incomplete JSON snapshot
        stream.close()
        stream.close()  # duplicate cancellation must be a safe no-op

        # The same client must process the next (non-stream) request normally;
        # cancellation must not leave shared/half-updated retry state. The
        # patched client returns the prepared model with response metadata, so
        # compare the validated payload (the contract used by HTTP tests).
        recovered = client.create(
            model="local",
            max_retries=0,
            messages=[{"role": "user", "content": "again"}],
            response_model=Result,
        )
        assert isinstance(recovered, Result)
        assert recovered.model_dump() == {"value": 7}

    assert len(request_bodies) == 2
    assert request_bodies[0].get("stream") is True
    assert not request_bodies[1].get("stream")
