"""Tests for the asynchronous tool-call runtime and branch isolation."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from instructor.v2.tool_runtime import (
    AsyncToolCallEngine,
    ToolCallRecord,
    ToolCallRequest,
    ToolCallStatus,
    ToolHooks,
    ToolHookName,
)
from instructor.v2.tool_runtime.exceptions import (
    DuplicateToolCallError,
    ToolAggregationError,
)

pytestmark = pytest.mark.asyncio


async def slow(value: int, delay: float = 0.05) -> int:
    await asyncio.sleep(delay)
    return value


async def boom(value: int) -> None:
    raise RuntimeError(f"boom {value}")


def sync_handler(value: int) -> int:
    return value * 10


# --------------------------------------------------------------------------- #
# Concurrency and failure isolation
# --------------------------------------------------------------------------- #


async def test_async_branches_run_concurrently_and_isolate_failures() -> None:
    engine = AsyncToolCallEngine({"slow": slow, "boom": boom})
    aggregate = await engine.run(
        [
            ToolCallRequest(call_id="a", name="slow", arguments={"value": 1}),
            ToolCallRequest(call_id="b", name="boom", arguments={"value": 2}),
            ToolCallRequest(call_id="c", name="slow", arguments={"value": 3}),
        ]
    )

    assert [r.call_id for r in aggregate.results] == ["a", "b", "c"]
    assert [r.call_id for r in aggregate.successes] == ["a", "c"]
    assert aggregate.values() == [1, 3]
    assert aggregate.failures[0].call_id == "b"
    assert isinstance(aggregate.failures[0].error, RuntimeError)
    assert not aggregate.all_succeeded


async def test_async_accepts_plain_sync_handlers() -> None:
    engine = AsyncToolCallEngine({"ten": sync_handler})
    result = await engine.run_one(
        ToolCallRequest(call_id="a", name="ten", arguments={"value": 4})
    )
    assert result.ok and result.result == 40


async def test_missing_handler_fails_branch_under_async() -> None:
    engine = AsyncToolCallEngine({"present": slow})
    aggregate = await engine.run(
        [ToolCallRequest(call_id="a", name="absent", arguments={})]
    )
    assert aggregate.failures[0].status == ToolCallStatus.FAILED
    assert isinstance(aggregate.failures[0].error, KeyError)


# --------------------------------------------------------------------------- #
# Cancellation isolation
# --------------------------------------------------------------------------- #


async def test_cancelling_one_branch_keeps_siblings_alive() -> None:
    engine = AsyncToolCallEngine({"slow": slow})

    async def cancel_mid_flight() -> bool:
        await asyncio.sleep(0.01)
        return await engine.cancel("b")

    canceller = asyncio.create_task(cancel_mid_flight())
    aggregate = await engine.run(
        [
            ToolCallRequest(
                call_id="a", name="slow", arguments={"value": 1, "delay": 0.06}
            ),
            ToolCallRequest(
                call_id="b", name="slow", arguments={"value": 2, "delay": 0.06}
            ),
            ToolCallRequest(
                call_id="c", name="slow", arguments={"value": 3, "delay": 0.06}
            ),
        ]
    )

    assert await canceller is True
    by_id = aggregate.by_id()
    assert by_id["a"].status == ToolCallStatus.SUCCEEDED
    assert by_id["b"].status == ToolCallStatus.CANCELLED
    assert by_id["c"].status == ToolCallStatus.SUCCEEDED
    assert [r.call_id for r in aggregate.cancelled] == ["b"]
    # The cancelled outcome is recoverable, not a raised CancelledError.
    assert by_id["b"].error is not None


async def test_cancel_pending_async_call_never_runs_handler() -> None:
    ran: list[str] = []

    async def marker(value: int) -> int:
        ran.append(value)
        return value

    engine = AsyncToolCallEngine({"marker": marker})
    record = engine.submit(
        ToolCallRequest(call_id="p", name="marker", arguments={"value": 1})
    )
    assert await engine.cancel("p") is True
    aggregate = engine.aggregate()

    assert record.status == ToolCallStatus.CANCELLED
    assert ran == []
    assert aggregate.cancelled[0].call_id == "p"


async def test_cancel_unknown_async_id_is_noop() -> None:
    engine = AsyncToolCallEngine({"slow": slow})
    assert await engine.cancel("ghost") is False


async def test_external_task_cancellation_is_recorded_not_raised() -> None:
    started = asyncio.Event()

    async def cancellable() -> str:
        started.set()
        await asyncio.sleep(60)
        return "done"

    engine = AsyncToolCallEngine({"c": cancellable})
    engine.submit(ToolCallRequest(call_id="x", name="c", arguments={}))
    task = asyncio.create_task(
        engine._run_one(engine.get("x"))  # noqa: SLF001 - targeted runtime test
    )
    await started.wait()
    task.cancel()
    await asyncio.gather(task)  # must not re-raise CancelledError

    record = engine.get("x")
    assert record.status == ToolCallStatus.CANCELLED


# --------------------------------------------------------------------------- #
# Duplicates
# --------------------------------------------------------------------------- #


async def test_async_duplicate_resolves_without_rerunning_handler() -> None:
    calls: list[int] = []

    async def counted(value: int) -> int:
        calls.append(value)
        return value

    engine = AsyncToolCallEngine({"counted": counted})
    first = await engine.run_one(
        ToolCallRequest(call_id="d", name="counted", arguments={"value": 1})
    )
    second = await engine.run_one(
        ToolCallRequest(call_id="d", name="counted", arguments={"value": 2})
    )

    assert first.ok and first.result == 1
    assert second.duplicate and second.duplicate_of == "d"
    assert calls == [1]  # handler executed exactly once
    assert engine.get("d").result == 1


async def test_async_reject_duplicate_policy() -> None:
    engine = AsyncToolCallEngine(
        {"slow": slow},
        on_duplicate="reject",
    )
    engine.submit(ToolCallRequest(call_id="d", name="slow", arguments={"value": 1}))
    with pytest.raises(DuplicateToolCallError):
        engine.submit(ToolCallRequest(call_id="d", name="slow", arguments={"value": 2}))


async def test_async_empty_batch_rejected() -> None:
    engine = AsyncToolCallEngine({"slow": slow})
    with pytest.raises(ToolAggregationError):
        await engine.run([])


# --------------------------------------------------------------------------- #
# Hooks
# --------------------------------------------------------------------------- #


async def test_async_hooks_fire_per_call_with_isolation() -> None:
    events: list[tuple[str, str]] = []
    hooks = ToolHooks()
    hooks.on(
        ToolHookName.CALL_SUCCESS,
        lambda record, _sink, **_kw: events.append(("ok", record.call_id)),
    )
    hooks.on(
        ToolHookName.CALL_ERROR,
        lambda record, _sink, **_kw: events.append(("err", record.call_id)),
    )
    hooks.on(
        ToolHookName.CALL_CANCELLED,
        lambda record, _sink, **_kw: events.append(("cancel", record.call_id)),
    )

    engine = AsyncToolCallEngine(
        {"slow": slow, "boom": boom},
        hooks=hooks,
    )

    async def cancel_b() -> None:
        await asyncio.sleep(0.01)
        await engine.cancel("b")

    await asyncio.gather(
        cancel_b(),
        engine.run(
            [
                ToolCallRequest(call_id="a", name="slow", arguments={"value": 1}),
                ToolCallRequest(call_id="b", name="slow", arguments={"value": 2}),
                ToolCallRequest(call_id="c", name="boom", arguments={"value": 3}),
            ]
        ),
    )

    assert ("ok", "a") in events
    assert ("cancel", "b") in events
    assert ("err", "c") in events


async def test_async_hook_message_append_is_validated() -> None:
    hooks = ToolHooks()
    hooks.on(
        ToolHookName.CALL_START,
        lambda record, sink, **_kw: sink.append(
            {"role": "user", "content": f"go {record.call_id}"}
        ),
    )
    engine = AsyncToolCallEngine({"slow": slow}, hooks=hooks)
    await engine.run(
        [ToolCallRequest(call_id="a", name="slow", arguments={"value": 1})]
    )
    record: ToolCallRecord[Any] = engine.get("a")
    assert record.message_log.messages[0]["content"] == "go a"
