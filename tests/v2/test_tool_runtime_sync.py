"""Unit tests for the synchronous tool-call runtime.

These tests pin the resilience contract: per-call independent state, ordered
backfill of failures, controlled hook messages, branch-local cancellation,
distinguishable duplicate/cancel/success outcomes, and backward-compatible
serialization.
"""

from __future__ import annotations

import threading
import warnings
from typing import Any

import pytest

from instructor.v2.tool_runtime import (
    MessageLog,
    ToolCallEngine,
    ToolCallRecord,
    ToolCallRequest,
    ToolCallResult,
    ToolCallStatus,
    ToolHooks,
    ToolHookName,
)
from instructor.v2.tool_runtime.exceptions import (
    DuplicateToolCallError,
    ToolAggregationError,
    ToolCallStateError,
)
from instructor.v2.tool_runtime.messages import (
    HookMessageSink,
    RoleSequenceError,
    validate_role_sequence,
)
from instructor.v2.tool_runtime.state import (
    ALLOWED_TRANSITIONS,
    TERMINAL_STATUSES,
    can_transition,
)


# --------------------------------------------------------------------------- #
# State machine
# --------------------------------------------------------------------------- #


def test_state_machine_transition_table_covers_lifecycle() -> None:
    assert can_transition(ToolCallStatus.PENDING, ToolCallStatus.RUNNING)
    assert can_transition(ToolCallStatus.RUNNING, ToolCallStatus.SUCCEEDED)
    assert can_transition(ToolCallStatus.RUNNING, ToolCallStatus.FAILED)
    assert can_transition(ToolCallStatus.PENDING, ToolCallStatus.CANCELLED)
    assert can_transition(ToolCallStatus.RUNNING, ToolCallStatus.CANCELLED)
    assert can_transition(ToolCallStatus.PENDING, ToolCallStatus.DUPLICATE)

    assert not can_transition(ToolCallStatus.PENDING, ToolCallStatus.SUCCEEDED)
    for status in TERMINAL_STATUSES:
        assert ALLOWED_TRANSITIONS[status] == frozenset()


def test_terminal_record_rejects_late_writes() -> None:
    record = ToolCallRecord(call_id="a", name="t")
    record.transition(ToolCallStatus.RUNNING)
    record.transition(ToolCallStatus.SUCCEEDED, result=1)

    with pytest.raises(ToolCallStateError):
        record.transition(ToolCallStatus.FAILED, error=RuntimeError("late"))
    with pytest.raises(ToolCallStateError):
        record.transition(ToolCallStatus.CANCELLED)
    assert record.status == ToolCallStatus.SUCCEEDED
    assert record.result == 1


def test_failure_then_cancel_cannot_overwrite_confirmed_error() -> None:
    record = ToolCallRecord(call_id="a", name="t")
    record.transition(ToolCallStatus.RUNNING)
    error = RuntimeError("boom")
    record.transition(ToolCallStatus.FAILED, error=error)

    with pytest.raises(ToolCallStateError):
        record.transition(ToolCallStatus.SUCCEEDED, result=2)
    assert record.error is error


# --------------------------------------------------------------------------- #
# Request validation
# --------------------------------------------------------------------------- #


def test_request_requires_non_empty_id_and_name() -> None:
    with pytest.raises(ValueError):
        ToolCallRequest(call_id="", name="t")
    with pytest.raises(ValueError):
        ToolCallRequest(call_id="a", name="")
    with pytest.raises(TypeError):
        ToolCallRequest(call_id="a", name="t", arguments="not-a-mapping")  # type: ignore[arg-type]


def test_batch_rejects_duplicate_ids_and_empty_input() -> None:
    requests = [
        ToolCallRequest(call_id="x", name="t"),
        ToolCallRequest(call_id="x", name="t"),
    ]
    with pytest.raises(ToolAggregationError) as error:
        ToolCallEngine({"t": lambda: None}).run(requests)
    assert "duplicate tool call id 'x'" in error.value.problems[0]

    with pytest.raises(ToolAggregationError) as error:
        ToolCallEngine({"t": lambda: None}).run([])
    assert "at least one tool call" in error.value.problems[0]


# --------------------------------------------------------------------------- #
# Failure isolation and ordering
# --------------------------------------------------------------------------- #


def test_one_failing_branch_keeps_other_results_in_order() -> None:
    def boom(x: int) -> None:
        raise RuntimeError(f"boom {x}")

    engine = ToolCallEngine(
        {"echo": lambda x: x, "boom": boom},
    )
    aggregate = engine.run(
        [
            ToolCallRequest(call_id="a", name="echo", arguments={"x": 1}),
            ToolCallRequest(call_id="b", name="boom", arguments={"x": 2}),
            ToolCallRequest(call_id="c", name="echo", arguments={"x": 3}),
        ]
    )

    assert [r.call_id for r in aggregate.results] == ["a", "b", "c"]
    assert aggregate.successes[0].result == 1
    assert aggregate.successes[1].result == 3
    assert len(aggregate.failures) == 1
    assert aggregate.failures[0].call_id == "b"
    assert isinstance(aggregate.failures[0].error, RuntimeError)
    assert not aggregate.all_succeeded
    assert aggregate.values() == [1, 3]
    assert set(aggregate.by_id()) == {"a", "b", "c"}


def test_all_success_outcome_is_distinguishable() -> None:
    engine = ToolCallEngine({"echo": lambda x: x})
    aggregate = engine.run(
        [ToolCallRequest(call_id="a", name="echo", arguments={"x": 1})]
    )
    assert aggregate.all_succeeded
    result = aggregate.results[0]
    assert (
        result.ok
        and not result.failed
        and not result.cancelled
        and not result.duplicate
    )


def test_missing_handler_fails_branch_without_raising() -> None:
    engine = ToolCallEngine({"present": lambda: 1})
    aggregate = engine.run([ToolCallRequest(call_id="a", name="absent", arguments={})])
    assert aggregate.failures[0].status == ToolCallStatus.FAILED
    assert isinstance(aggregate.failures[0].error, KeyError)


def test_threaded_engine_preserves_submission_order() -> None:
    engine = ToolCallEngine(
        {"echo": lambda x: x},
        max_workers=4,
    )

    def boom(x: int) -> None:
        raise RuntimeError(str(x))

    engine._handlers["boom"] = boom
    requests = [
        ToolCallRequest(
            call_id=f"id{i}",
            name="boom" if i == 2 else "echo",
            arguments={"x": i},
        )
        for i in range(6)
    ]
    aggregate = engine.run(requests)

    assert [r.call_id for r in aggregate.results] == [f"id{i}" for i in range(6)]
    assert aggregate.failures[0].call_id == "id2"
    assert aggregate.values() == [0, 1, 3, 4, 5]


# --------------------------------------------------------------------------- #
# Cancellation
# --------------------------------------------------------------------------- #


def test_cancelling_pending_call_does_not_touch_others() -> None:
    engine = ToolCallEngine({"echo": lambda x: x})
    target = engine.submit(
        ToolCallRequest(call_id="target", name="echo", arguments={"x": 1})
    )
    other = engine.submit(
        ToolCallRequest(call_id="other", name="echo", arguments={"x": 2})
    )

    assert engine.cancel("target") is True
    aggregate = engine.run(
        [
            ToolCallRequest(call_id="other", name="echo", arguments={"x": 2}),
        ]
    )

    assert target.status == ToolCallStatus.CANCELLED
    assert target.is_terminal()
    assert other.status == ToolCallStatus.SUCCEEDED
    # Aggregation covers every confirmed record on the engine; the cancelled
    # branch is reported distinctly and the successful branch stays intact.
    assert [r.call_id for r in aggregate.cancelled] == ["target"]
    assert aggregate.successes[0].call_id == "other"
    assert aggregate.successes[0].result == 2


def test_cancel_unknown_or_terminal_is_noop() -> None:
    engine = ToolCallEngine({"echo": lambda x: x})
    assert engine.cancel("never-submitted") is False

    record = engine.submit(
        ToolCallRequest(call_id="a", name="echo", arguments={"x": 1})
    )
    record.transition(ToolCallStatus.RUNNING)
    record.transition(ToolCallStatus.SUCCEEDED, result=1)
    assert engine.cancel("a") is False
    assert record.status == ToolCallStatus.SUCCEEDED


def test_running_branch_cancel_discards_only_its_result() -> None:
    started = threading.Event()
    release = threading.Event()

    def slow(x: int) -> int:
        started.set()
        release.wait(timeout=5)
        return x

    engine = ToolCallEngine({"slow": slow}, max_workers=2)
    record = engine.submit(
        ToolCallRequest(call_id="r", name="slow", arguments={"x": 99})
    )
    worker = threading.Thread(target=engine._run_one, args=(record,))
    worker.start()
    started.wait(timeout=5)
    assert record.status == ToolCallStatus.RUNNING

    assert engine.cancel("r") is True
    release.set()  # let the handler finish; its result must be discarded
    worker.join(timeout=5)

    assert record.status == ToolCallStatus.CANCELLED
    assert record.result is None
    assert isinstance(record.error, Exception)


# --------------------------------------------------------------------------- #
# Duplicate submissions
# --------------------------------------------------------------------------- #


def test_duplicate_submission_is_distinguishable_and_recoverable() -> None:
    engine = ToolCallEngine({"echo": lambda x: x})
    first = engine.run_one(
        ToolCallRequest(call_id="d", name="echo", arguments={"x": 1})
    )
    second = engine.run_one(
        ToolCallRequest(call_id="d", name="echo", arguments={"x": 2})
    )

    assert first.ok and first.result == 1
    assert second.duplicate and second.status == ToolCallStatus.DUPLICATE
    assert second.duplicate_of == "d"
    # The owner's confirmed state is untouched by the re-submission.
    assert engine.get("d").result == 1


def test_duplicate_reject_policy_preserves_original() -> None:
    engine = ToolCallEngine(
        {"echo": lambda x: x},
        on_duplicate="reject",
    )
    original = engine.submit(
        ToolCallRequest(call_id="d", name="echo", arguments={"x": 1})
    )
    with pytest.raises(DuplicateToolCallError):
        engine.submit(ToolCallRequest(call_id="d", name="echo", arguments={"x": 2}))
    assert engine.get("d") is original
    assert original.status == ToolCallStatus.PENDING


def test_invalid_duplicate_policy_rejected() -> None:
    with pytest.raises(ValueError):
        ToolCallEngine({"t": lambda: None}, on_duplicate="explode")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Hooks and controlled messages
# --------------------------------------------------------------------------- #


def test_hooks_can_only_append_validated_messages() -> None:
    hooks = ToolHooks()

    def on_start(record: ToolCallRecord[Any], sink: HookMessageSink, **_: Any) -> None:
        sink.append({"role": "user", "content": f"seen {record.call_id}"})

    hooks.on(ToolHookName.CALL_START, on_start)
    engine = ToolCallEngine({"echo": lambda x: x}, hooks=hooks)
    engine.run([ToolCallRequest(call_id="a", name="echo", arguments={"x": 1})])

    log = engine.get("a").message_log
    assert log.messages == [{"role": "user", "content": "seen a"}]


def test_hook_returning_message_is_appended_through_sink() -> None:
    hooks = ToolHooks()
    hooks.on(
        ToolHookName.CALL_SUCCESS,
        lambda record, _sink, **_kw: {
            "role": "user",
            "content": f"done {record.call_id}",
        },
    )
    engine = ToolCallEngine({"echo": lambda x: x}, hooks=hooks)
    engine.run([ToolCallRequest(call_id="a", name="echo", arguments={"x": 1})])
    assert engine.get("a").message_log.messages[-1]["content"] == "done a"


def test_failing_hook_is_isolated_and_does_not_fail_call() -> None:
    hooks = ToolHooks()

    def broken(_record: ToolCallRecord[Any], sink: Any) -> None:
        sink.append({"role": "tool", "tool_call_id": "ghost", "content": "x"})

    hooks.on(ToolHookName.CALL_START, broken)
    engine = ToolCallEngine({"echo": lambda x: x}, hooks=hooks)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = engine.run_one(
            ToolCallRequest(call_id="a", name="echo", arguments={"x": 1})
        )

    assert result.ok
    assert any("handler" in str(w.message) for w in caught)
    # The invalid message never entered the log.
    assert engine.get("a").message_log.messages == []


def test_message_log_is_append_only() -> None:
    log = MessageLog()
    log.append({"role": "user", "content": "first"})
    snapshot = log.snapshot()
    snapshot.append({"role": "user", "content": "tampered"})
    assert log.messages == [{"role": "user", "content": "first"}]
    assert not hasattr(log, "remove")


def test_hook_invocation_adapts_to_handler_signature_shapes() -> None:
    observed: list[str] = []
    hooks = ToolHooks()
    # Renamed positional params, keyword collector, zero-arg and single-arg.
    hooks.on(
        ToolHookName.CALL_START, lambda rec, _sink, **_kw: observed.append(rec.call_id)
    )
    hooks.on(
        ToolHookName.CALL_SUCCESS,
        lambda _record, _sink, **_kw: observed.append("named"),
    )
    hooks.on(ToolHookName.CALL_ERROR, lambda: None)
    hooks.on(ToolHookName.CALL_CANCELLED, lambda **_kw: observed.append("kwargs-only"))
    hooks.on(ToolHookName.CALL_DUPLICATE, lambda _record: observed.append("single"))

    engine = ToolCallEngine({"echo": lambda x: x}, hooks=hooks)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any failed hook adaptation fails the test
        engine.run([ToolCallRequest(call_id="a", name="echo", arguments={"x": 1})])
        engine.run_one(ToolCallRequest(call_id="a", name="echo", arguments={"x": 1}))

    assert "a" in observed
    assert "named" in observed
    assert "single" in observed


def test_hook_runs_exactly_once_even_when_signature_is_unusual() -> None:
    # A TypeError-driven retry strategy would execute this handler twice.
    invocations: list[str] = []

    def side_effecting(rec, sink, **_rest: Any) -> dict[str, str]:
        # First positional param renamed (rec -> record); sink named correctly.
        invocations.append(rec.call_id)
        sink.append({"role": "user", "content": "via-sink"})
        return {"role": "user", "content": "once"}

    hooks = ToolHooks()
    hooks.on(ToolHookName.CALL_SUCCESS, side_effecting)
    engine = ToolCallEngine({"echo": lambda x: x}, hooks=hooks)
    engine.run([ToolCallRequest(call_id="a", name="echo", arguments={"x": 1})])

    assert invocations == ["a"]
    assert engine.get("a").message_log.messages == [
        {"role": "user", "content": "via-sink"},
        {"role": "user", "content": "once"},
    ]


# --------------------------------------------------------------------------- #
# Role sequence validation
# --------------------------------------------------------------------------- #


def test_role_sequence_rejects_unknown_and_double_tool_replies() -> None:
    log = MessageLog()
    log.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "t1"}],
        }
    )
    with pytest.raises(RoleSequenceError, match="unknown"):
        log.append({"role": "tool", "tool_call_id": "ghost", "content": "x"})

    log.append({"role": "tool", "tool_call_id": "t1", "content": "ok"})
    with pytest.raises(RoleSequenceError, match="more than once"):
        log.append({"role": "tool", "tool_call_id": "t1", "content": "again"})


def test_strict_validation_requires_every_tool_call_answered() -> None:
    with pytest.raises(RoleSequenceError, match="no matching tool reply"):
        validate_role_sequence(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "t1"}],
                }
            ]
        )
    # Incremental log tolerates the in-flight assistant turn.
    log = MessageLog(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "t1"}],
            }
        ]
    )
    log.append({"role": "tool", "tool_call_id": "t1", "content": "ok"})
    assert len(log) == 2


def test_role_sequence_rejects_bad_role_and_duplicate_assistant_id() -> None:
    with pytest.raises(RoleSequenceError, match="disallowed role"):
        validate_role_sequence([{"role": "narrator", "content": "x"}])

    with pytest.raises(RoleSequenceError, match="duplicate assistant"):
        validate_role_sequence(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "d1"}],
                },
                {"role": "tool", "tool_call_id": "d1", "content": "a"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "d1"}],
                },
                {"role": "tool", "tool_call_id": "d1", "content": "b"},
            ]
        )


# --------------------------------------------------------------------------- #
# Serialization / upgrade-window compatibility
# --------------------------------------------------------------------------- #


def test_record_round_trip_preserves_state_and_messages() -> None:
    engine = ToolCallEngine({"echo": lambda x: x})
    engine.run([ToolCallRequest(call_id="a", name="echo", arguments={"x": 1})])
    record = engine.get("a")
    record.message_log.append({"role": "user", "content": "note"})

    restored = ToolCallRecord.from_dict(record.to_dict())

    assert restored.call_id == "a"
    assert restored.status == ToolCallStatus.SUCCEEDED
    assert restored.result == 1
    assert restored.message_log.messages[-1] == {
        "role": "user",
        "content": "note",
    }


def test_old_payload_without_new_fields_still_loads() -> None:
    # Simulates data serialized before order/messages/duplicate_of existed.
    old_payload = {
        "call_id": "legacy",
        "name": "echo",
        "status": "succeeded",
        "result": 42,
    }
    record = ToolCallRecord.from_dict(old_payload)

    assert record.call_id == "legacy"
    assert record.status == ToolCallStatus.SUCCEEDED
    assert record.result == 42
    assert record.order == 0
    assert record.duplicate_of is None
    assert record.message_log.messages == []


def test_result_helpers_cover_all_terminal_outcomes() -> None:
    def make(status: ToolCallStatus, **kw: Any) -> ToolCallResult[Any]:
        return ToolCallResult(call_id="x", name="t", status=status, order=0, **kw)

    succeeded = make(ToolCallStatus.SUCCEEDED, result=1)
    cancelled = make(ToolCallStatus.CANCELLED)
    failed = make(ToolCallStatus.FAILED, error=RuntimeError())
    duplicate = make(ToolCallStatus.DUPLICATE, duplicate_of="y")

    assert succeeded.ok and not (cancelled.ok or failed.ok or duplicate.ok)
    assert cancelled.cancelled and failed.failed and duplicate.duplicate
