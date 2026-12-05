"""Asynchronous engine running each tool call as an independent task.

Every call is scheduled as its own :class:`asyncio.Task`, so a cancellation
or a raised error in one branch cannot terminate or discard the others. The
engine supports both native async handlers and plain sync callables (run
inline without an executor), sharing the same per-call state machine as the
synchronous engine.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from instructor.v2.tool_runtime.aggregation import (
    AggregatedToolCalls,
    aggregate,
    validate_tool_calls,
)
from instructor.v2.tool_runtime.exceptions import (
    DuplicateToolCallError,
    ToolCallCancelled,
)
from instructor.v2.tool_runtime.hooks import HookMessageSink, ToolHookName, ToolHooks
from instructor.v2.tool_runtime.models import (
    ToolCallRecord,
    ToolCallRequest,
    ToolCallResult,
    ToolCallStatus,
)

AsyncToolHandler = Callable[..., Awaitable[Any] | Any]


class AsyncToolCallEngine:
    """Async counterpart of :class:`ToolCallEngine` with task isolation.

    Args:
        handlers: Mapping of tool name to an async or sync callable.
        hooks: Optional lifecycle hook bus.
        on_duplicate: ``"reuse"`` (default) or ``"reject"``.
    """

    def __init__(
        self,
        handlers: Mapping[str, AsyncToolHandler],
        hooks: ToolHooks | None = None,
        *,
        on_duplicate: str = "reuse",
    ) -> None:
        if on_duplicate not in {"reuse", "reject"}:
            raise ValueError('on_duplicate must be "reuse" or "reject"')
        self._handlers = dict(handlers)
        self.hooks = hooks or ToolHooks()
        self.on_duplicate = on_duplicate
        self._owners: dict[str, ToolCallRecord[Any]] = {}
        self._records: list[ToolCallRecord[Any]] = []
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}

    # ---- registry ------------------------------------------------------

    @property
    def records(self) -> list[ToolCallRecord[Any]]:
        return list(self._records)

    def get(self, call_id: str) -> ToolCallRecord[Any] | None:
        return self._owners.get(call_id)

    def submit(self, request: ToolCallRequest[Any]) -> ToolCallRecord[Any]:
        """Register one call without scheduling it yet."""
        existing = self._owners.get(request.call_id)
        if existing is not None:
            if self.on_duplicate == "reject":
                raise DuplicateToolCallError(request.call_id, existing)
            return self._record_duplicate(request, existing)

        record = ToolCallRecord(
            call_id=request.call_id,
            name=request.name,
            arguments=dict(request.arguments),
            order=len(self._records),
        )
        self._owners[request.call_id] = record
        self._cancel_events[request.call_id] = asyncio.Event()
        self._records.append(record)
        return record

    def _record_duplicate(
        self,
        request: ToolCallRequest[Any],
        existing: ToolCallRecord[Any],
    ) -> ToolCallRecord[Any]:
        duplicate = ToolCallRecord(
            call_id=request.call_id,
            name=request.name,
            arguments=dict(request.arguments),
            order=len(self._records),
            duplicate_of=existing.call_id,
        )
        duplicate.transition(ToolCallStatus.DUPLICATE, duplicate_of=existing.call_id)
        self._records.append(duplicate)
        sink = HookMessageSink(duplicate.message_log)
        self.hooks.emit(
            ToolHookName.CALL_DUPLICATE,
            duplicate,
            sink=sink,
            extra={"duplicate_of": existing.call_id},
        )
        return duplicate

    async def cancel(self, call_id: str) -> bool:
        """Cancel one branch without touching the others.

        A pending call flips straight to ``CANCELLED``. A running call has
        its task cancelled and event set; the task's own handler records the
        cancelled outcome so the result stays recoverable. Returns ``False``
        for unknown or already-terminal calls.
        """
        record = self._owners.get(call_id)
        if record is None or record.is_terminal():
            return False

        if record.status == ToolCallStatus.PENDING:
            record.transition(
                ToolCallStatus.CANCELLED,
                error=ToolCallCancelled(call_id),
            )
            self._emit_cancelled(record)
            return True

        event = self._cancel_events.get(call_id)
        if event is not None:
            event.set()
        task = self._tasks.get(call_id)
        if task is not None:
            task.cancel()
        return True

    # ---- execution -----------------------------------------------------

    async def run(
        self,
        requests: Sequence[ToolCallRequest[Any]],
    ) -> AggregatedToolCalls:
        """Validate, submit and run the batch concurrently, then aggregate."""
        validate_tool_calls(requests)
        for request in requests:
            self.submit(request)

        tasks = [
            asyncio.create_task(self._run_one(record))
            for record in self._owners.values()
            if record.status == ToolCallStatus.PENDING
        ]
        # Gather with return_exceptions so one branch can never cancel the
        # gather for the rest; _run_one already records errors per branch.
        await asyncio.gather(*tasks, return_exceptions=True)
        return self.aggregate()

    async def run_one(
        self,
        request: ToolCallRequest[Any],
    ) -> ToolCallResult[Any]:
        """Submit and run a single call, returning its frozen result."""
        record = self.submit(request)
        if record.status == ToolCallStatus.DUPLICATE:
            return ToolCallResult.from_record(record)
        if record.status == ToolCallStatus.PENDING:
            await self._run_one(record)
        return ToolCallResult.from_record(record)

    async def _invoke(
        self, handler: AsyncToolHandler, record: ToolCallRecord[Any]
    ) -> Any:
        kwargs = dict(record.arguments)
        if inspect.iscoroutinefunction(handler):
            return await handler(**kwargs)
        return handler(**kwargs)

    async def _run_one(self, record: ToolCallRecord[Any]) -> None:
        handler = self._handlers.get(record.name)
        sink = HookMessageSink(record.message_log)
        event = self._cancel_events.get(record.call_id)

        if handler is None:
            # Follow the state machine (PENDING -> RUNNING -> FAILED) instead
            # of jumping straight to a terminal state.
            record.transition(ToolCallStatus.RUNNING)
            record.transition(
                ToolCallStatus.FAILED,
                error=KeyError(f"no handler registered for {record.name!r}"),
            )
            self.hooks.emit(
                ToolHookName.CALL_ERROR,
                record,
                sink=sink,
                extra={"error": record.error},
            )
            return

        if record.status != ToolCallStatus.PENDING:
            if record.status == ToolCallStatus.CANCELLED:
                self._emit_cancelled(record)
            return
        record.transition(ToolCallStatus.RUNNING)
        self.hooks.emit(ToolHookName.CALL_START, record, sink=sink)

        task = asyncio.current_task()
        if task is not None:
            self._tasks[record.call_id] = task

        try:
            value = await self._invoke(handler, record)
        except asyncio.CancelledError:
            # Cooperative cancellation: record a recoverable cancelled
            # outcome instead of letting the CancelledError escape and take
            # down sibling branches.
            if event is not None:
                event.set()
            record.transition(
                ToolCallStatus.CANCELLED,
                error=ToolCallCancelled(record.call_id),
            )
            self._emit_cancelled(record)
            return
        except Exception as error:  # noqa: BLE001 - captured per branch
            record.transition(ToolCallStatus.FAILED, error=error)
            self.hooks.emit(
                ToolHookName.CALL_ERROR,
                record,
                sink=sink,
                extra={"error": error},
            )
            return

        if event is not None and event.is_set():
            record.transition(
                ToolCallStatus.CANCELLED,
                error=ToolCallCancelled(record.call_id),
            )
            self._emit_cancelled(record)
            return

        record.transition(ToolCallStatus.SUCCEEDED, result=value)
        self.hooks.emit(
            ToolHookName.CALL_SUCCESS,
            record,
            sink=sink,
            extra={"result": value},
        )

    def _emit_cancelled(self, record: ToolCallRecord[Any]) -> None:
        sink = HookMessageSink(record.message_log)
        self.hooks.emit(ToolHookName.CALL_CANCELLED, record, sink=sink)

    # ---- output --------------------------------------------------------

    def aggregate(self) -> AggregatedToolCalls:
        results = aggregate(self.records)
        self.hooks.emit_batch_complete(list(results.results))
        return results
