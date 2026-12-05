"""Synchronous engine that runs tool calls with independent per-call state."""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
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

SyncToolHandler = Callable[..., Any]


class ToolCallEngine:
    """Run batches of sync tool calls without shared failure state.

    Each call gets its own :class:`ToolCallRecord` and state machine. A
    handler raising only marks *that* call failed; the other branches keep
    their results. Cancellation targets one id and never propagates to
    unrelated calls. Re-submitting an id is idempotent by default: the
    duplicate gets its own ``DUPLICATE`` record that resolves to the original
    without executing the handler a second time.

    Args:
        handlers: Mapping of tool name to a sync callable. The callable
            receives the request's keyword arguments.
        hooks: Optional lifecycle hook bus.
        on_duplicate: ``"reuse"`` (default) records a duplicate that resolves
            to the original call; ``"reject"`` raises
            :class:`DuplicateToolCallError` while leaving the original
            untouched.
        max_workers: When > 1, batch calls run in a thread pool. The default
            of 1 runs calls sequentially in submission order.
    """

    def __init__(
        self,
        handlers: Mapping[str, SyncToolHandler],
        hooks: ToolHooks | None = None,
        *,
        on_duplicate: str = "reuse",
        max_workers: int = 1,
    ) -> None:
        if on_duplicate not in {"reuse", "reject"}:
            raise ValueError('on_duplicate must be "reuse" or "reject"')
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self._handlers = dict(handlers)
        self.hooks = hooks or ToolHooks()
        self.on_duplicate = on_duplicate
        self.max_workers = max_workers
        #: One slot per call id, always pointing at the owning record so the
        #: handler for a given id executes at most once.
        self._owners: dict[str, ToolCallRecord[Any]] = {}
        #: Every submission (owners plus duplicate records), in order.
        self._records: list[ToolCallRecord[Any]] = []
        self._duplicate_seq = itertools.count(1)
        self._lock = threading.RLock()

    # ---- registry ------------------------------------------------------

    @property
    def records(self) -> list[ToolCallRecord[Any]]:
        """All submission records in submission order."""
        with self._lock:
            return list(self._records)

    def get(self, call_id: str) -> ToolCallRecord[Any] | None:
        """Return the owning record for ``call_id`` if it was submitted."""
        return self._owners.get(call_id)

    def submit(self, request: ToolCallRequest[Any]) -> ToolCallRecord[Any]:
        """Register one call, applying the duplicate policy.

        The first submission for an id creates a ``PENDING`` owner record and
        nothing executes. Later submissions either raise
        (:class:`DuplicateToolCallError`) or produce an independent, terminal
        ``DUPLICATE`` record whose ``duplicate_of`` points at the owner.
        """
        with self._lock:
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
            self._records.append(record)
            return record

    def _record_duplicate(
        self,
        request: ToolCallRequest[Any],
        existing: ToolCallRecord[Any],
    ) -> ToolCallRecord[Any]:
        # The duplicate record is a distinct submission (its own state and
        # message log) but resolves to the owner id. It is created already
        # terminal, so it never runs the handler and can't be cancelled into
        # the owner's state.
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

    def cancel(self, call_id: str) -> bool:
        """Request cancellation of one owning call.

        Returns ``True`` when this call flipped a pending owner to
        ``CANCELLED`` or flagged a running one for cooperative cancellation.
        A running sync handler cannot be interrupted; its completion checks
        the flag and discards its result into a cancelled outcome. Cancelling
        an unknown id, or one already terminal, returns ``False`` and never
        affects unrelated calls or prior duplicate records.
        """
        with self._lock:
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
            # Running: flag cooperative cancellation for the completion path.
            record.__dict__["_cancel_requested"] = True
            return True

    @staticmethod
    def _cancel_requested(record: ToolCallRecord[Any]) -> bool:
        return bool(record.__dict__.get("_cancel_requested"))

    # ---- execution -----------------------------------------------------

    def run(
        self,
        requests: Sequence[ToolCallRequest[Any]],
    ) -> AggregatedToolCalls:
        """Validate, submit and execute a whole batch, then aggregate."""
        validate_tool_calls(requests)
        for request in requests:
            self.submit(request)

        pending = [
            record
            for record in self._owners.values()
            if record.status == ToolCallStatus.PENDING
        ]

        if self.max_workers == 1:
            for record in sorted(pending, key=lambda item: item.order):
                self._run_one(record)
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {
                    pool.submit(self._run_one, record): record for record in pending
                }
                for future in as_completed(futures):
                    # _run_one captures every handler error; result() only
                    # surfaces unexpected defects in the engine itself.
                    future.result()

        return self.aggregate()

    def run_one(
        self,
        request: ToolCallRequest[Any],
    ) -> ToolCallResult[Any]:
        """Submit and execute a single call, returning its frozen result."""
        record = self.submit(request)
        if record.status == ToolCallStatus.DUPLICATE:
            return ToolCallResult.from_record(record)
        if record.status == ToolCallStatus.PENDING:
            self._run_one(record)
        return ToolCallResult.from_record(record)

    def _run_one(self, record: ToolCallRecord[Any]) -> None:
        handler = self._handlers.get(record.name)
        sink = HookMessageSink(record.message_log)

        if handler is None:
            with record._lock:  # noqa: SLF001 - same-package state machine
                # Follow the state machine (PENDING -> RUNNING -> FAILED)
                # instead of jumping straight to a terminal state.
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

        with record._lock:  # noqa: SLF001
            if record.status != ToolCallStatus.PENDING:
                # Cancelled between scheduling and execution.
                if record.status == ToolCallStatus.CANCELLED:
                    self._emit_cancelled(record)
                return
            record.transition(ToolCallStatus.RUNNING)

        self.hooks.emit(ToolHookName.CALL_START, record, sink=sink)

        try:
            value = handler(**dict(record.arguments))
        except Exception as error:  # noqa: BLE001 - captured per branch
            with record._lock:  # noqa: SLF001
                if self._cancel_requested(record):
                    record.transition(
                        ToolCallStatus.CANCELLED,
                        error=ToolCallCancelled(record.call_id),
                    )
                    self._emit_cancelled(record)
                    return
                record.transition(ToolCallStatus.FAILED, error=error)
            self.hooks.emit(
                ToolHookName.CALL_ERROR,
                record,
                sink=sink,
                extra={"error": error},
            )
            return

        with record._lock:  # noqa: SLF001
            if self._cancel_requested(record):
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
        """Aggregate every registered, confirmed record."""
        results = aggregate(self.records)
        self.hooks.emit_batch_complete(list(results.results))
        return results
