"""Data models for tool calls and their independent execution state."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, TypeVar

from instructor.v2.tool_runtime.messages import MessageLog
from instructor.v2.tool_runtime.state import (
    ALLOWED_TRANSITIONS,
    ToolCallStatus,
    is_terminal,
)

T = TypeVar("T")

#: Handler shape accepted by the sync engine. Async handlers are wrapped by
#: the async engine instead.
ToolHandler = Callable[..., Any]


@dataclass(frozen=True)
class ToolCallRequest(Generic[T]):
    """One submitted tool invocation.

    Attributes:
        call_id: Stable, batch-unique identifier echoed back on every result
            and tool message. The runtime never invents ids, so ``tool_call_id``
            mismatches between an assistant turn and a tool reply cannot pass
            aggregation silently.
        name: Tool/function name the model (or caller) selected.
        arguments: Keyword arguments for the handler.
    """

    call_id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.call_id, str) or not self.call_id:
            raise ValueError("call_id must be a non-empty string")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        if not isinstance(self.arguments, Mapping):
            raise TypeError("arguments must be a mapping")


@dataclass
class ToolCallRecord(Generic[T]):
    """Mutable, independently tracked state for one call.

    The record is the only object allowed to change status. All writes go
    through :meth:`transition`, which enforces the state machine in
    :mod:`instructor.v2.tool_runtime.state`; a record that reached a terminal
    outcome rejects further writes instead of letting a late callback mutate
    confirmed state.
    """

    call_id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    status: ToolCallStatus = ToolCallStatus.PENDING
    result: Any = None
    error: BaseException | None = None
    message_log: MessageLog = field(default_factory=MessageLog)
    order: int = 0
    #: Set when this submission was a duplicate of another record.
    duplicate_of: str | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # ---- state machine -------------------------------------------------

    def transition(
        self,
        target: ToolCallStatus,
        *,
        result: Any = None,
        error: BaseException | None = None,
        duplicate_of: str | None = None,
    ) -> None:
        """Move to ``target`` if the transition is legal.

        Raises:
            ToolCallStateError: when the current state cannot move to
                ``target``. Terminal states always raise.
        """
        from instructor.v2.tool_runtime.exceptions import ToolCallStateError

        with self._lock:
            current = self.status
            if target not in ALLOWED_TRANSITIONS.get(current, frozenset()):
                raise ToolCallStateError(self.call_id, current.value, target.value)
            self.status = target
            if target == ToolCallStatus.SUCCEEDED:
                self.result = result
                self.error = None
            elif target in (
                ToolCallStatus.FAILED,
                ToolCallStatus.CANCELLED,
            ):
                self.error = error
            elif target == ToolCallStatus.DUPLICATE:
                self.duplicate_of = (
                    duplicate_of if duplicate_of is not None else self.call_id
                )
            return None

    def is_terminal(self) -> bool:
        """Return whether this record holds a confirmed outcome."""
        return is_terminal(self.status)

    # ---- serialization -------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize the record, including the controlled message log."""
        return {
            "call_id": self.call_id,
            "name": self.name,
            "arguments": dict(self.arguments),
            "status": self.status.value,
            "result": self.result,
            "error": None if self.error is None else repr(self.error),
            "order": self.order,
            "duplicate_of": self.duplicate_of,
            "messages": list(self.message_log.messages),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ToolCallRecord[T]:
        """Rebuild a record from serialized data.

        Old payloads written before extra fields existed still load: missing
        optional fields fall back to their defaults rather than failing, so
        in-flight data survives an upgrade.
        """
        status_value = payload.get("status", ToolCallStatus.PENDING.value)
        status = (
            status_value
            if isinstance(status_value, ToolCallStatus)
            else ToolCallStatus(status_value)
        )
        record = cls(
            call_id=payload["call_id"],
            name=payload["name"],
            arguments=dict(payload.get("arguments", {})),
            status=status,
            result=payload.get("result"),
            order=int(payload.get("order", 0)),
            duplicate_of=payload.get("duplicate_of"),
        )
        messages = payload.get("messages")
        if isinstance(messages, list):
            record.message_log = MessageLog(messages)
        return record


@dataclass(frozen=True)
class ToolCallResult(Generic[T]):
    """Immutable outcome handed back for one call.

    The four terminal outcomes are distinguishable through :attr:`status`
    (and the ``is_*`` helpers) without having to inspect exception types.
    Every outcome — including cancellation, failure and duplicate
    resolution — stays recoverable: the original result/error and the id of
    the record a duplicate resolved to are preserved.
    """

    call_id: str
    name: str
    status: ToolCallStatus
    order: int
    result: Any = None
    error: BaseException | None = None
    duplicate_of: str | None = None

    @property
    def ok(self) -> bool:
        """True only for a normally completed call."""
        return self.status == ToolCallStatus.SUCCEEDED

    @property
    def cancelled(self) -> bool:
        """True when the call was cancelled before or during execution."""
        return self.status == ToolCallStatus.CANCELLED

    @property
    def failed(self) -> bool:
        """True when the handler raised and the error was captured."""
        return self.status == ToolCallStatus.FAILED

    @property
    def duplicate(self) -> bool:
        """True when this submission resolved to an earlier call id."""
        return self.status == ToolCallStatus.DUPLICATE

    @classmethod
    def from_record(cls, record: ToolCallRecord[T]) -> ToolCallResult[T]:
        """Freeze a record's current state into an immutable result."""
        return cls(
            call_id=record.call_id,
            name=record.name,
            status=record.status,
            order=record.order,
            result=record.result,
            error=record.error,
            duplicate_of=record.duplicate_of,
        )
