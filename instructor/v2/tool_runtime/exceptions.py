"""Exceptions raised by the tool-call execution runtime."""

from __future__ import annotations

from typing import Any

from instructor.v2.core.errors import InstructorError


class ToolRuntimeError(InstructorError):
    """Base class for every error raised by the tool runtime."""


class ToolCallStateError(ToolRuntimeError):
    """A state-machine transition was requested that the runtime does not allow.

    Terminal outcomes (success, failure, cancellation, duplicate resolution)
    are immutable; attempts to overwrite them raise this error so that an
    unfinished operation can never corrupt a confirmed result.
    """

    def __init__(self, call_id: str, current: str, requested: str):
        self.call_id = call_id
        self.current = current
        self.requested = requested
        super().__init__(
            f"Tool call {call_id!r} is in terminal/current state "
            f"{current!r}; cannot transition to {requested!r}"
        )


class DuplicateToolCallError(ToolRuntimeError):
    """Raised for hard duplicate submissions when the policy rejects them.

    The default engine policy resolves duplicates idempotently instead of
    raising. Callers that prefer a hard failure pass
    ``on_duplicate="reject"``; the original, already-registered record stays
    untouched and is attached as :attr:`existing`.
    """

    def __init__(self, call_id: str, existing: Any):
        self.call_id = call_id
        self.existing = existing
        super().__init__(
            f"Tool call {call_id!r} was already submitted; duplicate rejected"
        )


class ToolCallCancelled(ToolRuntimeError):
    """Raised inside an executing branch when its cancellation was requested.

    Sync tool handlers cannot be interrupted safely, so the runtime raises
    this error at the next await/cooperative checkpoint under the async
    engine, and treats a pre-execution cancellation as a recorded outcome
    instead of running the handler.
    """

    def __init__(self, call_id: str):
        self.call_id = call_id
        super().__init__(f"Tool call {call_id!r} was cancelled")


class ToolAggregationError(ToolRuntimeError):
    """The batch cannot be aggregated: duplicate ids or an invalid role sequence.

    :attr:`problems` lists every issue found in one pass so callers can fix
    the whole batch instead of learning about one error per attempt.
    """

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        detail = "; ".join(self.problems) if self.problems else "unknown problem"
        super().__init__(f"Cannot aggregate tool calls: {detail}")


class ToolHookError(ToolRuntimeError):
    """A hook handler raised; used only when a caller opts into hard failures."""

    def __init__(self, hook: str, call_id: str, original: BaseException):
        self.hook = hook
        self.call_id = call_id
        self.original = original
        super().__init__(
            f"{hook} hook for tool call {call_id!r} failed: "
            f"{type(original).__name__}: {original}"
        )
