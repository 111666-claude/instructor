"""Per-call state machine for the tool runtime.

Each tool call owns an independent :class:`ToolCallStatus`. The transition
table here is the single source of truth for which moves are legal; engines
go through :func:`can_transition` / :meth:`ToolCallRecord.transition` rather
than mutating status fields directly, so a terminal result can never be
overwritten by a late-arriving cancellation or a retried failure.
"""

from __future__ import annotations

from enum import Enum


class ToolCallStatus(str, Enum):
    """Lifecycle states a single tool call moves through.

    The enum inherits from :class:`str` so serialized records stay plain
    strings in old request data and JSON payloads.
    """

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    DUPLICATE = "duplicate"


#: States from which no further transition is possible. A record that reaches
#: one of these is a confirmed outcome and is safe to expose to callers.
TERMINAL_STATUSES: frozenset[ToolCallStatus] = frozenset(
    {
        ToolCallStatus.SUCCEEDED,
        ToolCallStatus.FAILED,
        ToolCallStatus.CANCELLED,
        ToolCallStatus.DUPLICATE,
    }
)

#: The complete legal transition graph. Anything not listed here is rejected.
ALLOWED_TRANSITIONS: dict[ToolCallStatus, frozenset[ToolCallStatus]] = {
    ToolCallStatus.PENDING: frozenset(
        {
            ToolCallStatus.RUNNING,
            ToolCallStatus.CANCELLED,
            ToolCallStatus.DUPLICATE,
        }
    ),
    ToolCallStatus.RUNNING: frozenset(
        {
            ToolCallStatus.SUCCEEDED,
            ToolCallStatus.FAILED,
            # Cooperative cancellation landing while the branch is executing.
            ToolCallStatus.CANCELLED,
        }
    ),
    ToolCallStatus.SUCCEEDED: frozenset(),
    ToolCallStatus.FAILED: frozenset(),
    ToolCallStatus.CANCELLED: frozenset(),
    ToolCallStatus.DUPLICATE: frozenset(),
}


def can_transition(
    current: ToolCallStatus,
    target: ToolCallStatus,
) -> bool:
    """Return whether moving from ``current`` to ``target`` is legal."""
    return target in ALLOWED_TRANSITIONS.get(current, frozenset())


def is_terminal(status: ToolCallStatus) -> bool:
    """Return whether ``status`` is a confirmed, immutable outcome."""
    return status in TERMINAL_STATUSES
