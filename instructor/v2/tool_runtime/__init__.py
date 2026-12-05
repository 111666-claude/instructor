"""Resilient execution for batches of tool calls.

The runtime in this package gives every tool call its own state machine so
that one branch failing or being cancelled cannot discard the results of the
branches that already succeeded. It is deliberately separate from the
:mod:`instructor.v2.dsl.parallel` parser, which turns a single LLM completion
into structured models; this package coordinates the *execution* of tools,
whether those calls originated from an LLM response or plain application code.
"""

from __future__ import annotations

from instructor.v2.tool_runtime.aggregation import (
    AggregatedToolCalls,
    aggregate,
    validate_tool_calls,
)
from instructor.v2.tool_runtime.async_engine import AsyncToolCallEngine
from instructor.v2.tool_runtime.engine import ToolCallEngine
from instructor.v2.tool_runtime.hooks import ToolHookName, ToolHooks
from instructor.v2.tool_runtime.messages import (
    MessageLog,
    RoleSequenceError,
    validate_role_sequence,
)
from instructor.v2.tool_runtime.models import (
    ToolCallRecord,
    ToolCallRequest,
    ToolCallResult,
    ToolCallStatus,
)
from instructor.v2.tool_runtime.state import (
    TERMINAL_STATUSES,
    ALLOWED_TRANSITIONS,
    can_transition,
)

__all__ = [
    "AggregatedToolCalls",
    "ALLOWED_TRANSITIONS",
    "MessageLog",
    "RoleSequenceError",
    "TERMINAL_STATUSES",
    "AsyncToolCallEngine",
    "ToolCallEngine",
    "ToolCallRecord",
    "ToolCallRequest",
    "ToolCallResult",
    "ToolCallStatus",
    "ToolHookName",
    "ToolHooks",
    "aggregate",
    "can_transition",
    "validate_role_sequence",
    "validate_tool_calls",
]
