"""Batch validation and aggregation for tool calls."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from instructor.v2.tool_runtime.exceptions import ToolAggregationError
from instructor.v2.tool_runtime.messages import (
    RoleSequenceError,
    validate_role_sequence,
)
from instructor.v2.tool_runtime.models import (
    ToolCallRecord,
    ToolCallRequest,
    ToolCallResult,
    ToolCallStatus,
)


def validate_tool_calls(
    requests: Sequence[ToolCallRequest[Any]] | Iterable[ToolCallRequest[Any]],
) -> list[ToolCallRequest[Any]]:
    """Validate a batch before anything executes.

    Every ``call_id`` must be non-empty and unique within the batch, and the
    batch itself must contain at least one call. The whole list of problems
    is reported in one error so callers do not fix duplicate ids one at a
    time.
    """
    normalized = list(requests)
    problems: list[str] = []
    if not normalized:
        problems.append("at least one tool call is required")

    seen: set[str] = set()
    duplicates: set[str] = set()
    for index, request in enumerate(normalized):
        if not isinstance(request, ToolCallRequest):
            problems.append(
                f"item[{index}] is not a ToolCallRequest (got {type(request).__name__})"
            )
            continue
        if request.call_id in seen:
            duplicates.add(request.call_id)
        seen.add(request.call_id)

    for call_id in sorted(duplicates):
        problems.append(f"duplicate tool call id {call_id!r} within batch")

    if problems:
        raise ToolAggregationError(problems)
    return normalized


@dataclass(frozen=True)
class AggregatedToolCalls:
    """The confirmed outcome of a whole batch.

    Only terminal records are included. Pending/running work is excluded by
    construction, so unfinished operations can never pollute a confirmed
    aggregate. The four outcome groups are also exposed separately for
    callers that need to retry failures or surface cancellations.
    """

    results: tuple[ToolCallResult[Any], ...]
    successes: tuple[ToolCallResult[Any], ...]
    failures: tuple[ToolCallResult[Any], ...]
    cancelled: tuple[ToolCallResult[Any], ...]
    duplicates: tuple[ToolCallResult[Any], ...]

    @property
    def all_succeeded(self) -> bool:
        """True when every confirmed call succeeded (no failure/cancel)."""
        return not self.failures and not self.cancelled and bool(self.results)

    def values(self) -> list[Any]:
        """Return successful results in original submission order."""
        return [item.result for item in self.successes]

    def by_id(self) -> dict[str, ToolCallResult[Any]]:
        """Index every confirmed result by call id."""
        return {item.call_id: item for item in self.results}


def aggregate(
    records: Sequence[ToolCallRecord[Any]] | Iterable[ToolCallRecord[Any]],
) -> AggregatedToolCalls:
    """Freeze finished records into an :class:`AggregatedToolCalls`.

    Aggregation re-validates what the per-call state machine already
    enforced locally:

    * call ids remain unique across the batch;
    * every record is terminal (pending/running work is reported, never
      silently included);
    * each call's message log still passes the role-sequence rules.
    """
    record_list = list(records)
    problems: list[str] = []

    # Owner records are the non-duplicate submissions. Duplicate records are
    # allowed to reuse an owner's call_id — they carry ``duplicate_of`` to
    # point at it — so uniqueness is enforced on owners rather than every row.
    owner_ids: set[str] = set()
    record_ids = {record.call_id for record in record_list}
    for record in record_list:
        if record.status == ToolCallStatus.DUPLICATE:
            target = record.duplicate_of
            if target is None or target not in record_ids:
                problems.append(
                    f"duplicate record {record.call_id!r} resolves to unknown "
                    f"call id {target!r}"
                )
            continue
        if record.call_id in owner_ids:
            problems.append(f"duplicate tool call id {record.call_id!r} at aggregation")
        owner_ids.add(record.call_id)
        if not record.is_terminal():
            problems.append(
                f"tool call {record.call_id!r} is still "
                f"{record.status.value!r}; cannot aggregate unfinished work"
            )
        try:
            validate_role_sequence(record.message_log.messages)
        except RoleSequenceError as error:
            problems.append(f"tool call {record.call_id!r}: {error}")

    if problems:
        raise ToolAggregationError(problems)

    ordered = sorted(record_list, key=lambda record: record.order)
    results = tuple(ToolCallResult.from_record(record) for record in ordered)

    def _group(status: ToolCallStatus) -> tuple[ToolCallResult[Any], ...]:
        return tuple(item for item in results if item.status == status)

    return AggregatedToolCalls(
        results=results,
        successes=_group(ToolCallStatus.SUCCEEDED),
        failures=_group(ToolCallStatus.FAILED),
        cancelled=_group(ToolCallStatus.CANCELLED),
        duplicates=_group(ToolCallStatus.DUPLICATE),
    )
