"""Append-only message log with role-sequence validation.

Hooks and tool handlers must not be able to rewrite history: a successful
call's confirmed messages would otherwise be corrupted by a later failing
branch. :class:`MessageLog` therefore exposes appends but never mutation or
deletion, and every append is checked against the OpenAI-style role rules so
that a ``tool`` reply cannot reference a missing or duplicated
``tool_call_id``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

#: Roles the runtime knows how to validate. Anything else is rejected rather
#: than passed through silently.
ALLOWED_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})


class RoleSequenceError(ValueError):
    """A message list violates the role/tool_call_id ordering rules."""


def _tool_call_ids(assistant_message: Mapping[str, Any]) -> list[str]:
    raw = assistant_message.get("tool_calls")
    if not raw:
        return []
    ids: list[str] = []
    for call in raw:
        call_id = (
            call.get("id") if isinstance(call, Mapping) else getattr(call, "id", None)
        )
        if call_id is not None:
            ids.append(str(call_id))
    return ids


def validate_role_sequence(
    messages: Iterable[Mapping[str, Any]],
    *,
    require_all_answered: bool = True,
) -> list[dict[str, Any]]:
    """Validate an OpenAI-style message sequence.

    Rules enforced:

    1. Every role is one of :data:`ALLOWED_ROLES`.
    2. Assistant ``tool_calls`` ids are unique across the whole sequence.
    3. Every ``tool`` message carries a ``tool_call_id`` that references a
       tool call declared by an earlier assistant message.
    4. Every declared assistant tool call receives exactly one matching
       ``tool`` reply, so an assistant turn can never be left half-answered.

    Rule 4 is a whole-sequence check. Incremental appends pass
    ``require_all_answered=False`` because an assistant turn is momentarily
    unanswered between its declaration and the following tool reply; the
    final aggregation keeps the strict check enabled.

    Returns a shallow-copied list of the messages when valid, and raises
    :class:`RoleSequenceError` listing every problem found otherwise.
    """
    normalized = [dict(message) for message in messages]
    problems: list[str] = []

    declared_ids: set[str] = set()
    answered_ids: set[str] = set()

    for index, message in enumerate(normalized):
        role = message.get("role")
        if role not in ALLOWED_ROLES:
            problems.append(f"message[{index}] has disallowed role {role!r}")
            continue

        if role == "assistant":
            for call_id in _tool_call_ids(message):
                if call_id in declared_ids:
                    problems.append(
                        f"duplicate assistant tool_call_id {call_id!r} "
                        f"at message[{index}]"
                    )
                declared_ids.add(call_id)

        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id is None:
                problems.append(f"tool message[{index}] is missing tool_call_id")
                continue
            call_id = str(call_id)
            if call_id not in declared_ids:
                problems.append(
                    f"tool message[{index}] references unknown tool_call_id {call_id!r}"
                )
            if call_id in answered_ids:
                problems.append(
                    f"tool_call_id {call_id!r} answered more than once "
                    f"at message[{index}]"
                )
            answered_ids.add(call_id)

    unanswered = declared_ids - answered_ids
    if require_all_answered:
        for call_id in sorted(unanswered):
            problems.append(
                f"assistant tool_call_id {call_id!r} has no matching tool reply"
            )

    if problems:
        raise RoleSequenceError("; ".join(problems))
    return normalized


@dataclass
class HookMessageSink:
    """The only message surface handed to hook handlers.

    It deliberately lacks any remove/update method: hooks can append
    controlled messages but cannot touch previously confirmed history.
    """

    _log: MessageLog

    def append(self, message: Mapping[str, Any]) -> None:
        """Append one validated message to the bound call's log."""
        self._log.append(message)

    def extend(self, messages: Iterable[Mapping[str, Any]]) -> None:
        """Append validated messages in order."""
        for message in messages:
            self._log.append(message)

    @property
    def messages(self) -> list[dict[str, Any]]:
        """A defensive snapshot; mutating it never touches the log."""
        return self._log.snapshot()


@dataclass
class MessageLog:
    """An append-only, always-valid sequence of messages.

    The constructor validates any seed messages (e.g. messages restored from
    old serialized data), and every later :meth:`append` re-validates the
    whole sequence so the log cannot enter an invalid state incrementally.
    """

    _messages: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Normalize through the validator so externally constructed logs start
        # in a valid state and store plain dict copies. A seed log may
        # legitimately end on an assistant turn (tool reply arrives later),
        # so the strict "every call answered" check is left to aggregation.
        self._messages = validate_role_sequence(
            self._messages, require_all_answered=False
        )

    def append(self, message: Mapping[str, Any]) -> None:
        """Validate and append ``message``; invalid messages are rejected."""
        candidate = [*self._messages, dict(message)]
        # Re-validating the full sequence keeps the per-append check identical
        # to the aggregation-time check instead of drifting into two rule sets.
        self._messages = validate_role_sequence(candidate, require_all_answered=False)

    def extend(self, messages: Iterable[Mapping[str, Any]]) -> None:
        """Append a batch of messages atomically."""
        candidate = [*self._messages, *(dict(message) for message in messages)]
        self._messages = validate_role_sequence(candidate, require_all_answered=False)

    def snapshot(self) -> list[dict[str, Any]]:
        """Return a deep-enough copy safe for callers to mutate freely."""
        return [dict(message) for message in self._messages]

    @property
    def messages(self) -> list[dict[str, Any]]:
        """Read-only access as fresh copies."""
        return self.snapshot()

    def __len__(self) -> int:
        return len(self._messages)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.snapshot())
