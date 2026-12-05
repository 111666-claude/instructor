"""Hook bus for tool-call lifecycle events.

Hooks observe every per-call transition and may append controlled messages
through the :class:`~instructor.v2.tool_runtime.messages.HookMessageSink` they
receive. They cannot mutate existing messages or change a call's status: a
hook that raises is isolated to its own call by default (a warning is
emitted), matching the defensive behavior of
:class:`instructor.v2.core.hooks.Hooks`.
"""

from __future__ import annotations

import inspect
import warnings
from collections import defaultdict
from enum import Enum
from inspect import Parameter
from typing import Any, Protocol

from instructor.v2.tool_runtime.messages import HookMessageSink
from instructor.v2.tool_runtime.models import ToolCallRecord, ToolCallResult


class ToolHookName(Enum):
    """Lifecycle events emitted once per tool call."""

    CALL_START = "tool:start"
    CALL_SUCCESS = "tool:success"
    CALL_ERROR = "tool:error"
    CALL_CANCELLED = "tool:cancelled"
    CALL_DUPLICATE = "tool:duplicate"
    BATCH_COMPLETE = "tool:batch_complete"


class ToolHookHandler(Protocol):
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


#: Hook names where returning a message dict (or list of dicts) is treated as
#: a request to append to the call's controlled log. Returning ``None`` means
#: the hook only observed the event.
_APPENDING_HOOKS: frozenset[ToolHookName] = frozenset(
    {
        ToolHookName.CALL_START,
        ToolHookName.CALL_SUCCESS,
        ToolHookName.CALL_ERROR,
        ToolHookName.CALL_CANCELLED,
    }
)


def _is_message(value: Any) -> bool:
    return isinstance(value, dict) and "role" in value


class ToolHooks:
    """Registry and emitter for tool lifecycle hooks.

    Handlers receive the live :class:`ToolCallRecord` plus a
    :class:`HookMessageSink`. The sink is the only supported way to add
    messages; handlers that return message dicts get those dicts appended
    through the same validated path.
    """

    def __init__(self, *, raise_on_error: bool = False) -> None:
        self._handlers: defaultdict[ToolHookName, list[ToolHookHandler]] = defaultdict(
            list
        )
        #: When False (default) a failing hook warns and the call continues.
        #: When True the original error is re-raised wrapped in ToolHookError.
        self.raise_on_error = raise_on_error

    def on(
        self,
        hook_name: ToolHookName | str,
        handler: ToolHookHandler,
    ) -> None:
        """Register ``handler`` for an event."""
        name = (
            hook_name
            if isinstance(hook_name, ToolHookName)
            else ToolHookName(hook_name)
        )
        self._handlers[name].append(handler)

    def off(self, hook_name: ToolHookName | str, handler: ToolHookHandler) -> None:
        """Remove a previously registered handler."""
        name = (
            hook_name
            if isinstance(hook_name, ToolHookName)
            else ToolHookName(hook_name)
        )
        if handler in self._handlers[name]:
            self._handlers[name].remove(handler)

    def clear(self) -> None:
        """Remove every registered handler."""
        self._handlers.clear()

    def emit(
        self,
        hook_name: ToolHookName,
        record: ToolCallRecord[Any],
        *,
        sink: HookMessageSink | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Emit one event, isolating handler failures.

        Handler additions/removals take effect on the next emission because
        the handler list is snapshotted before iteration.
        """
        from instructor.v2.tool_runtime.exceptions import ToolHookError

        payload: dict[str, Any] = {
            "record": record,
            "call_id": record.call_id,
            "name": record.name,
            # Always present (may be None) so positional handler parameters
            # map onto a stable canonical key order.
            "sink": sink,
        }
        if extra:
            payload.update(extra)

        for handler in self._handlers[hook_name].copy():
            try:
                returned = self._invoke(handler, payload)
                if (
                    sink is not None
                    and hook_name in _APPENDING_HOOKS
                    and returned is not None
                ):
                    self._append_returned(sink, returned)
            except Exception as error:  # noqa: BLE001 - boundary isolation
                if self.raise_on_error:
                    raise ToolHookError(
                        hook_name.value, record.call_id, error
                    ) from error
                warnings.warn(
                    f"Error in {hook_name.value} handler for "
                    f"{record.call_id!r} ({type(error).__name__}: {error})",
                    stacklevel=2,
                )

    @staticmethod
    def _invoke(handler: ToolHookHandler, payload: dict[str, Any]) -> Any:
        """Call ``handler`` once, adapting to its declared parameters.

        The adaptation is driven by the handler's signature rather than by
        retrying on :class:`TypeError`, so a handler that mutates state can
        never run twice. It supports the full range of observed shapes:

        * parameters named after payload keys (``record``, ``sink``, ...);
        * renamed positional parameters, matched by position;
        * ``**kwargs`` collectors receiving the whole payload;
        * zero-argument handlers.
        """
        try:
            signature = inspect.signature(handler)
        except (TypeError, ValueError):
            # Builtins and other objects without an introspectable signature.
            return handler(payload["record"])

        parameters = list(signature.parameters.values())
        if not parameters:
            return handler()

        payload_items = list(payload.items())
        payload_values = list(payload.values())

        positional: list[Any] = []
        kwargs: dict[str, Any] = {}
        has_var_positional = False
        var_keyword: Parameter | None = None
        #: Number of positional-only/positional-or-keyword parameters seen so
        #: far. Renamed params are matched by *this* position (not the full
        #: signature index), so a renamed second param still maps correctly.
        positional_index = 0

        for param in parameters:
            if param.kind is Parameter.VAR_KEYWORD:
                var_keyword = param
            elif param.kind is Parameter.VAR_POSITIONAL:
                has_var_positional = True
            elif param.kind is Parameter.KEYWORD_ONLY:
                if param.name in payload:
                    kwargs[param.name] = payload[param.name]
            else:  # POSITIONAL_ONLY or POSITIONAL_OR_KEYWORD
                if param.name in payload:
                    positional.append(payload[param.name])
                elif positional_index < len(payload_values):
                    # Renamed positional parameter: match by its position in
                    # the canonical payload order (record, call_id, name,
                    # sink, ...). The payload always carries every canonical
                    # key so this index mapping stays aligned.
                    positional.append(payload_values[positional_index])
                positional_index += 1

        if has_var_positional:
            # Hand the remaining, not-yet-bound payload values to *args.
            positional.extend(payload_values[len(positional) :])

        if var_keyword is not None:
            # Forward every payload key not already bound to an explicit named
            # parameter, so renamed positional params keep their value while
            # the collector still sees the full event context.
            bound_keys = {
                param.name
                for param in parameters
                if param.kind
                in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
                and param.name in payload
            }
            kwargs.update(
                {key: value for key, value in payload_items if key not in bound_keys}
            )

        return handler(*positional, **kwargs)

    @staticmethod
    def _append_returned(sink: HookMessageSink, returned: Any) -> None:
        if _is_message(returned):
            sink.append(returned)
        elif isinstance(returned, (list, tuple)) and all(
            _is_message(item) for item in returned
        ):
            sink.extend(returned)
        # Any other return value is an observation, not a message request.

    def emit_batch_complete(self, results: list[ToolCallResult[Any]]) -> None:
        """Emit the terminal batch event; no sink exists at this point."""
        for handler in self._handlers[ToolHookName.BATCH_COMPLETE].copy():
            try:
                handler(results=results)
            except TypeError:
                handler(results)
            except Exception as error:  # noqa: BLE001 - boundary isolation
                if self.raise_on_error:
                    from instructor.v2.tool_runtime.exceptions import ToolHookError

                    raise ToolHookError(
                        ToolHookName.BATCH_COMPLETE.value, "<batch>", error
                    ) from error
                warnings.warn(
                    f"Error in tool:batch_complete handler "
                    f"({type(error).__name__}: {error})",
                    stacklevel=2,
                )

    def copy(self) -> ToolHooks:
        """Return a new instance with the same handlers and policy."""
        clone = ToolHooks(raise_on_error=self.raise_on_error)
        for name, handlers in self._handlers.items():
            clone._handlers[name].extend(handlers.copy())
        return clone
