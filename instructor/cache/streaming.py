"""Cache-aware streaming observation and provider usage tee.

The patched runtime returns a *stream* generator for ``create_partial`` and
``create_iterable`` calls.  Caching such a result is only safe once the whole
stream has been consumed and the accumulated content passes the same complete
validation as a non-streaming response.  This module provides:

* :class:`StreamUsageCollector` plus transparent sync/async tee proxies that
  observe provider-reported ``usage`` payloads in chunks without touching the
  parsed content;
* :func:`observe_cached_sync_stream` /
  :func:`observe_cached_async_stream` -- generator wrappers that forward every
  snapshot, collect the terminal result, run the completeness gate, write the
  cache exactly once on success and settle/cancel exactly once on close or
  error;
* :func:`replay_cached_sync_stream` /
  :func:`replay_cached_async_stream` -- turn a cached DSL model back into the
  snapshot/item stream callers expect.

Nothing here spawns threads or tasks or registers global state.  Every terminal
action is guarded by the per-call :class:`~instructor.cache.observability.CallSettlement`.
"""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import AsyncGenerator, Generator, Iterator, Mapping
from types import SimpleNamespace
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from instructor.cache.observability import (
    CallOutcomeStatus,
    CallSettlement,
    SettlementKind,
    normalize_usage,
)

logger = logging.getLogger("instructor.cache.streaming")

__all__ = [
    "StreamUsageCollector",
    "UsageTeeSync",
    "UsageTeeAsync",
    "collect_usage_from_chunk",
    "usage_to_jsonable",
    "cached_raw_usage",
    "observe_cached_sync_stream",
    "observe_cached_async_stream",
    "replay_cached_sync_stream",
    "replay_cached_async_stream",
]


# ---------------------------------------------------------------------------
# Usage collection from raw provider chunks
# ---------------------------------------------------------------------------


def collect_usage_from_chunk(chunk: Any) -> Any:
    """Return the verifiable usage payload carried by *chunk*, if any.

    Handles OpenAI Chat/Responses chunks (``chunk.usage``), Anthropic stream
    events (``event.message.usage`` / ``event.usage``) and plain mappings.
    """
    if chunk is None:
        return None

    usage = getattr(chunk, "usage", None)
    if usage is not None:
        return usage

    message = getattr(chunk, "message", None)
    if message is not None:
        usage = getattr(message, "usage", None)
        if usage is not None:
            return usage

    if isinstance(chunk, Mapping):
        if chunk.get("usage") is not None:
            return chunk["usage"]
        message = chunk.get("message")
        if isinstance(message, Mapping) and message.get("usage") is not None:
            return message["usage"]
    return None


class StreamUsageCollector:
    """Accumulate the last (richest) provider usage payload of a stream."""

    def __init__(self) -> None:
        self.usage: Any = None
        self.chunks_seen = 0
        self.usage_events = 0
        self.served_model: str | None = None

    def feed(self, chunk: Any) -> None:
        self.chunks_seen += 1
        model = getattr(chunk, "model", None)
        if isinstance(model, str) and model:
            self.served_model = model
        usage = collect_usage_from_chunk(chunk)
        if usage is not None:
            # The final usage-bearing chunk (OpenAI include_usage) reports the
            # complete request totals; later events win.
            self.usage = usage
            self.usage_events += 1

    def normalized(self) -> dict[str, Any]:
        return normalize_usage(self.usage)


class UsageTeeSync:
    """Transparent sync iterator proxy that tees chunks into a collector."""

    def __init__(self, stream: Iterator[Any], collector: StreamUsageCollector) -> None:
        object.__setattr__(self, "_stream", stream)
        object.__setattr__(self, "_collector", collector)

    def __iter__(self) -> UsageTeeSync:
        return self

    def __next__(self) -> Any:
        stream = object.__getattribute__(self, "_stream")
        collector = object.__getattribute__(self, "_collector")
        chunk = next(stream)
        collector.feed(chunk)
        return chunk

    def close(self) -> None:
        stream = object.__getattribute__(self, "_stream")
        close = getattr(stream, "close", None)
        if callable(close):
            close()

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_stream"), name)


class UsageTeeAsync:
    """Transparent async iterator proxy that tees chunks into a collector."""

    def __init__(self, stream: Any, collector: StreamUsageCollector) -> None:
        object.__setattr__(self, "_stream", stream)
        object.__setattr__(self, "_collector", collector)

    def __aiter__(self) -> UsageTeeAsync:
        return self

    async def __anext__(self) -> Any:
        stream = object.__getattribute__(self, "_stream")
        collector = object.__getattribute__(self, "_collector")
        chunk = await stream.__anext__()
        collector.feed(chunk)
        return chunk

    async def aclose(self) -> None:
        stream = object.__getattribute__(self, "_stream")
        close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_stream"), name)


# ---------------------------------------------------------------------------
# Usage / envelope helpers
# ---------------------------------------------------------------------------


def usage_to_jsonable(usage: Any) -> dict[str, Any] | None:
    """Convert a SDK usage model / namespace / mapping to a JSON-safe dict."""
    if usage is None:
        return None
    if isinstance(usage, BaseModel):
        return usage.model_dump(mode="json")
    if isinstance(usage, dict):
        return json.loads(json.dumps(usage, default=str))
    if isinstance(usage, SimpleNamespace):
        return json.loads(json.dumps(vars(usage), default=_json_default))
    dumped = getattr(usage, "model_dump", None)
    if callable(dumped):
        try:
            return dumped(mode="json")
        except TypeError:
            return dumped()
    normalized = normalize_usage(usage)
    return {
        "prompt_tokens": normalized["prompt_tokens"],
        "completion_tokens": normalized["completion_tokens"],
        "total_tokens": normalized["total_tokens"],
        **normalized["details"],
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return str(value)


def cached_raw_usage(cached: Any) -> Any:
    """Read the usage payload restored on a cache-hit model's ``_raw_response``."""
    raw = getattr(cached, "_raw_response", None)
    if raw is None:
        return None
    return getattr(raw, "usage", None)


def attach_completion_envelope(
    artifact: BaseModel, *, usage: Any, model: str | None, call_id: str
) -> None:
    """Attach a completion-shaped raw envelope so replay usage stays verifiable."""
    usage_dict = usage_to_jsonable(usage)
    envelope: dict[str, Any] = {
        "id": f"instructor-cache-{call_id}",
        "object": "chat.completion",
        "model": model or "instructor-cached",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": ""},
            }
        ],
    }
    if usage_dict is not None:
        envelope["usage"] = usage_dict
    try:
        object.__setattr__(artifact, "_raw_response", envelope)
    except Exception:  # pragma: no cover - models always allow the internal attr
        logger.debug("Could not attach cache raw envelope", exc_info=True)


# ---------------------------------------------------------------------------
# Completeness gate + artifact aggregation
# ---------------------------------------------------------------------------


def _dump_item(item: Any) -> Any:
    if isinstance(item, BaseModel):
        return item.model_dump(mode="json", by_alias=False)
    return item


def build_complete_stream_artifact(
    prepared_model: type[BaseModel],
    collected: list[Any],
    *,
    context: dict[str, Any] | None,
    strict: bool | None,
) -> tuple[BaseModel | None, bool]:
    """Validate the aggregated stream and return a cacheable DSL model.

    Returns ``(artifact, complete)``.  ``complete`` is False when the stream
    ended without a fully valid result (truncated JSON, missing required
    fields, ...); in that case nothing is cached.
    """
    from instructor.v2.dsl.iterable import IterableBase
    from instructor.v2.dsl.partial import PartialBase

    if not collected:
        return None, False

    try:
        if inspect.isclass(prepared_model) and issubclass(prepared_model, IterableBase):
            artifact = prepared_model.model_validate(
                {"tasks": [_dump_item(item) for item in collected]},
                context=context,
                strict=strict,
            )
            return artifact, True

        if inspect.isclass(prepared_model) and issubclass(prepared_model, PartialBase):
            original = getattr(prepared_model, "_original_model", prepared_model)
            last = collected[-1]
            # Complete snapshots were already validated against the original
            # model; incomplete ones are model_construct() instances with
            # None placeholders and fail this re-validation.
            validated = original.model_validate(last, context=context, strict=strict)
            artifact = prepared_model.model_validate(
                _dump_item(validated), context=context, strict=strict
            )
            return artifact, True

        last = collected[-1]
        if isinstance(last, BaseModel):
            return last, True
        return None, False
    except (ValidationError, TypeError, ValueError):
        logger.debug(
            "Streaming result failed the completeness gate; not caching",
            exc_info=True,
        )
        return None, False


# ---------------------------------------------------------------------------
# Terminal handling shared by sync/async wrappers
# ---------------------------------------------------------------------------

EventSink = Callable[[str, dict[str, Any]], None]
UsageEmitter = Callable[[Any], None]


def _safe_sink(
    event_sink: EventSink | None, event_type: str, payload: dict[str, Any]
) -> None:
    if event_sink is None:
        return
    try:
        event_sink(event_type, payload)
    except Exception:  # noqa: BLE001 - observability hooks must not break streaming
        logger.debug(
            "Observability event sink failed for %s", event_type, exc_info=True
        )


def _outcome_payload(settlement: CallSettlement, **extra: Any) -> dict[str, Any]:
    """Build the Hooks-bus payload from the settled CallOutcome when available."""
    payload = (
        settlement.outcome.to_dict()
        if settlement.outcome is not None
        else {"status": "unknown"}
    )
    payload.update(extra)
    return payload


def _finalize_success(
    *,
    done: dict[str, bool],
    collected: list[Any],
    settlement: CallSettlement,
    collector: StreamUsageCollector | None,
    cache: Any,
    key: str | None,
    prepared_model: type[BaseModel] | None,
    context: dict[str, Any] | None,
    strict: bool | None,
    ttl: int | None,
    usage_emitter: UsageEmitter | None,
    event_sink: EventSink | None,
) -> None:
    if done["terminal"]:
        return
    done["terminal"] = True

    usage_obj = collector.usage if collector is not None else None
    artifact: BaseModel | None = None
    complete = False
    if prepared_model is not None:
        artifact, complete = build_complete_stream_artifact(
            prepared_model, collected, context=context, strict=strict
        )

    stored = False
    store_error: BaseException | None = None
    if complete and artifact is not None and cache is not None and key is not None:
        attach_completion_envelope(
            artifact,
            usage=usage_obj,
            model=(collector.served_model if collector is not None else None)
            or settlement.model,
            call_id=settlement.call_id,
        )
        try:
            from instructor.v2.core.cache_response import store_cached_response

            store_cached_response(cache, key, artifact, ttl=ttl)
            stored = True
        except Exception as exc:  # noqa: BLE001 - reported, then preserved below
            store_error = exc
            if settlement.ledger is not None:
                settlement.ledger.record_cache_store_error(exc)
            _safe_sink(
                event_sink,
                "cache:store-error",
                {
                    "error_type": type(exc).__name__,
                    "key_fingerprint": settlement.fingerprint,
                },
            )
        else:
            if settlement.ledger is not None:
                settlement.ledger.record_cache_store(key=key, stored=True)
            _safe_sink(
                event_sink,
                "cache:store",
                {"key_fingerprint": settlement.fingerprint, "complete": True},
            )
    elif key is not None and cache is not None:
        _safe_sink(
            event_sink,
            "cache:store-skipped",
            {"key_fingerprint": settlement.fingerprint, "reason": "incomplete"},
        )

    record = settlement.settle(
        kind=SettlementKind.MISS,
        outcome=CallOutcomeStatus.SUCCESS,
        usage=usage_obj,
        complete=complete,
        model=collector.served_model if collector is not None else None,
    )
    if usage_emitter is not None and usage_obj is not None:
        try:
            usage_emitter(usage_obj)
        except Exception:  # noqa: BLE001 - user usage callback failures stay non-fatal here
            logger.debug("Streaming usage emitter failed", exc_info=True)

    settlement.record_outcome(
        CallOutcomeStatus.SUCCESS,
        cache_status="miss",
        usage=record,
    )
    _safe_sink(
        event_sink,
        "call:outcome",
        _outcome_payload(settlement, complete=complete, stored=stored),
    )

    if store_error is not None:
        # Preserve the historical behavior that cache write failures surface
        # to the caller rather than being silently swallowed.
        raise store_error


def _finalize_cancelled(
    *,
    done: dict[str, bool],
    settlement: CallSettlement,
    collector: StreamUsageCollector | None,
    event_sink: EventSink | None,
    error: BaseException | None = None,
) -> None:
    if done["terminal"]:
        return
    done["terminal"] = True
    usage_obj = collector.usage if collector is not None else None
    record = settlement.settle(
        kind=SettlementKind.CANCEL,
        outcome=CallOutcomeStatus.CANCELLED,
        usage=usage_obj,
        complete=False,
        model=collector.served_model if collector is not None else None,
    )
    settlement.record_outcome(
        CallOutcomeStatus.CANCELLED,
        cache_status="miss",
        error=error,
        usage=record,
    )
    _safe_sink(
        event_sink,
        "call:outcome",
        _outcome_payload(settlement, usage_tokens=record.total_tokens),
    )


def _finalize_failure(
    *,
    done: dict[str, bool],
    settlement: CallSettlement,
    collector: StreamUsageCollector | None,
    error: BaseException,
    event_sink: EventSink | None,
) -> None:
    if done["terminal"]:
        return
    done["terminal"] = True
    usage_obj = collector.usage if collector is not None else None
    record = settlement.settle(
        kind=SettlementKind.MISS,
        outcome=CallOutcomeStatus.FAILURE,
        usage=usage_obj,
        complete=False,
        model=collector.served_model if collector is not None else None,
    )
    settlement.record_outcome(
        CallOutcomeStatus.FAILURE,
        cache_status="miss",
        error=error,
        usage=record,
    )
    _safe_sink(
        event_sink,
        "call:outcome",
        _outcome_payload(settlement, error_type=type(error).__name__),
    )


def _close_sync_stream(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 - cleanup must not mask cancellation
            logger.debug("Error closing cached sync stream", exc_info=True)


async def _close_async_stream(stream: Any) -> None:
    close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
    if callable(close):
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception:  # noqa: BLE001
            logger.debug("Error closing cached async stream", exc_info=True)


# ---------------------------------------------------------------------------
# Cache-writing stream wrappers
# ---------------------------------------------------------------------------


def observe_cached_sync_stream(
    stream: Generator[Any, None, None] | Iterator[Any],
    *,
    cache: Any,
    key: str | None,
    prepared_model: type[BaseModel] | None,
    settlement: CallSettlement,
    collector: StreamUsageCollector | None = None,
    context: dict[str, Any] | None = None,
    strict: bool | None = None,
    ttl: int | None = None,
    usage_emitter: UsageEmitter | None = None,
    event_sink: EventSink | None = None,
) -> Generator[Any, None, None]:
    """Forward a sync stream and cache its complete terminal result once."""
    done = {"terminal": False}
    collected: list[Any] = []
    try:
        for item in stream:
            collected.append(item)
            yield item
    except GeneratorExit:
        _finalize_cancelled(
            done=done,
            settlement=settlement,
            collector=collector,
            event_sink=event_sink,
        )
        _close_sync_stream(stream)
        raise
    except BaseException as exc:  # noqa: BLE001 - terminal accounting then re-raise
        _finalize_failure(
            done=done,
            settlement=settlement,
            collector=collector,
            error=exc,
            event_sink=event_sink,
        )
        raise
    else:
        _finalize_success(
            done=done,
            collected=collected,
            settlement=settlement,
            collector=collector,
            cache=cache,
            key=key,
            prepared_model=prepared_model,
            context=context,
            strict=strict,
            ttl=ttl,
            usage_emitter=usage_emitter,
            event_sink=event_sink,
        )


async def observe_cached_async_stream(
    stream: AsyncGenerator[Any, None] | Any,
    *,
    cache: Any,
    key: str | None,
    prepared_model: type[BaseModel] | None,
    settlement: CallSettlement,
    collector: StreamUsageCollector | None = None,
    context: dict[str, Any] | None = None,
    strict: bool | None = None,
    ttl: int | None = None,
    usage_emitter: UsageEmitter | None = None,
    event_sink: EventSink | None = None,
) -> AsyncGenerator[Any, None]:
    """Forward an async stream and cache its complete terminal result once."""
    done = {"terminal": False}
    collected: list[Any] = []
    try:
        async for item in stream:
            collected.append(item)
            yield item
    except GeneratorExit:
        _finalize_cancelled(
            done=done,
            settlement=settlement,
            collector=collector,
            event_sink=event_sink,
        )
        await _close_async_stream(stream)
        raise
    except BaseException as exc:  # noqa: BLE001 - terminal accounting then re-raise
        if _is_cancellation(exc):
            _finalize_cancelled(
                done=done,
                settlement=settlement,
                collector=collector,
                event_sink=event_sink,
                error=exc,
            )
        else:
            _finalize_failure(
                done=done,
                settlement=settlement,
                collector=collector,
                error=exc,
                event_sink=event_sink,
            )
        raise
    else:
        _finalize_success(
            done=done,
            collected=collected,
            settlement=settlement,
            collector=collector,
            cache=cache,
            key=key,
            prepared_model=prepared_model,
            context=context,
            strict=strict,
            ttl=ttl,
            usage_emitter=usage_emitter,
            event_sink=event_sink,
        )


def _is_cancellation(exc: BaseException) -> bool:
    import asyncio

    return isinstance(exc, (asyncio.CancelledError, GeneratorExit))


# ---------------------------------------------------------------------------
# Cache replay streams
# ---------------------------------------------------------------------------


def replay_cached_sync_stream(
    cached: Any, *, settlement: CallSettlement
) -> Generator[Any, None, None]:
    """Replay a cached DSL result as the snapshot/item stream callers expect."""
    from instructor.v2.dsl.iterable import IterableBase
    from instructor.v2.dsl.partial import PartialBase

    try:
        if isinstance(cached, IterableBase):
            yield from cached.tasks
        elif isinstance(cached, PartialBase):
            yield cached
        elif isinstance(cached, BaseModel):
            yield cached
        else:
            yield cached
    finally:
        # The replay settlement is settled eagerly by the patch layer; this
        # guard keeps the per-call record exactly-once if the wrapper is ever
        # finalized through a different path.
        settlement.settle(
            kind=SettlementKind.REPLAY,
            outcome=CallOutcomeStatus.SUCCESS,
            usage=cached_raw_usage(cached),
            complete=True,
        )


async def replay_cached_async_stream(
    cached: Any, *, settlement: CallSettlement
) -> AsyncGenerator[Any, None]:
    """Async counterpart of :func:`replay_cached_sync_stream`."""
    from instructor.v2.dsl.iterable import IterableBase
    from instructor.v2.dsl.partial import PartialBase

    try:
        if isinstance(cached, IterableBase):
            for task in cached.tasks:
                yield task
        elif isinstance(cached, PartialBase):
            yield cached
        elif isinstance(cached, BaseModel):
            yield cached
        else:
            yield cached
    finally:
        settlement.settle(
            kind=SettlementKind.REPLAY,
            outcome=CallOutcomeStatus.SUCCESS,
            usage=cached_raw_usage(cached),
            complete=True,
        )
