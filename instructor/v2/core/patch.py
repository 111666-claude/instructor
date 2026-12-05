"""v2 patch mechanism using hierarchical registry.

Simplified patching logic that uses the v2 mode registry for handler dispatch.
"""

from __future__ import annotations

import asyncio
import logging
import warnings
from uuid import uuid4

from instructor.v2.validation.async_validators import reject_async_validators
from collections.abc import Awaitable, Generator
from functools import wraps
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast, get_args, overload

from pydantic import BaseModel
from pydantic_core import PydanticUndefined, PydanticUndefinedType

from instructor.v2.core.budget import _validate_token_budget
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.hooks import Hooks
from instructor.v2.core.templating import handle_templating
from instructor.v2.core.utils import is_async
from instructor.v2.core.exceptions import RegistryValidationMixin
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.messages import isolate_retry_kwargs
from instructor.v2.core.response_model import prepare_response_model
from instructor.v2.core.retry import retry_async_v2, retry_sync_v2

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from openai import AsyncOpenAI, OpenAI
    from tenacity import AsyncRetrying, Retrying

logger = logging.getLogger("instructor.v2")


def _apply_openai_model_defaults(
    provider: Provider, mode: Mode, kwargs: dict[str, Any]
) -> None:
    if (
        provider is Provider.OPENAI
        and mode is not Mode.RESPONSES_TOOLS
        and kwargs.get("model") == "gpt-6-luna"
        and (kwargs.get("tools") or "temperature" in kwargs or "top_p" in kwargs)
    ):
        # Chat Completions requires no reasoning for function calling and
        # sampling options on Luna. Preserve an explicit caller setting.
        kwargs.setdefault("reasoning_effort", "none")


def _store_cached_result(
    cache: Any, key: str, result: Any, requested_model: Any, ttl: int | None
) -> bool:
    """Store a non-streaming result. Return True when a cache entry was written."""
    if isinstance(result, BaseModel):
        from instructor.v2.core.cache_response import store_cached_response

        try:
            store_cached_response(cache, key, result, ttl=ttl)
        except ModuleNotFoundError:
            return False
        return True

    name = getattr(requested_model, "__name__", type(requested_model).__name__)
    args = get_args(requested_model)
    if args and all(isinstance(arg, type) for arg in args):
        name += "[" + ", ".join(arg.__name__ for arg in args) + "]"
    logger.warning(
        "Caching is not supported for this response model: %s returned a %s. "
        "The next request will call the provider again.",
        name,
        type(result).__name__,
    )
    return False


def _pop_observability(kwargs: dict[str, Any]) -> Any:
    """Pop the optional caller-owned accounting sink (never sent to the SDK)."""
    observer = kwargs.pop("usage_ledger", None)
    alias = kwargs.pop("cache_observer", None)
    if observer is None:
        observer = alias
    elif alias is not None and alias is not observer:
        raise ValueError(
            "usage_ledger and cache_observer are aliases; pass at most one"
        )
    if observer is not None and not hasattr(observer, "settle_usage"):
        raise TypeError(
            "usage_ledger/cache_observer must be a CacheObserver (UsageLedger) instance"
        )
    return observer


def _emit_observability(hooks: Hooks | None, event_type: str, payload: Any) -> None:
    """Forward an observability event to the per-call/combined hook bus."""
    if hooks is None:
        return
    try:
        hooks.emit_observability(event_type, payload)
    except Exception:  # noqa: BLE001 - observability must never change call semantics
        logger.debug("Failed to emit observability hook %s", event_type, exc_info=True)


def _emit_cache_hit_events(
    hooks: Hooks | None, settlement: Any, record: Any, *, is_stream: bool
) -> None:
    """Emit cache:hit plus the terminal call:outcome for a served cache entry."""
    _emit_observability(
        hooks,
        "cache:hit",
        {
            "key_fingerprint": settlement.fingerprint,
            "stream": is_stream,
            "usage": record.to_dict(),
        },
    )
    outcome = settlement.outcome
    _emit_observability(
        hooks,
        "call:outcome",
        outcome.to_dict()
        if outcome is not None
        else {"status": "success", "cache_status": "hit"},
    )


def _observability_sink(hooks: Hooks | None) -> Any:
    if hooks is None:
        return None

    def sink(event_type: str, payload: dict[str, Any]) -> None:
        _emit_observability(hooks, event_type, payload)

    return sink


def _stream_usage_emitter(hooks: Hooks | None) -> Any:
    """Re-emit captured streaming usage through the legacy usage callback."""
    if hooks is None:
        return None

    def emit(usage: Any) -> None:
        from instructor.v2.core.usage import _usage_snapshot

        hooks.emit_completion_usage(_usage_snapshot(usage))

    return emit


def _settle_completed_model(
    settlement: Any, response: Any, *, cache_status: str
) -> Any:
    """Settle one successful non-streaming call from its accumulated usage."""
    total_usage = getattr(response, "_total_usage", None)
    if total_usage is None:
        raw_response = getattr(response, "_raw_response", None)
        total_usage = getattr(raw_response, "usage", None)
    record = settlement.settle(
        kind="miss",
        outcome="success",
        usage=total_usage,
        complete=total_usage is not None,
    )
    settlement.record_outcome("success", cache_status=cache_status, usage=record)
    return record


def _settle_failed_call(
    settlement: Any, error: BaseException, *, cache_status: str
) -> None:
    """Settle a call that raised out of the retry loop exactly once."""
    usage = getattr(error, "total_usage", None)
    if usage is None:
        last_completion = getattr(error, "last_completion", None)
        usage = getattr(last_completion, "usage", None)
    # The retry layer wraps provider/parse failures in InstructorRetryException;
    # report the root cause type/message in the observable outcome while the
    # original wrapper keeps propagating unchanged.
    outcome_error: BaseException = error
    if type(error).__name__ == "InstructorRetryException":
        root_cause = getattr(error, "__cause__", None) or getattr(
            error, "__context__", None
        )
        if isinstance(root_cause, BaseException):
            outcome_error = root_cause
    record = settlement.settle(
        kind="miss",
        outcome="failure",
        usage=usage,
        complete=False,
    )
    settlement.record_outcome(
        "failure", cache_status=cache_status, error=outcome_error, usage=record
    )


def _is_stream_iterator(response: Any) -> bool:
    return isinstance(response, Generator) or hasattr(response, "__next__")


def _is_async_stream_iterator(response: Any) -> bool:
    return hasattr(response, "__anext__") and hasattr(response, "__aiter__")


T_Model = TypeVar("T_Model", bound=BaseModel)
T_Retval = TypeVar("T_Retval")


class InstructorChatCompletionCreate(Protocol):
    def __call__(
        self,
        response_model: type[T_Model] | None = None,
        context: dict[str, Any] | None = None,
        max_retries: int | Retrying = 1,
        *args: Any,
        **kwargs: Any,
    ) -> T_Model: ...


class AsyncInstructorChatCompletionCreate(Protocol):
    async def __call__(
        self,
        response_model: type[T_Model] | None = None,
        context: dict[str, Any] | None = None,
        max_retries: int | AsyncRetrying = 1,
        *args: Any,
        **kwargs: Any,
    ) -> T_Model: ...


@overload
def patch_v2(
    func: Callable[..., Awaitable[Any]],
    provider: Provider,
    mode: Mode,
    default_model: str | None = None,
) -> Callable[..., Awaitable[T_Model]]: ...


@overload
def patch_v2(
    func: Callable[..., Any],
    provider: Provider,
    mode: Mode,
    default_model: str | None = None,
) -> Callable[..., T_Model]: ...


def patch_v2(
    func: Callable[..., Any],
    provider: Provider,
    mode: Mode,
    default_model: str | None = None,
) -> Callable[..., Any]:
    """Patch a function to use v2 registry for structured outputs.

    Args:
        func: Function to patch (e.g., client.messages.create)
        provider: Provider enum value
        mode: Mode enum value
        default_model: Default model to inject if not provided in request

    Returns:
        Patched function that supports response_model parameter

    Raises:
        RegistryError: If mode is not registered for provider
    """
    logger.debug(f"Patching with v2 registry: {provider=}, {mode=}, {default_model=}")

    # Validate mode registration
    RegistryValidationMixin.validate_mode_registration(provider, mode)

    func_is_async = is_async(func)

    factory = _create_async_wrapper if func_is_async else _create_sync_wrapper
    create = factory(func, provider, mode, default_model)
    cast(Any, create)._instructor_patched_create = True
    return create


@overload
def patch(
    client: OpenAI,
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
) -> OpenAI: ...


@overload
def patch(
    client: AsyncOpenAI,
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
) -> AsyncOpenAI: ...


@overload
def patch(
    *,
    create: Callable[..., Awaitable[Any]],
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
) -> AsyncInstructorChatCompletionCreate: ...


@overload
def patch(
    *,
    create: Callable[..., T_Retval],
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
) -> InstructorChatCompletionCreate: ...


def patch(
    client: OpenAI | AsyncOpenAI | None = None,
    create: Callable[..., Any] | None = None,
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
) -> (
    OpenAI
    | AsyncOpenAI
    | InstructorChatCompletionCreate
    | AsyncInstructorChatCompletionCreate
):
    """Patch chat-completion create methods with v2 registry handlers."""

    logger.debug(f"Patching `client.chat.completions.create` with {mode=}")

    if create is not None:
        func = create
    elif client is not None:
        func = client.chat.completions.create
    else:
        raise ValueError("Either client or create must be provided")

    new_create = patch_v2(func=func, provider=provider, mode=mode)

    if client is not None:
        cast(Any, client.chat.completions).create = new_create
        return client
    return new_create


def apatch(
    client: AsyncOpenAI,
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
) -> AsyncOpenAI:
    """Deprecated alias for :func:`patch`."""
    warnings.warn(
        "apatch is deprecated, use patch instead",
        DeprecationWarning,
        stacklevel=2,
    )
    return patch(client, mode=mode, provider=provider)


def _create_sync_wrapper(
    func: Callable[..., Any],
    provider: Provider,
    mode: Mode,
    default_model: str | None = None,
) -> Callable[..., T_Model]:
    """Create synchronous wrapper for patched function."""
    cache_scope = uuid4().hex

    @wraps(func)
    def new_create_sync(
        response_model: type[T_Model] | None = None,
        context: dict[str, Any] | None = None,
        max_retries: int | Retrying = 1,
        strict: bool | PydanticUndefinedType = PydanticUndefined,
        hooks: Hooks | None = None,
        token_budget: int | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> T_Model:
        """Patched synchronous create function."""
        _validate_token_budget(
            token_budget,
            response_model=response_model,
            kwargs=kwargs,
        )
        autodetect_images = bool(kwargs.get("autodetect_images", False))
        cache = kwargs.pop("cache", None)
        cache_namespace = kwargs.pop("cache_namespace", cache_scope)
        if not isinstance(cache_namespace, str) or not cache_namespace:
            raise ValueError("cache_namespace must be a non-empty string")
        cache_ttl_raw = kwargs.pop("cache_ttl", None)
        cache_ttl = cache_ttl_raw if isinstance(cache_ttl_raw, int) else None
        observer = _pop_observability(kwargs)

        # Inject default model if not provided and available
        if default_model is not None and "model" not in kwargs:
            kwargs["model"] = default_model

        # Get handlers from registry
        handlers = mode_registry.get_handlers(provider, mode)
        if (
            isinstance(strict, bool)
            and response_model is not None
            and handlers.supports_schema_strict
        ):
            kwargs["strict"] = strict
        if not isinstance(strict, bool):
            strict = True

        requested_model = response_model
        if response_model is not None and mode not in Mode.parallel_modes():
            response_model = prepare_response_model(response_model)
        else:
            reject_async_validators(response_model)

        # Prepare request kwargs using registry handler
        prepared_model, new_kwargs = handlers.request_handler(
            response_model=response_model, kwargs=kwargs
        )
        if mode not in Mode.parallel_modes():
            response_model = prepared_model
        _apply_openai_model_defaults(provider, mode, new_kwargs)
        new_kwargs.pop("autodetect_images", None)
        if handlers.message_converter and "messages" in new_kwargs:
            new_kwargs["messages"] = handlers.message_converter(
                new_kwargs["messages"],
                autodetect_images=autodetect_images,
            )

        # Handle templating
        new_kwargs = handle_templating(
            new_kwargs,
            mode=mode,
            provider=provider,
            context=context,
        )

        # Compute identity once, before retries can mutate the prepared request.
        key = None
        settlement: Any = None
        collector: Any = None
        is_stream = bool(new_kwargs.get("stream", False))

        if (cache is not None and response_model is not None) or observer is not None:
            from instructor.cache import (
                BaseCache,
                CallSettlement,
                StreamUsageCollector,
                cached_raw_usage,
                client_cache_identity,
                make_request_cache_key,
                observe_cached_sync_stream,
                replay_cached_sync_stream,
            )
            from instructor.v2.core.cache_response import load_cached_response

            cache_usable = isinstance(cache, BaseCache)
            if cache_usable and response_model is not None:
                key = make_request_cache_key(
                    client_identity=client_cache_identity(func),
                    request=new_kwargs,
                    args=args,
                    response_model=response_model,
                    provider=provider.value,
                    mode=str(mode.value),
                    namespace=cache_namespace,
                    context=context,
                    strict=strict,
                )
            settlement = CallSettlement(
                uuid4().hex,
                ledger=observer,
                key=key,
                provider=provider.value,
                mode=str(mode.value),
                model=new_kwargs.get("model"),
                attempts=max_retries if isinstance(max_retries, int) else 1,
            )

            if key is not None:
                cached = load_cached_response(
                    cache, key, response_model, context=context, strict=strict
                )
                if cached is not None:
                    if observer is not None:
                        observer.record_cache_hit(
                            key=key, fingerprint=settlement.fingerprint
                        )
                    if is_stream:
                        record = settlement.settle(
                            kind="replay",
                            outcome="success",
                            usage=cached_raw_usage(cached),
                            complete=True,
                        )
                        settlement.record_outcome(
                            "success", cache_status="hit", usage=record
                        )
                        _emit_cache_hit_events(
                            hooks, settlement, record, is_stream=True
                        )
                        return replay_cached_sync_stream(cached, settlement=settlement)  # type: ignore[return-value]

                    record = settlement.settle(
                        kind="hit",
                        outcome="success",
                        usage=cached_raw_usage(cached),
                        complete=True,
                    )
                    settlement.record_outcome(
                        "success", cache_status="hit", usage=record
                    )
                    _emit_cache_hit_events(hooks, settlement, record, is_stream=False)
                    return cached  # type: ignore[return-value]

            if key is not None and observer is not None:
                observer.record_cache_miss(key=key, fingerprint=settlement.fingerprint)

            if is_stream and (key is not None or observer is not None):
                collector = StreamUsageCollector()

        # Use v2 retry logic with registry handlers. Pass an isolated copy of the
        # messages list so reask-handler mutations cannot leak into caller state.
        try:
            response = retry_sync_v2(
                func=func,
                response_model=response_model,
                provider=provider,
                mode=mode,
                context=context,
                max_retries=max_retries,
                args=args,
                kwargs=isolate_retry_kwargs(new_kwargs),
                strict=strict,
                hooks=hooks,
                token_budget=token_budget,
                usage_collector=collector,
            )
        except Exception as exc:
            if settlement is not None:
                _settle_failed_call(
                    settlement,
                    exc,
                    cache_status="miss" if key is not None else "none",
                )
                outcome = settlement.outcome
                _emit_observability(
                    hooks,
                    "call:outcome",
                    outcome.to_dict() if outcome is not None else {"status": "failure"},
                )
            raise

        if is_stream and settlement is not None and _is_stream_iterator(response):
            response = observe_cached_sync_stream(
                response,
                cache=cache if key is not None else None,
                key=key,
                prepared_model=response_model,
                settlement=settlement,
                collector=collector,
                context=context,
                strict=strict,
                ttl=cache_ttl,
                usage_emitter=_stream_usage_emitter(hooks),
                event_sink=_observability_sink(hooks),
            )
            return response  # type: ignore[return-value]

        if settlement is not None:
            record = _settle_completed_model(
                settlement,
                response,
                cache_status="miss" if key is not None else "none",
            )
            _emit_observability(
                hooks,
                "call:outcome",
                settlement.outcome.to_dict()
                if settlement.outcome
                else {
                    "status": "success",
                    "usage": record.to_dict(),
                },
            )

        if key is not None:
            try:
                stored = _store_cached_result(
                    cache, key, response, requested_model, cache_ttl
                )
            except Exception as store_exc:
                if settlement is not None and settlement.ledger is not None:
                    settlement.ledger.record_cache_store_error(store_exc)
                _emit_observability(
                    hooks,
                    "cache:store-error",
                    {
                        "error_type": type(store_exc).__name__,
                        "key_fingerprint": (
                            settlement.fingerprint if settlement is not None else None
                        ),
                    },
                )
                raise
            if stored and settlement is not None and settlement.ledger is not None:
                settlement.ledger.record_cache_store(
                    key=key, fingerprint=settlement.fingerprint
                )
                _emit_observability(
                    hooks,
                    "cache:store",
                    {
                        "key_fingerprint": settlement.fingerprint,
                        "complete": True,
                    },
                )

        return response  # type: ignore[return-value]

    return new_create_sync  # type: ignore[return-value]


def _create_async_wrapper(
    func: Callable[..., Awaitable[Any]],
    provider: Provider,
    mode: Mode,
    default_model: str | None = None,
) -> Callable[..., Awaitable[T_Model]]:
    """Create asynchronous wrapper for patched function."""
    cache_scope = uuid4().hex

    @wraps(func)
    async def new_create_async(
        response_model: type[T_Model] | None = None,
        context: dict[str, Any] | None = None,
        max_retries: int | AsyncRetrying = 1,
        strict: bool | PydanticUndefinedType = PydanticUndefined,
        hooks: Hooks | None = None,
        token_budget: int | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> T_Model:
        """Patched asynchronous create function."""
        _validate_token_budget(
            token_budget,
            response_model=response_model,
            kwargs=kwargs,
        )
        autodetect_images = bool(kwargs.get("autodetect_images", False))
        cache = kwargs.pop("cache", None)
        cache_namespace = kwargs.pop("cache_namespace", cache_scope)
        if not isinstance(cache_namespace, str) or not cache_namespace:
            raise ValueError("cache_namespace must be a non-empty string")
        cache_ttl_raw = kwargs.pop("cache_ttl", None)
        cache_ttl = cache_ttl_raw if isinstance(cache_ttl_raw, int) else None
        observer = _pop_observability(kwargs)

        # Inject default model if not provided and available
        if default_model is not None and "model" not in kwargs:
            kwargs["model"] = default_model

        # Get handlers from registry
        handlers = mode_registry.get_handlers(provider, mode)
        if (
            isinstance(strict, bool)
            and response_model is not None
            and handlers.supports_schema_strict
        ):
            kwargs["strict"] = strict
        if not isinstance(strict, bool):
            strict = True

        requested_model = response_model
        if response_model is not None and mode not in Mode.parallel_modes():
            response_model = prepare_response_model(response_model)
        else:
            reject_async_validators(response_model)

        # Prepare request kwargs using registry handler
        prepared_model, new_kwargs = handlers.request_handler(
            response_model=response_model, kwargs=kwargs
        )
        if mode not in Mode.parallel_modes():
            response_model = prepared_model
        _apply_openai_model_defaults(provider, mode, new_kwargs)
        new_kwargs.pop("autodetect_images", None)
        if handlers.message_converter and "messages" in new_kwargs:
            new_kwargs["messages"] = handlers.message_converter(
                new_kwargs["messages"],
                autodetect_images=autodetect_images,
            )

        # Handle templating
        new_kwargs = handle_templating(
            new_kwargs,
            mode=mode,
            provider=provider,
            context=context,
        )

        # Compute identity once, before retries can mutate the prepared request.
        key = None
        settlement: Any = None
        collector: Any = None
        is_stream = bool(new_kwargs.get("stream", False))

        if (cache is not None and response_model is not None) or observer is not None:
            from instructor.cache import (
                BaseCache,
                CallSettlement,
                StreamUsageCollector,
                cached_raw_usage,
                client_cache_identity,
                make_request_cache_key,
                observe_cached_async_stream,
                replay_cached_async_stream,
            )
            from instructor.v2.core.cache_response import load_cached_response

            cache_usable = isinstance(cache, BaseCache)
            if cache_usable and response_model is not None:
                key = make_request_cache_key(
                    client_identity=client_cache_identity(func),
                    request=new_kwargs,
                    args=args,
                    response_model=response_model,
                    provider=provider.value,
                    mode=str(mode.value),
                    namespace=cache_namespace,
                    context=context,
                    strict=strict,
                )
            settlement = CallSettlement(
                uuid4().hex,
                ledger=observer,
                key=key,
                provider=provider.value,
                mode=str(mode.value),
                model=new_kwargs.get("model"),
                attempts=max_retries if isinstance(max_retries, int) else 1,
            )

            if key is not None:
                cached = load_cached_response(
                    cache, key, response_model, context=context, strict=strict
                )
                if cached is not None:
                    if observer is not None:
                        observer.record_cache_hit(
                            key=key, fingerprint=settlement.fingerprint
                        )
                    if is_stream:
                        record = settlement.settle(
                            kind="replay",
                            outcome="success",
                            usage=cached_raw_usage(cached),
                            complete=True,
                        )
                        settlement.record_outcome(
                            "success", cache_status="hit", usage=record
                        )
                        _emit_cache_hit_events(
                            hooks, settlement, record, is_stream=True
                        )
                        return replay_cached_async_stream(cached, settlement=settlement)  # type: ignore[return-value]

                    record = settlement.settle(
                        kind="hit",
                        outcome="success",
                        usage=cached_raw_usage(cached),
                        complete=True,
                    )
                    settlement.record_outcome(
                        "success", cache_status="hit", usage=record
                    )
                    _emit_cache_hit_events(hooks, settlement, record, is_stream=False)
                    return cached  # type: ignore[return-value]

            if key is not None and observer is not None:
                observer.record_cache_miss(key=key, fingerprint=settlement.fingerprint)

            if is_stream and (key is not None or observer is not None):
                collector = StreamUsageCollector()

        # Use v2 retry logic with registry handlers. Pass an isolated copy of the
        # messages list so reask-handler mutations cannot leak into caller state.
        try:
            response = await retry_async_v2(
                func=func,
                response_model=response_model,
                provider=provider,
                mode=mode,
                context=context,
                max_retries=max_retries,
                args=args,
                kwargs=isolate_retry_kwargs(new_kwargs),
                strict=strict,
                hooks=hooks,
                token_budget=token_budget,
                usage_collector=collector,
            )
        except asyncio.CancelledError:
            if settlement is not None:
                record = settlement.settle(
                    kind="cancel",
                    outcome="cancelled",
                    usage=collector.usage if collector is not None else None,
                    complete=False,
                )
                settlement.record_outcome(
                    "cancelled", cache_status="miss", usage=record
                )
                _emit_observability(
                    hooks,
                    "call:outcome",
                    settlement.outcome.to_dict()
                    if settlement.outcome
                    else {"status": "cancelled"},
                )
            raise
        except Exception as exc:
            if settlement is not None:
                _settle_failed_call(
                    settlement,
                    exc,
                    cache_status="miss" if key is not None else "none",
                )
                outcome = settlement.outcome
                _emit_observability(
                    hooks,
                    "call:outcome",
                    outcome.to_dict() if outcome is not None else {"status": "failure"},
                )
            raise

        if is_stream and settlement is not None and _is_async_stream_iterator(response):
            response = observe_cached_async_stream(
                response,
                cache=cache if key is not None else None,
                key=key,
                prepared_model=response_model,
                settlement=settlement,
                collector=collector,
                context=context,
                strict=strict,
                ttl=cache_ttl,
                usage_emitter=_stream_usage_emitter(hooks),
                event_sink=_observability_sink(hooks),
            )
            return response  # type: ignore[return-value]

        if settlement is not None:
            record = _settle_completed_model(
                settlement,
                response,
                cache_status="miss" if key is not None else "none",
            )
            _emit_observability(
                hooks,
                "call:outcome",
                settlement.outcome.to_dict()
                if settlement.outcome
                else {
                    "status": "success",
                    "usage": record.to_dict(),
                },
            )

        if key is not None:
            try:
                stored = _store_cached_result(
                    cache, key, response, requested_model, cache_ttl
                )
            except Exception as store_exc:
                if settlement is not None and settlement.ledger is not None:
                    settlement.ledger.record_cache_store_error(store_exc)
                _emit_observability(
                    hooks,
                    "cache:store-error",
                    {
                        "error_type": type(store_exc).__name__,
                        "key_fingerprint": (
                            settlement.fingerprint if settlement is not None else None
                        ),
                    },
                )
                raise
            if stored and settlement is not None and settlement.ledger is not None:
                settlement.ledger.record_cache_store(
                    key=key, fingerprint=settlement.fingerprint
                )
                _emit_observability(
                    hooks,
                    "cache:store",
                    {
                        "key_fingerprint": settlement.fingerprint,
                        "complete": True,
                    },
                )

        return response  # type: ignore[return-value]

    return new_create_async  # type: ignore[return-value]
