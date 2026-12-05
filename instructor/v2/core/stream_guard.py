"""Attempt generations and a unique terminal state for one logical call.

A single :func:`instructor.v2.core.retry.retry_sync_v2` /
:func:`~instructor.v2.core.retry.retry_async_v2` invocation is one *logical
call*. Its tenacity loop may run several *attempts*, and each streaming
attempt owns a chunk pipeline that can outlive the decision to retry, cancel,
time out, or stop on a token budget.

:class:`AttemptGate` gives every attempt a monotonic **generation** and the
logical call a single compare-and-set **terminal state**. Stream wrappers
built by :func:`guarded_sync_stream` / :func:`guarded_async_stream` consult
the gate before delivering a fragment, so chunks from a superseded or
terminated generation are never handed to the caller or to accounting sinks.
Cleanup and cost settlement run exactly once per wrapped stream.

The gate is request-local: it is never shared between logical calls, so a
failure or cancellation cannot leave state that affects the next request.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
from collections.abc import AsyncGenerator, Generator, Iterator
from typing import Any, Callable, TypeVar

T = TypeVar("T")

#: Terminal reason: the consumer closed/cancelled the stream.
TERMINAL_CANCELLED = "cancelled"
#: Terminal reason: the stream was fully consumed.
TERMINAL_COMPLETED = "completed"
#: Terminal reason: the retry deadline (``timeout`` / ``stop_after_delay``) fired.
TERMINAL_TIMEOUT = "timeout"
#: Terminal reason: the cumulative token budget was exhausted.
TERMINAL_BUDGET = "budget_exhausted"
#: Terminal reason: retries were exhausted or a non-retryable error escaped.
TERMINAL_FAILED = "failed"
#: Terminal reason: the provider reported truncated output.
TERMINAL_INCOMPLETE = "incomplete"

#: Sentinel yielded by armed wrappers and consumed by the retry loop so the
#: generator's ``finally`` block is live before the caller can close it.
ARM_SENTINEL: Any = None


class AttemptGate:
    """Generation counter plus a unique terminal state for one logical call.

    The lock keeps the counter/CAS atomic for sync callers that drive streams
    from worker threads (for example an SSE reader thread). Async callers run
    single-threaded but the same primitives are harmless there.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._generation = 0
        self._terminal = False
        self._reason: str | None = None
        self._error: BaseException | None = None
        self._settled: set[int] = set()

    @property
    def generation(self) -> int:
        """The generation of the most recently started attempt (0 before any)."""
        with self._lock:
            return self._generation

    @property
    def is_terminal(self) -> bool:
        with self._lock:
            return self._terminal

    @property
    def terminal_reason(self) -> str | None:
        with self._lock:
            return self._reason

    @property
    def terminal_error(self) -> BaseException | None:
        with self._lock:
            return self._error

    def next_generation(self) -> int:
        """Start a new attempt and return its generation id (1-based)."""
        with self._lock:
            self._generation += 1
            return self._generation

    def is_live(self, generation: int) -> bool:
        """Return whether ``generation`` is the current, non-terminal attempt."""
        with self._lock:
            return not self._terminal and generation == self._generation

    def is_current(self, generation: int) -> bool:
        """Alias for :meth:`is_live` used by stream wrappers."""
        return self.is_live(generation)

    def terminate(
        self,
        reason: str,
        *,
        error: BaseException | None = None,
    ) -> bool:
        """Transition the logical call to its unique terminal state.

        Returns ``True`` for the winning transition and ``False`` when the
        call was already terminal (duplicate cancellation / close / budget
        notification). The first reason wins, so a cancellation is not
        overwritten by a later cleanup notification.
        """
        with self._lock:
            if self._terminal:
                return False
            self._terminal = True
            self._reason = reason
            self._error = error
            return True

    def settle_once(self, generation: int) -> bool:
        """Mark one attempt's cost settled.

        Returns ``True`` only the first time a given generation settles,
        making per-attempt accounting idempotent under duplicate callbacks.
        """
        with self._lock:
            if generation in self._settled:
                return False
            self._settled.add(generation)
            return True


# Backwards-friendly descriptive aliases for the coordinator concept.
CallGeneration = AttemptGate
GenerationGuard = AttemptGate
StreamGenerationGate = AttemptGate


def close_stream_sync(stream: Any) -> None:
    """Close a synchronous stream/generator exactly as its protocol allows."""
    close = getattr(stream, "close", None)
    if callable(close):
        close()


async def close_stream_async(stream: Any) -> None:
    """Close an async stream/generator, awaiting an awaitable close hook."""
    aclose = getattr(stream, "aclose", None)
    close = aclose if callable(aclose) else getattr(stream, "close", None)
    if not callable(close):
        return
    result = close()
    if inspect.isawaitable(result):
        await result


def guarded_replay_first(
    gate: AttemptGate,
    generation: int,
    first: T,
    stream: Generator[T, None, None] | Iterator[T] | Any,
    *,
    on_settle: Callable[[], None] | None = None,
) -> Generator[Any, None, T]:
    """Replay a primed first fragment through a generation-guarded stream.

    This is the sync Partial path's wrapper. The retry loop consumes the
    leading :data:`ARM_SENTINEL` with one ``next()`` so the generator is
    armed: a later ``close()`` before the caller's first real read still runs
    the cleanup chain and releases the provider stream.

    Late fragments from ``stream`` are dropped once the gate leaves the
    generation (cancel/terminal/supersede). Settlement and inner-stream close
    happen exactly once.
    """
    settled = False
    cleanup_done = False
    cancelled = False
    failed = False

    def _settle() -> None:
        nonlocal settled
        if settled:
            return
        settled = True
        gate.settle_once(generation)
        if on_settle is not None:
            on_settle()

    def _close_inner() -> None:
        nonlocal cleanup_done
        if cleanup_done:
            return
        cleanup_done = True
        close_stream_sync(stream)

    try:
        # Arming point: consumed by the retry loop before the stream is handed
        # to the caller. Parking here makes the finally block reachable by
        # close() even if the caller never reads a fragment.
        yield ARM_SENTINEL

        if not gate.is_live(generation):
            return

        yield first

        while True:
            try:
                item = next(stream)
            except StopIteration:
                break
            if not gate.is_live(generation):
                # The logical call moved on (cancel/timeout/budget/retry
                # supersession). Stop pulling; the finally block closes the
                # attempt pipeline and rejects any further late data.
                break
            yield item
    except GeneratorExit:
        cancelled = True
        gate.terminate(TERMINAL_CANCELLED)
        raise
    except Exception:
        failed = True
        gate.terminate(TERMINAL_FAILED)
        raise
    finally:
        _settle()
        _close_inner()
        gate.terminate(
            TERMINAL_CANCELLED
            if cancelled
            else TERMINAL_FAILED
            if failed
            else TERMINAL_COMPLETED
        )


def guarded_sync_stream(
    gate: AttemptGate,
    generation: int,
    stream: Generator[T, None, None] | Iterator[T] | Any,
    *,
    on_settle: Callable[[], None] | None = None,
) -> Generator[T, None, None]:
    """Guard a synchronous streaming generator against stale generations.

    Unlike :func:`guarded_replay_first` this does not replay a primed item;
    it forwards the inner stream's fragments directly. The wrapper is a real
    :class:`collections.abc.Generator` so existing ``isinstance(result,
    Generator)`` contracts hold.
    """
    settled = False
    cleanup_done = False
    cancelled = False
    failed = False

    def _settle() -> None:
        nonlocal settled
        if settled:
            return
        settled = True
        gate.settle_once(generation)
        if on_settle is not None:
            on_settle()

    def _close_inner() -> None:
        nonlocal cleanup_done
        if cleanup_done:
            return
        cleanup_done = True
        close_stream_sync(stream)

    try:
        while True:
            try:
                item = next(stream)
            except StopIteration:
                break
            if not gate.is_live(generation):
                break
            yield item
    except GeneratorExit:
        cancelled = True
        gate.terminate(TERMINAL_CANCELLED)
        raise
    except Exception:
        failed = True
        gate.terminate(TERMINAL_FAILED)
        raise
    finally:
        _settle()
        _close_inner()
        gate.terminate(
            TERMINAL_CANCELLED
            if cancelled
            else TERMINAL_FAILED
            if failed
            else TERMINAL_COMPLETED
        )


async def guarded_async_stream(
    gate: AttemptGate,
    generation: int,
    stream: AsyncGenerator[T, None] | Any,
    *,
    on_settle: Callable[[], Any] | None = None,
) -> AsyncGenerator[T, None]:
    """Async counterpart of :func:`guarded_sync_stream`.

    Cancellation of the consuming task (``CancelledError``) or an explicit
    ``aclose()`` marks the logical call cancelled and closes the inner async
    pipeline exactly once. Fragments from a stale generation are suppressed.
    """
    settled = False
    cleanup_done = False
    cancelled = False
    failed = False

    async def _settle() -> None:
        nonlocal settled
        if settled:
            return
        settled = True
        gate.settle_once(generation)
        if on_settle is not None:
            result = on_settle()
            if inspect.isawaitable(result):
                await result

    async def _close_inner() -> None:
        nonlocal cleanup_done
        if cleanup_done:
            return
        cleanup_done = True
        await close_stream_async(stream)

    try:
        async for item in stream:
            if not gate.is_live(generation):
                break
            yield item
    except (asyncio.CancelledError, GeneratorExit):
        # Task cancellation delivers CancelledError; an explicit aclose()
        # delivers GeneratorExit. Both are consumer-side termination.
        cancelled = True
        gate.terminate(TERMINAL_CANCELLED)
        raise
    except Exception:
        failed = True
        gate.terminate(TERMINAL_FAILED)
        raise
    finally:
        await _settle()
        await _close_inner()
        gate.terminate(
            TERMINAL_CANCELLED
            if cancelled
            else TERMINAL_FAILED
            if failed
            else TERMINAL_COMPLETED
        )
