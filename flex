# retry_breaker.py
from __future__ import annotations

import asyncio
import functools
import inspect
import random
import time
from dataclasses import dataclass
from typing import (
    Any,
    Awaitable,
    Callable,
    Iterable,
    Optional,
    Type,
    TypeVar,
    ParamSpec,
    overload,
)

P = ParamSpec("P")
T = TypeVar("T")

# ---------------------------
# Backoff strategies
# ---------------------------

def decorrelated_jitter_backoff(
    base: float = 0.1,  # initial backoff (seconds)
    cap: float = 10.0,  # max backoff (seconds)
    factor: float = 3.0,
) -> Iterable[float]:
    """
    Decorrelated jitter backoff (per AWS architecture blog).
    next = min(cap, random.uniform(base, prev * factor))
    """
    sleep = base
    while True:
        next_sleep = min(cap, random.uniform(base, sleep * factor))
        yield next_sleep
        sleep = next_sleep


def fixed_backoff(delay: float) -> Iterable[float]:
    while True:
        yield delay


# ---------------------------
# Circuit breaker state
# ---------------------------

@dataclass
class BreakerState:
    failures: int = 0
    opened_at: float = 0.0
    half_open_try: bool = False

    def is_open(self, now: float, reset_timeout: float) -> bool:
        if self.failures == 0:
            return False
        if now - self.opened_at < reset_timeout:
            return True
        # After timeout, allow a single trial (half-open)
        if not self.half_open_try:
            self.half_open_try = True
            return False
        return False


# ---------------------------
# Retry/CircuitBreaker config
# ---------------------------

@dataclass(frozen=True)
class RetryConfig:
    attempts: int = 5
    deadline: Optional[float] = None  # absolute seconds from now via time.monotonic()
    retry_on: tuple[Type[BaseException], ...] = (Exception,)  # which exceptions to retry
    give_up_on: tuple[Type[BaseException], ...] = (asyncio.CancelledError,)  # never catch these
    backoff: Callable[[], Iterable[float]] = lambda: decorrelated_jitter_backoff(0.05, 2.0, 2.0)
    before_retry: Optional[Callable[[int, BaseException, float], None]] = None  # (attempt, exc, sleep)
    on_success: Optional[Callable[[int, float], None]] = None  # (attempts_used, elapsed)
    on_failure: Optional[Callable[[BaseException], None]] = None  # after final failure

@dataclass(frozen=True)
class BreakerConfig:
    failure_threshold: int = 5
    reset_timeout: float = 30.0  # seconds
    on_open: Optional[Callable[[int], None]] = None   # (consecutive failures)
    on_close: Optional[Callable[[], None]] = None     # breaker closed
    on_half_open: Optional[Callable[[], None]] = None # trial pass


# ---------------------------
# Core implementation
# ---------------------------

class RetryBreaker:
    """
    Combined retry with circuit breaker. Thread-safe for sync; asyncio-safe for async when awaited.
    Uses time.monotonic() for robustness against clock changes.
    """

    __slots__ = ("retry_cfg", "breaker_cfg", "_state")

    def __init__(self, retry: RetryConfig = RetryConfig(), breaker: BreakerConfig = BreakerConfig()):
        self.retry_cfg = retry
        self.breaker_cfg = breaker
        self._state = BreakerState()

    def _should_retry(self, exc: BaseException) -> bool:
        return isinstance(exc, self.retry_cfg.retry_on) and not isinstance(exc, self.retry_cfg.give_up_on)

    def _record_success(self):
        if self._state.failures > 0:
            # breaker transitions closed
            self._state.failures = 0
            self._state.opened_at = 0.0
            self._state.half_open_try = False
            if self.breaker_cfg.on_close:
                self.breaker_cfg.on_close()

    def _record_failure(self, exc: BaseException):
        self._state.failures += 1
        if self._state.failures == self.breaker_cfg.failure_threshold:
            self._state.opened_at = time.monotonic()
            if self.breaker_cfg.on_open:
                self.breaker_cfg.on_open(self._state.failures)

    # ------------- sync path -------------

    def _run_sync(self, fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        start = time.monotonic()
        deadline_abs = start + self.retry_cfg.deadline if self.retry_cfg.deadline else None
        attempts_left = self.retry_cfg.attempts
        backoff = self.retry_cfg.backoff()

        while True:
            now = time.monotonic()
            # Circuit breaker check
            if self._state.is_open(now, self.breaker_cfg.reset_timeout):
                raise RuntimeError("Circuit breaker is open; refusing execution")

            half_open_trial = self._state.half_open_try
            try:
                result = fn(*args, **kwargs)
                self._record_success()
                if half_open_trial and self.breaker_cfg.on_half_open:
                    self.breaker_cfg.on_half_open()
                if self.retry_cfg.on_success:
                    self.retry_cfg.on_success(self.retry_cfg.attempts - attempts_left + 1, time.monotonic() - start)
                return result
            except BaseException as exc:
                if isinstance(exc, self.retry_cfg.give_up_on):
                    # propagate immediately (e.g., CancelledError)
                    raise

                # update breaker only on retry-eligible failures
                if self._should_retry(exc):
                    self._record_failure(exc)
                else:
                    # not retry-eligible: re-raise but keep breaker state unchanged
                    if self.retry_cfg.on_failure:
                        self.retry_cfg.on_failure(exc)
                    raise

                attempts_left -= 1
                if attempts_left <= 0:
                    if self.retry_cfg.on_failure:
                        self.retry_cfg.on_failure(exc)
                    raise

                # compute sleep
                sleep = next(backoff)
                if deadline_abs is not None:
                    remaining = deadline_abs - time.monotonic()
                    if remaining <= 0:
                        if self.retry_cfg.on_failure:
                            self.retry_cfg.on_failure(exc)
                        raise TimeoutError("Retry deadline exceeded") from exc
                    sleep = min(sleep, max(0.0, remaining))

                if self.retry_cfg.before_retry:
                    self.retry_cfg.before_retry(self.retry_cfg.attempts - attempts_left, exc, sleep)

                time.sleep(sleep)

    # ------------- async path -------------

    async def _run_async(self, fn: Callable[P, Awaitable[T]], *args: P.args, **kwargs: P.kwargs) -> T:
        start = time.monotonic()
        deadline_abs = start + self.retry_cfg.deadline if self.retry_cfg.deadline else None
        attempts_left = self.retry_cfg.attempts
        backoff = self.retry_cfg.backoff()

        while True:
            now = time.monotonic()
            if self._state.is_open(now, self.breaker_cfg.reset_timeout):
                raise RuntimeError("Circuit breaker is open; refusing execution")

            half_open_trial = self._state.half_open_try
            try:
                result = await fn(*args, **kwargs)
                self._record_success()
                if half_open_trial and self.breaker_cfg.on_half_open:
                    self.breaker_cfg.on_half_open()
                if self.retry_cfg.on_success:
                    self.retry_cfg.on_success(self.retry_cfg.attempts - attempts_left + 1, time.monotonic() - start)
                return result
            except asyncio.CancelledError:
                # never swallow cancellation
                raise
            except BaseException as exc:
                if self._should_retry(exc):
                    self._record_failure(exc)
                else:
                    if self.retry_cfg.on_failure:
                        self.retry_cfg.on_failure(exc)
                    raise

                attempts_left -= 1
                if attempts_left <= 0:
                    if self.retry_cfg.on_failure:
                        self.retry_cfg.on_failure(exc)
                    raise

                sleep = next(backoff)
                if deadline_abs is not None:
                    remaining = deadline_abs - time.monotonic()
                    if remaining <= 0:
                        if self.retry_cfg.on_failure:
                            self.retry_cfg.on_failure(exc)
                        raise TimeoutError("Retry deadline exceeded") from exc
                    sleep = min(sleep, max(0.0, remaining))

                if self.retry_cfg.before_retry:
                    self.retry_cfg.before_retry(self.retry_cfg.attempts - attempts_left, exc, sleep)

                await asyncio.sleep(sleep)

    # ------------- decorator -------------

    @overload
    def __call__(self, fn: Callable[P, T]) -> Callable[P, T]: ...
    @overload
    def __call__(self, fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]: ...

    def __call__(self, fn: Callable[P, Any]) -> Callable[P, Any]:
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
                # reset half-open trial flag after attempt
                try:
                    return await self._run_async(fn, *args, **kwargs)
                finally:
                    self._state.half_open_try = False
            return wrapper
        else:
            @functools.wraps(fn)
            def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
                try:
                    return self._run_sync(fn, *args, **kwargs)
                finally:
                    self._state.half_open_try = False
            return wrapper


# ---------------------------
# Public convenience builders
# ---------------------------

def retry_breaker(
    *,
    attempts: int = 5,
    deadline: Optional[float] = None,
    retry_on: tuple[Type[BaseException], ...] = (Exception,),
    give_up_on: tuple[Type[BaseException], ...] = (asyncio.CancelledError,),
    backoff: Callable[[], Iterable[float]] = lambda: decorrelated_jitter_backoff(0.05, 2.0, 2.0),
    failure_threshold: int = 5,
    reset_timeout: float = 30.0,
    hooks: Optional[dict[str, Callable[..., None]]] = None,
) -> RetryBreaker:
    hooks = hooks or {}
    return RetryBreaker(
        retry=RetryConfig(
            attempts=attempts,
            deadline=deadline,
            retry_on=retry_on,
            give_up_on=give_up_on,
            backoff=backoff,
            before_retry=hooks.get("before_retry"),
            on_success=hooks.get("on_success"),
            on_failure=hooks.get("on_failure"),
        ),
        breaker=BreakerConfig(
            failure_threshold=failure_threshold,
            reset_timeout=reset_timeout,
            on_open=hooks.get("on_open"),
            on_close=hooks.get("on_close"),
            on_half_open=hooks.get("on_half_open"),
        ),
    )


# ---------------------------
# Example usage
# ---------------------------

if __name__ == "__main__":
    # Sync example
    import itertools

    flakey = itertools.count()

    @retry_breaker(
        attempts=4,
        deadline=3.0,
        backoff=lambda: decorrelated_jitter_backoff(0.05, 0.5, 2.0),
        failure_threshold=3,
        reset_timeout=2.0,
        hooks={
            "before_retry": lambda attempt, exc, sleep: print(f"[sync] attempt {attempt} failed: {exc!r}; sleeping {sleep:.2f}s"),
            "on_open": lambda failures: print(f"[sync] breaker OPEN after {failures} failures"),
            "on_close": lambda: print("[sync] breaker CLOSED"),
            "on_half_open": lambda: print("[sync] breaker HALF-OPEN trial passed"),
            "on_failure": lambda exc: print(f"[sync] final failure: {exc!r}"),
            "on_success": lambda used, elapsed: print(f"[sync] success after {used} attempt(s) in {elapsed:.2f}s"),
        },
    )
    def sometimes_fails(x: int) -> int:
        i = next(flakey)
        if i % 3 != 0:
            raise RuntimeError("flakey failure")
        return x * 2

    print("Sync result:", sometimes_fails(21))

    # Async example
    async def main():
        calls = 0

        @retry_breaker(
            attempts=5,
            backoff=lambda: decorrelated_jitter_backoff(0.02, 0.3, 2.0),
            failure_threshold=2,
            reset_timeout=1.5,
        )
        async def sometimes_fails_async(y: int) -> int:
            nonlocal calls
            calls += 1
            if calls % 4:
                raise RuntimeError("async flakey")
            await asyncio.sleep(0.01)  # simulate IO
            return y + 1

        res = await sometimes_fails_async(41)
        print("Async result:", res)

    asyncio.run(main())
