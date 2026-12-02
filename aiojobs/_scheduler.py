import asyncio
import sys
from collections.abc import Awaitable, Collection, Coroutine, Iterator
from contextlib import suppress
from types import TracebackType
from typing import (
    Any,
    Callable,
    Dict,
    Optional,
    Set,
    Type,
    TypeVar,
    Union,
)

from ._job import Job

if sys.version_info >= (3, 11):
    from asyncio import timeout as asyncio_timeout
    from typing import Self
else:
    from async_timeout import timeout as asyncio_timeout

    Self = TypeVar("Self", bound="Scheduler")

_T = TypeVar("_T")
_FutureLike = Union["asyncio.Future[_T]", Awaitable[_T]]
ExceptionHandler = Callable[["Scheduler", Dict[str, Any]], None]


class _PendingQueue(asyncio.Queue[Job[object]]):
    """FIFO queue of accepted jobs that have not started yet.

    Unlike :class:`asyncio.Queue`, an arbitrary not-yet-started job can be
    removed (e.g. when it is closed before a slot frees up).
    """

    def discard(self, job: Job[object]) -> bool:
        try:
            self._queue.remove(job)  # type: ignore[attr-defined]
        except ValueError:
            return False
        # Mirror get_nowait(): freeing a slot wakes one blocked submitter.
        if self.maxsize > 0:
            self._wakeup_next(self._putters)  # type: ignore[attr-defined]
        return True

    def cancel_putters(self) -> None:
        for putter in tuple(self._putters):  # type: ignore[attr-defined]
            putter.cancel()


class Scheduler(Collection[Job[object]]):

    __slots__ = (
        "_jobs",
        "_pending_jobs",
        "_shields",
        "_close_timeout",
        "_wait_timeout",
        "_limit",
        "_exception_handler",
        "_failed_tasks",
        "_failed_task",
        "_pending",
        "_closed",
    )

    def __init__(
        self,
        *,
        close_timeout: Optional[float] = 0.1,
        wait_timeout: Optional[float] = 60,
        limit: Optional[int] = 100,
        pending_limit: int = 10000,
        exception_handler: Optional[ExceptionHandler] = None,
    ):
        if exception_handler is not None and not callable(exception_handler):
            raise TypeError(
                f"A callable object or None is expected, got {exception_handler!r}"
            )

        # ``_jobs`` holds started jobs; ``_pending_jobs`` holds every
        # accepted but not started job, including one still blocked in
        # ``_pending.put()`` before its queue entry exists.
        self._jobs: Set[Job[object]] = set()
        self._pending_jobs: Set[Job[object]] = set()
        self._shields: Set[asyncio.Task[object]] = set()
        self._close_timeout = close_timeout
        self._wait_timeout = wait_timeout
        self._limit = limit
        self._exception_handler = exception_handler
        self._failed_tasks: asyncio.Queue[Optional[asyncio.Task[object]]] = (
            asyncio.Queue()
        )
        self._failed_task: Optional[asyncio.Task[None]] = None
        if sys.version_info < (3, 10):
            self._failed_task = asyncio.create_task(self._wait_failed())
        self._pending = _PendingQueue(maxsize=pending_limit)
        self._closed = False

    def __iter__(self) -> Iterator[Job[Any]]:
        yield from self._jobs
        yield from self._pending_jobs

    def __len__(self) -> int:
        return len(self._jobs) + len(self._pending_jobs)

    def __contains__(self, obj: object) -> bool:
        return obj in self._jobs or obj in self._pending_jobs

    def __repr__(self) -> str:
        info = []
        if self._closed:
            info.append("closed")
        state = " ".join(info)
        if state:
            state += " "
        return f"<Scheduler {state}jobs={len(self)}>"

    async def __aenter__(self: Self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        await self.wait_and_close()

    @property
    def limit(self) -> Optional[int]:
        return self._limit

    @property
    def pending_limit(self) -> int:
        return self._pending.maxsize

    @property
    def close_timeout(self) -> Optional[float]:
        return self._close_timeout

    @property
    def active_count(self) -> int:
        return len(self._jobs)

    @property
    def pending_count(self) -> int:
        return len(self._pending_jobs)

    @property
    def closed(self) -> bool:
        return self._closed

    async def spawn(
        self, coro: Coroutine[object, object, _T], name: Optional[str] = None
    ) -> Job[_T]:
        if self._closed:
            raise RuntimeError("Scheduling a new job after closing")
        if self._failed_task is None:
            self._failed_task = asyncio.create_task(self._wait_failed())
        else:
            if self._failed_task.get_loop() is not asyncio.get_running_loop():
                raise RuntimeError(f"{self!r} is bound to a different event loop")
        job = Job(coro, self, name=name)
        if self._limit is None or len(self._jobs) < self._limit:
            job._start()
            self._jobs.add(job)
            return job

        return await self._spawn_queued(job)

    async def _spawn_queued(self, job: Job[_T]) -> Job[_T]:
        # The job is accepted but cannot start yet. Register it before
        # waiting on the queue so it is tracked even while suspended in
        # Queue.put(); the queue itself only contains admitted entries.
        self._pending_jobs.add(job)
        try:
            # wait for free slot in queue
            await self._pending.put(job)
        except asyncio.CancelledError:
            self._pending_jobs.discard(job)
            await job.close()
            if self._closed:
                raise RuntimeError("Scheduling a new job after closing") from None
            raise
        if self._closed:
            # close() tore the scheduler down while this spawn was waiting;
            # the job is closed by the scheduler's shutdown path.
            self._pending_jobs.discard(job)
            await job.close()
            raise RuntimeError("Scheduling a new job after closing")
        # The wakeup that admitted us may already have freed a slot; top up
        # the started set without depending on done-callback ordering.
        self._start_pending()
        return job

    def shield(self, arg: _FutureLike[_T]) -> "asyncio.Future[_T]":
        inner = asyncio.ensure_future(arg)
        if inner.done():
            return inner

        # This function is a copy of asyncio.shield(), except for the addition of
        # the below 2 lines.
        self._shields.add(inner)
        inner.add_done_callback(self._shields.discard)

        loop = inner.get_loop()
        outer = loop.create_future()

        def _inner_done_callback(inner: "asyncio.Task[object]") -> None:
            if outer.cancelled():
                if not inner.cancelled():
                    inner.exception()
                return

            if inner.cancelled():
                outer.cancel()
            else:
                exc = inner.exception()
                if exc is not None:
                    outer.set_exception(exc)
                else:
                    outer.set_result(inner.result())

        def _outer_done_callback(outer: "asyncio.Future[object]") -> None:
            if not inner.done():
                inner.remove_done_callback(_inner_done_callback)

        inner.add_done_callback(_inner_done_callback)
        outer.add_done_callback(_outer_done_callback)
        return outer

    async def wait_and_close(self, timeout: Optional[float] = None) -> None:
        if timeout is None:
            timeout = self._wait_timeout
        with suppress(asyncio.TimeoutError):
            async with asyncio_timeout(timeout):
                while self._jobs or self._pending_jobs or self._shields:
                    all_jobs = (*self._jobs, *self._pending_jobs)
                    gather = asyncio.gather(
                        *(job._wait() for job in all_jobs),
                        *self._shields,
                        return_exceptions=True,
                    )
                    await asyncio.shield(gather)
        await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True  # prevent adding new jobs

        # Snapshot both explicit sets: started jobs are cancelled through
        # Job._close(), accepted-but-not-started jobs are closed the same
        # way (Job._close() starts then cancels them so their coroutines
        # are never left un-awaited).
        jobs = list(self._jobs)
        pending_jobs = list(self._pending_jobs)
        if jobs or pending_jobs or self._shields:
            # Unblock spawn() calls suspended while waiting for queue
            # capacity; their spawn path reports the closed scheduler.
            self._pending.cancel_putters()

            for f in self._shields:
                f.cancel()

            await asyncio.gather(
                *(job._close(self._close_timeout) for job in (*jobs, *pending_jobs)),
                *(asyncio.wait_for(f, self._close_timeout) for f in self._shields),
                return_exceptions=True,
            )
            # Drop queue entries re-added by spawners waking during shutdown.
            while not self._pending.empty():
                self._pending.get_nowait()
            self._jobs.clear()
            self._pending_jobs.clear()
        if self._failed_task is not None:
            self._failed_tasks.put_nowait(None)
            await self._failed_task

    def call_exception_handler(self, context: Dict[str, Any]) -> None:
        if self._exception_handler is None:
            asyncio.get_running_loop().call_exception_handler(context)
        else:
            self._exception_handler(self, context)

    @property
    def exception_handler(self) -> Optional[ExceptionHandler]:
        return self._exception_handler

    def _done(self, job: Job[object]) -> None:
        self._jobs.discard(job)
        self._start_pending()

    def _start_pending(self) -> None:
        limit = self._limit
        if self._closed or limit is None:
            # Jobs are started immediately when the limit is disabled.
            return
        while len(self._jobs) < limit:
            try:
                new_job = self._pending.get_nowait()
            except asyncio.QueueEmpty:
                return
            self._pending_jobs.discard(new_job)
            if new_job.closed:
                continue
            self._jobs.add(new_job)
            new_job._start()

    def _discard_pending(self, job: Job[object]) -> None:
        """Remove a job that never started from admission tracking."""
        self._pending_jobs.discard(job)
        self._pending.discard(job)

    async def _wait_failed(self) -> None:
        # a coroutine for waiting failed tasks
        # without awaiting for failed tasks async raises a warning
        while True:
            task = await self._failed_tasks.get()
            if task is None:
                return  # closing
            try:
                await task  # should raise exception
            except Exception:
                # Cleanup a warning
                # self.call_exception_handler() is already called
                # by Job._add_done_callback
                # Thus we caught an task exception and we are good citizens
                pass
