import asyncio
import gc
import sys
import warnings
from collections.abc import Awaitable, Callable
from typing import List

import pytest

from aiojobs import Scheduler

if sys.version_info >= (3, 11):
    from asyncio import timeout as asyncio_timeout
else:
    from async_timeout import timeout as asyncio_timeout

_MakeScheduler = Callable[..., Awaitable[Scheduler]]


async def test_close_last_queued_job_keeps_limit(
    make_scheduler: _MakeScheduler,
) -> None:
    """Closing the last queued job must not start the next one above limit."""
    scheduler = await make_scheduler(limit=1)
    release_active = asyncio.Event()
    second_started = asyncio.Event()

    async def active_coro() -> None:
        await release_active.wait()

    async def queued_coro(started: asyncio.Event) -> None:
        started.set()
        await asyncio.Event().wait()

    active_job = await scheduler.spawn(active_coro())
    first_queued = await scheduler.spawn(queued_coro(asyncio.Event()))
    last_queued = await scheduler.spawn(queued_coro(second_started))

    await last_queued.close()

    assert active_job.active
    assert first_queued.pending
    assert last_queued.closed
    assert scheduler.active_count == 1
    assert scheduler.pending_count == 1
    assert not second_started.is_set()

    release_active.set()
    await scheduler.close()
    assert scheduler.active_count == 0
    assert scheduler.pending_count == 0


@pytest.mark.parametrize("close_first", [True, False])
async def test_close_queued_job_removes_queue_entry(
    make_scheduler: _MakeScheduler, close_first: bool
) -> None:
    """Dropping a queued job frees its queue slot without touching the slot
    occupied by the running job; remaining jobs keep their order."""
    scheduler = await make_scheduler(limit=1, pending_limit=2)
    release = asyncio.Event()
    started: List[str] = []

    async def run(name: str) -> None:
        started.append(name)
        await release.wait()

    active_job = await scheduler.spawn(run("active"))
    first = await scheduler.spawn(run("first"))
    second = await scheduler.spawn(run("second"))
    closed_job, waiting_job = (first, second) if close_first else (second, first)
    waiting_name = "second" if close_first else "first"

    await closed_job.close()

    assert active_job.active
    assert waiting_job.pending
    assert closed_job not in scheduler
    assert scheduler.active_count == 1
    assert scheduler.pending_count == 1

    async with asyncio_timeout(2):
        replacement = await scheduler.spawn(run("replacement"))
        assert replacement.pending
        release.set()
        await asyncio.gather(active_job.wait(), waiting_job.wait(), replacement.wait())

    assert started == ["active", waiting_name, "replacement"]
    assert scheduler.active_count == 0
    assert scheduler.pending_count == 0


async def test_spawn_blocked_race_with_pending_close_and_active_finish(
    make_scheduler: _MakeScheduler,
) -> None:
    """The #638 interleaving: a third spawn is blocked on a full queue while
    the queued job is closed and the running job finishes; the blocked job
    must still be admitted and return its result instead of hanging."""
    scheduler = await make_scheduler(limit=1, pending_limit=1)
    gate: asyncio.Future[None] = asyncio.Future()

    async def job1() -> None:
        await gate
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    async def job2() -> None:
        pass

    async def job3() -> int:
        return 1

    await scheduler.spawn(job1())
    j2 = await scheduler.spawn(job2())
    spawner = asyncio.create_task(scheduler.spawn(job3()))
    await asyncio.sleep(0)
    assert not spawner.done()

    gate.set_result(None)
    closer = asyncio.create_task(j2.close())
    j3 = await spawner
    await closer

    async with asyncio_timeout(2):
        assert await j3.wait() == 1

    assert j3.closed
    assert scheduler.active_count == 0
    assert scheduler.pending_count == 0


async def test_close_while_spawn_blocked_on_full_queue(
    make_scheduler: _MakeScheduler,
) -> None:
    """close() must reach a spawn suspended in Queue.put(): the submission
    fails with the closed-scheduler error, every coroutine is started and
    cancelled or otherwise finalized, and nothing is left tracked."""
    scheduler = await make_scheduler(limit=1, pending_limit=1)
    active_release = asyncio.Event()
    queued_release = asyncio.Event()
    blocked_ran = asyncio.Event()

    async def active_coro() -> None:
        await active_release.wait()

    async def queued_coro() -> None:
        await queued_release.wait()

    async def blocked_coro() -> None:
        blocked_ran.set()

    await scheduler.spawn(active_coro())
    await scheduler.spawn(queued_coro())
    spawner = asyncio.create_task(scheduler.spawn(blocked_coro()))
    await asyncio.sleep(0)
    assert not spawner.done()

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        await scheduler.close()
        async with asyncio_timeout(2):
            with pytest.raises(
                RuntimeError, match="Scheduling a new job after closing"
            ):
                await spawner
        # Let GC/finalization callbacks settle before checking warnings.
        await asyncio.sleep(0)
        gc.collect()
        await asyncio.sleep(0)

    assert scheduler.closed
    assert len(scheduler) == 0
    assert scheduler.active_count == 0
    assert scheduler.pending_count == 0
    assert not blocked_ran.is_set()
    assert not [
        w
        for w in recorded
        if issubclass(w.category, RuntimeWarning) and "never awaited" in str(w.message)
    ]


async def test_wait_timeout_on_pending_job_keeps_startup_future(
    make_scheduler: _MakeScheduler,
) -> None:
    """A wait timeout for a queued job must not cancel the shared startup
    future; cleanup closes the job and drains the pending registry."""
    scheduler = await make_scheduler(limit=1)
    gate = asyncio.Event()
    queued_started = asyncio.Event()

    async def active_coro() -> None:
        await gate.wait()

    async def queued_coro() -> None:
        queued_started.set()

    active_job = await scheduler.spawn(active_coro())
    queued_job = await scheduler.spawn(queued_coro())
    assert queued_job.pending

    with pytest.raises(asyncio.TimeoutError):
        await queued_job.wait(timeout=0.01)

    assert queued_job.closed
    assert not queued_job._started.cancelled()
    assert scheduler.pending_count == 0
    assert active_job.active
    assert not queued_started.is_set()

    await scheduler.close()
    with pytest.raises(asyncio.CancelledError):
        await queued_job.wait()


async def test_close_with_many_blocked_spawners(
    make_scheduler: _MakeScheduler,
) -> None:
    """All submitters piling onto a full pending queue are unwound by close
    and no job or queue entry survives."""
    scheduler = await make_scheduler(limit=1, pending_limit=2)
    release = asyncio.Event()

    async def coro() -> None:
        await release.wait()

    await scheduler.spawn(coro())
    await scheduler.spawn(coro())
    await scheduler.spawn(coro())
    spawners = [asyncio.create_task(scheduler.spawn(coro())) for _ in range(8)]
    await asyncio.sleep(0.05)
    assert all(not task.done() for task in spawners)

    await scheduler.close()
    results = await asyncio.gather(*spawners, return_exceptions=True)

    assert all(isinstance(exc, RuntimeError) for exc in results)
    assert scheduler.active_count == 0
    assert scheduler.pending_count == 0
    assert len(scheduler) == 0
