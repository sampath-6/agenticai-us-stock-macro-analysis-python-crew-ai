"""In-process async job registry for chat analysis runs (DESIGN §3.4).

Why this exists: a hybrid question against a live LLM runs an 8–15 call crew
and takes 60–150 s. A synchronous POST would hit browser and proxy timeouts,
so the request instead *enqueues* a job and returns immediately; the UI then
subscribes to an SSE stream for phase progress and the final answer.

Scope is deliberately small — this is a single-user, loopback app:
  - jobs live in memory for the life of the process (no Redis, no job table);
  - the final assistant message is persisted to the store either way, so a
    dropped SSE connection never loses the answer — the UI just re-fetches
    messages;
  - the Flow runs in a daemon worker thread; progress events are handed back
    to the API's event loop with `call_soon_threadsafe`, which is the only
    safe way to touch an asyncio primitive from another thread.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from dataclasses import dataclass, field

from ..config import settings
from . import store

# Pushed onto a job's queue to tell the SSE generator the stream is finished.
_SENTINEL = object()


@dataclass
class Job:
    id: str
    session_id: str
    ticker: str
    question: str
    status: str = "queued"  # queued | running | done | error
    events: list[dict] = field(default_factory=list)
    result: dict | None = None  # the persisted assistant message row
    error: str | None = None


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._queues: dict[str, asyncio.Queue] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Capture the API event loop at startup so worker threads can hand
        events back to it. Called from the FastAPI lifespan handler."""
        self._loop = loop

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def start(self, session_id: str, ticker: str, question: str) -> Job:
        job = Job(
            id=uuid.uuid4().hex,
            session_id=session_id,
            ticker=ticker,
            question=question,
        )
        with self._lock:
            self._jobs[job.id] = job
            self._queues[job.id] = asyncio.Queue()
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    # -- worker thread ------------------------------------------------------

    def _emit(self, job: Job, event: dict | object) -> None:
        """Record an event and push it to any live SSE subscriber. Safe to call
        from the worker thread — the queue op is marshalled onto the loop."""
        if event is not _SENTINEL:
            job.events.append(event)  # type: ignore[arg-type]
        q = self._queues.get(job.id)
        loop = self._loop
        if q is not None and loop is not None:
            loop.call_soon_threadsafe(q.put_nowait, event)

    def _run(self, job: Job) -> None:
        import json as _json

        job.status = "running"
        self._emit(job, {"type": "status", "phase": "started",
                         "message": "Starting analysis…"})
        steps: list[dict] = []  # populated by trace_run() below even on failure
        # Deferred imports: pulling in crewai is slow and shouldn't happen at
        # module load. Runs in this worker thread, off the event loop.
        try:
            from ..agents.flow import ask
            from ..agents.trace import trace_run

            # trace_run scopes a thread-local collector for the event-bus
            # listeners in agents/trace.py — "which agent did what" for THIS
            # run, isolated from any other job running concurrently. `steps`
            # is bound before the body runs, so it stays readable in `except`
            # below even if `ask()` raises partway through — e.g. an invalid
            # API key fails on the first LLM call, but whichever agent/task
            # already started is still worth showing.
            with trace_run() as steps:
                state = ask(
                    job.ticker, job.question,
                    on_event=lambda e: self._emit(job, e),
                )
            trace = _json.dumps({
                "ticker": job.ticker, "question": job.question,
                "route": state.route, "steps": steps, "stub": settings.llm_stub,
            })
            msg = store.add_message(
                job.session_id, "assistant", state.answer, route=state.route,
                trace=trace,
            )
            job.result = msg
            job.status = "done"
            self._emit(job, {"type": "done", "message": msg})
        except Exception as e:  # surface into the chat, don't lose the turn
            job.error = str(e)
            job.status = "error"
            trace = _json.dumps({
                "ticker": job.ticker, "question": job.question,
                "route": "error", "steps": steps, "stub": settings.llm_stub,
            }) if steps else None
            msg = store.add_message(
                job.session_id, "assistant",
                f"Analysis failed: {e}", route="error", trace=trace,
            )
            job.result = msg
            self._emit(job, {"type": "done", "message": msg, "error": str(e)})
        finally:
            self._emit(job, _SENTINEL)

    # -- SSE subscriber (runs on the event loop) ----------------------------

    async def stream(self, job_id: str):
        """Yield event dicts for a job until it finishes.

        Two cases:
          - job already finished → replay its recorded events once (covers a
            late subscriber, a reconnect, or the poll-then-stream race);
          - job still running → drain the live queue until the sentinel.
        """
        job = self._jobs.get(job_id)
        if job is None:
            yield {"type": "error", "message": "unknown job"}
            return

        q = self._queues.get(job_id)
        if q is None or job.status in ("done", "error"):
            for event in job.events:
                yield event
            return

        while True:
            event = await q.get()
            if event is _SENTINEL:
                break
            yield event


jobs = JobManager()
