"""Runtime traceability — "which agent did what", captured via CrewAI's event
bus rather than guessed at from logs.

The event bus is a process-wide singleton, so listeners are registered once at
import time and would otherwise mix events from concurrent runs together. Each
chat job runs its Flow in its own dedicated worker thread (see api/jobs.py),
and `contextvars.ContextVar` values are thread-local by default in CPython, so
scoping the collector to a ContextVar set at the start of that thread keeps
concurrent runs' traces isolated without any locking.

No agent or tool code changes: this is a pure observer over events CrewAI
already emits (AgentExecutionStarted/Completed, TaskStarted/Completed,
ToolUsageStarted/Finished) — it cannot influence or be influenced by a run.
"""

from __future__ import annotations

import contextvars
from datetime import datetime, timezone

from crewai.events import crewai_event_bus
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent,
    AgentExecutionStartedEvent,
)
from crewai.events.types.task_events import TaskCompletedEvent, TaskStartedEvent
from crewai.events.types.tool_usage_events import (
    ToolUsageFinishedEvent,
    ToolUsageStartedEvent,
)

_current: contextvars.ContextVar[list[dict] | None] = contextvars.ContextVar(
    "trace_steps", default=None
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _append(**fields) -> None:
    steps = _current.get()
    if steps is None:  # no active collector (e.g. a deterministic briefing) — no-op
        return
    steps.append({"seq": len(steps) + 1, "at": _now(), **fields})


class trace_run:
    """Context manager: `with trace_run() as steps:` collects this run's steps
    into `steps` (a plain list, appended to live by the event handlers below)."""

    def __enter__(self) -> list[dict]:
        self.steps: list[dict] = []
        self._token = _current.set(self.steps)
        return self.steps

    def __exit__(self, *exc) -> None:
        _current.reset(self._token)


# -- listeners: registered once at import time; each is a thin field mapper --

@crewai_event_bus.on(AgentExecutionStartedEvent)
def _on_agent_started(source, event: AgentExecutionStartedEvent) -> None:
    task = getattr(event, "task", None)
    _append(
        kind="agent_started",
        agent=getattr(event.agent, "role", "?"),
        task=(getattr(task, "description", "") or "")[:160] or None,
    )


@crewai_event_bus.on(AgentExecutionCompletedEvent)
def _on_agent_completed(source, event: AgentExecutionCompletedEvent) -> None:
    _append(kind="agent_completed", agent=getattr(event.agent, "role", "?"))


@crewai_event_bus.on(TaskStartedEvent)
def _on_task_started(source, event: TaskStartedEvent) -> None:
    task = getattr(event, "task", None)
    agent = getattr(task, "agent", None)
    _append(
        kind="task_started",
        agent=getattr(agent, "role", None),
        task=(getattr(task, "description", "") or "")[:160] or None,
    )


@crewai_event_bus.on(TaskCompletedEvent)
def _on_task_completed(source, event: TaskCompletedEvent) -> None:
    task = getattr(event, "task", None)
    agent = getattr(task, "agent", None)
    _append(kind="task_completed", agent=getattr(agent, "role", None))


@crewai_event_bus.on(ToolUsageStartedEvent)
def _on_tool_started(source, event: ToolUsageStartedEvent) -> None:
    _append(
        kind="tool_started",
        agent=event.agent_role,
        tool=event.tool_name,
        args=str(event.tool_args)[:200],
    )


@crewai_event_bus.on(ToolUsageFinishedEvent)
def _on_tool_finished(source, event: ToolUsageFinishedEvent) -> None:
    _append(kind="tool_finished", agent=event.agent_role, tool=event.tool_name)
