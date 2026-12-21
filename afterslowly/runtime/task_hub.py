"""Pi-minimal background task hub wrapping an optional :class:`WorkerBackend`.

Maintains an in-memory task table + append-only ``sessions_dir / "tasks.jsonl"``
log, exposes the 4 narrow coordinator tool hooks (Python methods + OpenAI JSON
tool schemas), and pumps ``worker.updates()`` to task listeners and
:class:`ProactiveReport` subscribers.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
import contextlib
from dataclasses import dataclass, field
import inspect
import json
import logging
from pathlib import Path
import time
from typing import Any, TypeAlias
import uuid

from afterslowly.core.interfaces import (
    ProactiveReport,
    TaskStatus,
    TaskUpdate,
    WorkerBackend,
)

logger = logging.getLogger(__name__)

TaskListener: TypeAlias = Callable[[TaskUpdate], Awaitable[None] | None]

_ACTIVE_STATUSES: frozenset[str] = frozenset({"running", "needs_input"})
_ANNOUNCED_STATUSES: frozenset[str] = frozenset({"done", "failed", "needs_input", "cancelled"})


def _tool_schema(
    name: str,
    description: str,
    str_props: dict[str, str],
    required: tuple[str, ...] = (),
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "type": "object",
        "properties": {k: {"type": "string", "description": v} for k, v in str_props.items()},
    }
    if required:
        params["required"] = list(required)
    return {"type": "function", "function": {"name": name, "description": description, "parameters": params}}


TASK_TOOL_SCHEMAS: list[dict[str, Any]] = [
    _tool_schema(
        "delegate_task",
        "Launch a heavy, slow, or multi-step task asynchronously on the background worker and return immediately.",
        {
            "prompt": "Full instructions for the background worker.",
            "title": "Optional short single-line title for the task.",
            "cwd": "Optional working directory path for the task.",
        },
        required=("prompt",),
    ),
    _tool_schema(
        "task_status",
        "Check the status of one background task or list all tracked tasks.",
        {"task_id": "Optional task ID. Omit to list all tracked tasks."},
    ),
    _tool_schema(
        "task_message",
        "Continue or steer an existing background task session (active or completed) with follow-up instructions, or answer its `needs_input` question.",
        {
            "task_id": "ID of the tracked background task session to reuse.",
            "message": "Follow-up message or user answer to forward.",
        },
        required=("task_id", "message"),
    ),
    _tool_schema(
        "task_cancel",
        "Cancel a running or waiting background task.",
        {"task_id": "ID of the task to cancel."},
        required=("task_id",),
    ),
]


def _derive_title(prompt: str, explicit_title: str | None = None) -> str:
    raw = (explicit_title or "").strip() or next(
        (ln.strip() for ln in (prompt or "").splitlines() if ln.strip()), ""
    )
    compact = " ".join(raw.split())
    if not compact:
        return "Background Task"
    return compact if len(compact) <= 64 else compact[:61].rstrip() + "..."


def _format_proactive_text(update: TaskUpdate) -> str:
    title = (update.title or "Background task").strip()
    summary = (update.summary or "").strip()
    verbs = {
        "done": "finished",
        "failed": "failed",
        "needs_input": "needs your input",
        "cancelled": "was cancelled",
    }
    verb = verbs.get(update.status, update.status)
    return f"{title} {verb}. {summary}" if summary and update.status != "cancelled" else f"{title} {verb}."


@dataclass(slots=True)
class TaskRecord:
    """In-memory state for a delegated background task."""

    task_id: str
    title: str
    status: TaskStatus = "running"
    prompt: str = ""
    cwd: str | None = None
    summary: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def is_active(self) -> bool:
        return self.status in _ACTIVE_STATUSES

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task_id": self.task_id,
            "title": self.title,
            "status": self.status,
            "created_at": round(self.created_at, 3),
            "updated_at": round(self.updated_at, 3),
        }
        if self.summary is not None:
            out["summary"] = self.summary
        if self.cwd is not None:
            out["cwd"] = self.cwd
        return out


class TaskHub:
    """Lightweight async coordinator <-> worker task registry and update pump."""

    def __init__(
        self,
        worker: WorkerBackend | None = None,
        *,
        sessions_dir: Path | str | None = None,
        default_cwd: str | None = None,
        max_buffered_reports: int = 32,
    ) -> None:
        self.worker = worker
        self.sessions_dir: Path | None = Path(sessions_dir) if sessions_dir is not None else None
        self.tasks_file: Path | None = self.sessions_dir / "tasks.jsonl" if self.sessions_dir is not None else None
        self.default_cwd: str | None = (default_cwd or "").strip() or None

        self._tasks: dict[str, TaskRecord] = {}
        self._listeners: list[TaskListener] = []
        self._proactive_subscribers: set[asyncio.Queue[ProactiveReport | None]] = set()
        self._pending_reports: deque[ProactiveReport] = deque(maxlen=max(1, max_buffered_reports))
        self._cancelled_by_user: set[str] = set()
        self._pump_task: asyncio.Task[None] | None = None
        self._running: bool = False
        self._report_seq: int = 0

    @property
    def has_worker(self) -> bool:
        return self.worker is not None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def active_count(self) -> int:
        return sum(1 for rec in self._tasks.values() if rec.is_active)

    def get_task(self, task_id: str) -> TaskRecord | None:
        return self._tasks.get(task_id)

    def list_tasks(self) -> list[dict[str, Any]]:
        return [rec.to_dict() for rec in self._tasks.values()]

    def add_listener(self, listener: TaskListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def remove_listener(self, listener: TaskListener) -> None:
        with contextlib.suppress(ValueError):
            self._listeners.remove(listener)

    @staticmethod
    def openai_tools() -> list[dict[str, Any]]:
        return [dict(schema) for schema in TASK_TOOL_SCHEMAS]

    def attach_to_agent(self, agent: Any) -> bool:
        """Attach the 4 task tools to ``agent`` if it exposes ``attach_tools``."""
        if self.worker is None:
            return False
        attacher = getattr(agent, "attach_tools", None)
        if not callable(attacher):
            return False
        res = attacher(self.openai_tools(), self.execute_tool)
        return True if res is None else bool(res)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        if self.worker is not None:
            self._pump_task = asyncio.create_task(self._pump_updates(), name="afterslowly-task-hub-pump")

    async def stop(self, *, close_worker: bool = False) -> None:
        self._running = False
        task, self._pump_task = self._pump_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for queue in list(self._proactive_subscribers):
            queue.put_nowait(None)
        if close_worker and self.worker is not None:
            await self.worker.close()

    async def proactive_reports(self) -> AsyncIterator[ProactiveReport]:
        """Yield :class:`ProactiveReport`s for terminal and ``needs_input`` task updates."""
        queue: asyncio.Queue[ProactiveReport | None] = asyncio.Queue()
        while self._pending_reports:
            queue.put_nowait(self._pending_reports.popleft())
        self._proactive_subscribers.add(queue)
        try:
            while (item := await queue.get()) is not None:
                yield item
        finally:
            self._proactive_subscribers.discard(queue)

    async def delegate_task(
        self, prompt: str, title: str | None = None, cwd: str | None = None
    ) -> dict[str, Any]:
        if self.worker is None:
            return {"ok": False, "error": "worker_not_configured"}
        cleaned = (prompt or "").strip()
        if not cleaned:
            return {"ok": False, "error": "empty_prompt"}

        task_id = f"task-{uuid.uuid4().hex[:8]}"
        effective_cwd = (cwd or "").strip() or self.default_cwd
        now = time.time()
        rec = TaskRecord(
            task_id=task_id,
            title=_derive_title(cleaned, title),
            status="running",
            prompt=cleaned,
            cwd=effective_cwd,
            created_at=now,
            updated_at=now,
        )
        self._tasks[task_id] = rec
        self._append_jsonl("submitted", rec)
        await self._notify_listeners(TaskUpdate(task_id, rec.title, "running", None))
        try:
            await self.worker.submit(task_id, cleaned, cwd=effective_cwd)
        except Exception as exc:
            rec.status, rec.summary, rec.updated_at = "failed", str(exc), time.time()
            self._append_jsonl("submit_failed", rec)
            await self._notify_listeners(TaskUpdate(task_id, rec.title, "failed", rec.summary))
            return {"ok": False, "task_id": task_id, "error": str(exc)}

        return {"ok": True, "task_id": task_id, "title": rec.title, "status": rec.status}

    async def task_status(self, task_id: str | None = None) -> dict[str, Any]:
        tid = (task_id or "").strip()
        if tid:
            rec = self._tasks.get(tid)
            if rec is None:
                return {"ok": False, "error": "task_not_found", "task_id": tid}
            return {"ok": True, "task": rec.to_dict()}
        return {"ok": True, "active_count": self.active_count, "tasks": self.list_tasks()}

    async def task_message(self, task_id: str, message: str) -> dict[str, Any]:
        if self.worker is None:
            return {"ok": False, "error": "worker_not_configured"}
        tid, cleaned = (task_id or "").strip(), (message or "").strip()
        rec = self._tasks.get(tid)
        if rec is None:
            return {"ok": False, "error": "task_not_found", "task_id": tid}
        if not cleaned:
            return {"ok": False, "error": "empty_message", "task_id": tid}
        if rec.status == "cancelled":
            return {"ok": False, "error": "task_cancelled", "task_id": tid, "status": rec.status}

        prev_status, prev_updated = rec.status, rec.updated_at
        rec.status, rec.updated_at = "running", time.time()
        self._append_jsonl("message", rec, message=cleaned)
        await self._notify_listeners(TaskUpdate(tid, rec.title, "running", None))
        try:
            await self.worker.submit(tid, cleaned, cwd=rec.cwd)
        except Exception as exc:
            rec.status, rec.updated_at = prev_status, prev_updated
            self._append_jsonl("message_failed", rec, message=str(exc))
            await self._notify_listeners(TaskUpdate(tid, rec.title, rec.status, rec.summary))
            return {"ok": False, "task_id": tid, "error": str(exc)}
        return {"ok": True, "task_id": tid, "title": rec.title, "status": rec.status}

    async def task_cancel(self, task_id: str) -> dict[str, Any]:
        if self.worker is None:
            return {"ok": False, "error": "worker_not_configured"}
        tid = (task_id or "").strip()
        rec = self._tasks.get(tid)
        if rec is None:
            return {"ok": False, "error": "task_not_found", "task_id": tid}

        self._cancelled_by_user.add(tid)
        try:
            cancelled = bool(await self.worker.cancel(tid))
        except Exception:
            self._cancelled_by_user.discard(tid)
            raise
        if cancelled:
            rec.status, rec.updated_at = "cancelled", time.time()
            self._append_jsonl("cancelled", rec)
            await self._notify_listeners(TaskUpdate(tid, rec.title, "cancelled", rec.summary))
        else:
            self._cancelled_by_user.discard(tid)
        return {"ok": True, "task_id": tid, "cancelled": cancelled, "status": rec.status}

    async def execute_tool(
        self, name: str, arguments: dict[str, Any] | str | None = None
    ) -> dict[str, Any]:
        if isinstance(arguments, str):
            try:
                parsed: Any = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return {"ok": False, "error": f"invalid_arguments_json: {exc}"}
        else:
            parsed = {} if arguments is None else arguments
        if not isinstance(parsed, dict):
            return {"ok": False, "error": "arguments_must_be_object"}

        if name == "delegate_task":
            return await self.delegate_task(
                prompt=str(parsed.get("prompt", "")),
                title=str(parsed["title"]) if parsed.get("title") is not None else None,
                cwd=str(parsed["cwd"]) if parsed.get("cwd") is not None else None,
            )
        if name == "task_status":
            raw_tid = parsed.get("task_id")
            return await self.task_status(task_id=str(raw_tid) if raw_tid is not None else None)
        if name == "task_message":
            return await self.task_message(
                task_id=str(parsed.get("task_id", "")),
                message=str(parsed.get("message", "")),
            )
        if name == "task_cancel":
            return await self.task_cancel(task_id=str(parsed.get("task_id", "")))
        return {"ok": False, "error": f"unknown_tool: {name}"}

    async def _pump_updates(self) -> None:
        assert self.worker is not None
        try:
            async for update in self.worker.updates():
                if not self._running:
                    break
                await self._handle_update(update)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("TaskHub worker update pump failed")

    async def _handle_update(self, update: TaskUpdate) -> None:
        tid = update.task_id
        if update.status == "cancelled" and tid in self._cancelled_by_user:
            self._cancelled_by_user.discard(tid)
            return

        now = time.time()
        rec = self._tasks.get(tid)
        if rec is None:
            rec = TaskRecord(
                task_id=tid,
                title=(update.title or "Background Task").strip() or "Background Task",
                status=update.status,
                summary=update.summary,
                created_at=now,
                updated_at=now,
            )
            self._tasks[tid] = rec
        else:
            if update.title and update.title.strip():
                rec.title = update.title.strip()
            rec.status = update.status
            if update.summary is not None:
                rec.summary = update.summary
            rec.updated_at = now

        normalized = TaskUpdate(rec.task_id, rec.title, rec.status, rec.summary)
        self._append_jsonl("update", rec)
        await self._notify_listeners(normalized)

        if normalized.status in _ANNOUNCED_STATUSES:
            self._report_seq += 1
            report = ProactiveReport(
                report_id=f"{normalized.task_id}:{normalized.status}:{self._report_seq}",
                source="worker",
                title=normalized.title,
                text=_format_proactive_text(normalized),
            )
            if self._proactive_subscribers:
                for queue in list(self._proactive_subscribers):
                    queue.put_nowait(report)
            else:
                self._pending_reports.append(report)

    async def _notify_listeners(self, update: TaskUpdate) -> None:
        for listener in list(self._listeners):
            try:
                res = listener(update)
                if inspect.isawaitable(res):
                    await res
            except Exception:
                logger.debug("TaskHub listener failed", exc_info=True)

    def _append_jsonl(
        self, event: str, rec: TaskRecord, *, message: str | None = None
    ) -> None:
        if self.tasks_file is None:
            return
        entry: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "event": event,
            "task_id": rec.task_id,
            "title": rec.title,
            "status": rec.status,
        }
        if rec.summary is not None:
            entry["summary"] = rec.summary
        if rec.cwd is not None:
            entry["cwd"] = rec.cwd
        if message is not None:
            entry["message"] = message
        try:
            self.tasks_file.parent.mkdir(parents=True, exist_ok=True)
            with self.tasks_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("Failed appending to %s", self.tasks_file, exc_info=True)


__all__ = ["TASK_TOOL_SCHEMAS", "TaskHub", "TaskListener", "TaskRecord"]
