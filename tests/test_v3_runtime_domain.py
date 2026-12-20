"""Comprehensive unit & integration tests for Wave 2 `afterslowly.runtime` domain layer."""

from __future__ import annotations

import ast
import asyncio
from collections.abc import AsyncIterator
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import httpx
import numpy as np
import pytest

from afterslowly.core.config import AppConfig, DuplexThresholds, WorkerAgentConfig
from afterslowly.core.interfaces import (
    ASRBackend,
    ASRResult,
    AgentCapabilities,
    AgentChunk,
    CancelEvent,
    DialogueAgent,
    DuplexState,
    JevBackend,
    JevDecision,
    ProactiveReport,
    TTSBackend,
    TTSChunk,
    TaskUpdate,
    TextStreamInput,
    WorkerBackend,
    is_cancelled,
)
from afterslowly.core.registry import PluginRegistry
from afterslowly.runtime import (
    DuplexEngine,
    TaskHub,
    VoiceAgentMiddleware,
    build_voice_system_prompt,
    format_interruption_prefix,
)
from afterslowly.runtime.connectors.openai_compat import (
    OpenAICompatibleAgent,
    OpenAICompatibleAuthError,
    OpenAICompatibleError,
)
from afterslowly.runtime.plugins import openai_compatible_agent_descriptor

REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAIN_FILES = [
    REPO_ROOT / "afterslowly/runtime/__init__.py",
    REPO_ROOT / "afterslowly/runtime/plugins.py",
    REPO_ROOT / "afterslowly/runtime/middleware.py",
    REPO_ROOT / "afterslowly/runtime/task_hub.py",
    REPO_ROOT / "afterslowly/runtime/duplex_engine.py",
    REPO_ROOT / "afterslowly/runtime/connectors/__init__.py",
    REPO_ROOT / "afterslowly/runtime/connectors/openai_compat.py",
]

FORBIDDEN_IMPORT_PREFIXES = (
    "fastapi",
    "uvicorn",
    "websockets",
    "mlx",
    "mlx_audio",
    "mlx_qwen3_asr",
    "mlx_qwen_audio_jev",
    "scipy",
    "soundfile",
    "afterslowly.speech",
    "backend",
    "afterslowly.runtime.server",
    "afterslowly.runtime.cli",
    "afterslowly.runtime.probe",
    "afterslowly.runtime.legacy_compat",
)


def _collect_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


# ---------------------------------------------------------------------------
# 1. Strict AST DAG & leak-free boundary tests
# ---------------------------------------------------------------------------


def test_runtime_domain_ast_zero_forbidden_imports() -> None:
    for file_path in DOMAIN_FILES:
        assert file_path.is_file(), f"Missing domain file: {file_path}"
        imported = _collect_imports(file_path)
        for mod in imported:
            for forbidden in FORBIDDEN_IMPORT_PREFIXES:
                assert mod != forbidden and not mod.startswith(f"{forbidden}."), (
                    f"{file_path.relative_to(REPO_ROOT)} has forbidden import {mod!r}"
                )
            if file_path.name != "openai_compat.py":
                assert mod != "httpx" and not mod.startswith("httpx."), (
                    f"Only openai_compat.py may import httpx; found in {file_path.name}"
                )

    # Verify task_hub, middleware, and openai_compat never import sibling runtime modules
    for isolated in (
        REPO_ROOT / "afterslowly/runtime/task_hub.py",
        REPO_ROOT / "afterslowly/runtime/middleware.py",
        REPO_ROOT / "afterslowly/runtime/connectors/openai_compat.py",
    ):
        for mod in _collect_imports(isolated):
            assert not mod.startswith("afterslowly.runtime"), (
                f"{isolated.name} must depend only on afterslowly.core; found {mod!r}"
            )


def test_duplex_engine_has_zero_legacy_leaks() -> None:
    src = (REPO_ROOT / "afterslowly/runtime/duplex_engine.py").read_text(encoding="utf-8")
    imported = _collect_imports(REPO_ROOT / "afterslowly/runtime/duplex_engine.py")
    assert "struct" not in imported
    for forbidden_token in (
        "pack_tts_audio_frame",
        "_PROACTIVE_ORDINAL_RE",
        ":thread:",
        "filters_spoken_text",
        "agent.thread_id",
        "已重新连接",
    ):
        assert forbidden_token not in src, f"Legacy leak found in duplex_engine.py: {forbidden_token}"


def test_runtime_package_fresh_import_clean_sys_modules() -> None:
    code = (
        "import sys, afterslowly.runtime; "
        "bad = [m for m in ('fastapi','uvicorn','websockets','mlx','scipy','soundfile','httpx','afterslowly.speech','backend') "
        "if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "assert not bad, bad"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Plugin entry-point registration tests
# ---------------------------------------------------------------------------


def test_openai_compatible_plugin_descriptor_and_registry_discovery() -> None:
    desc = openai_compatible_agent_descriptor()
    assert desc.kind == "agent"
    assert desc.plugin_id == "openai-compatible"
    assert desc.aliases == (
        "openai",
        "openai-compat",
        "openai_compatible",
        "ollama",
        "lmstudio",
        "lm-studio",
        "deepseek",
        "groq",
        "vllm",
        "openrouter",
    )
    assert desc.is_available is not None
    assert desc.is_available().available is True

    registry = PluginRegistry()
    loaded = registry.discover_entry_points(pyproject_path=REPO_ROOT / "pyproject.toml")
    assert loaded >= 1
    for alias in ("openai-compatible", "openai", "openai-compat", "openai_compatible", "ollama", "lmstudio", "deepseek", "groq", "vllm", "openrouter"):
        assert registry.has("agent", alias)

    agent = registry.create(
        "agent",
        "ollama",
        {
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "qwen2.5:7b",
            "provider": "ollama",
            "system_prompt_append": "ignored cleanly by connector factory",
        },
    )
    assert isinstance(agent, OpenAICompatibleAgent)
    assert agent.config.base_url == "http://127.0.0.1:11434/v1"
    assert agent.config.model == "qwen2.5:7b"


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeDialogueAgent(DialogueAgent):
    def __init__(
        self,
        replies: list[list[str]] | None = None,
        *,
        injection_mode: str = "native",
        chunk_delay_s: float = 0.0,
    ) -> None:
        self.model_id = "fake-agent"
        self._loaded = True
        self._replies: list[list[str]] = list(replies or [["Hello there."]])
        self._injection_mode = injection_mode
        self._chunk_delay_s = chunk_delay_s
        self.received_prompts: list[str] = []
        self.received_system_prompt: str | None = None
        self.interruptions: list[str] = []
        self.reset_calls: int = 0
        self.cancelled_turns: int = 0

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            system_prompt_injection=self._injection_mode,  # type: ignore[arg-type]
            interruption_context=False,
            silent_skip=False,
        )

    def set_system_prompt(self, prompt: str | None) -> None:
        self.received_system_prompt = prompt

    async def start(self) -> None:
        self._loaded = True

    def reset_history(self) -> None:
        self.reset_calls += 1

    def record_interruption(self, spoken_text: str) -> None:
        self.interruptions.append(spoken_text)

    async def chat_stream(
        self,
        user_text: str,
        cancel_event: CancelEvent | None = None,
    ) -> AsyncIterator[AgentChunk]:
        self.received_prompts.append(user_text)
        parts = self._replies.pop(0) if self._replies else ["Okay."]
        for part in parts:
            if self._chunk_delay_s > 0:
                await asyncio.sleep(self._chunk_delay_s)
            if is_cancelled(cancel_event):
                self.cancelled_turns += 1
                return
            yield AgentChunk(text=part, is_final=False)
        if is_cancelled(cancel_event):
            self.cancelled_turns += 1
            return
        yield AgentChunk(text="", is_final=True)


class FakeWorkerBackend(WorkerBackend):
    def __init__(self) -> None:
        self.submissions: list[tuple[str, str, str | None]] = []
        self.cancelled_ids: list[str] = []
        self.closed: bool = False
        self._queue: asyncio.Queue[TaskUpdate | None] = asyncio.Queue()

    async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None:
        self.submissions.append((task_id, prompt, cwd))

    async def cancel(self, task_id: str) -> bool:
        self.cancelled_ids.append(task_id)
        return True

    def push_update(self, update: TaskUpdate) -> None:
        self._queue.put_nowait(update)

    def finish_updates(self) -> None:
        self._queue.put_nowait(None)

    async def updates(self) -> AsyncIterator[TaskUpdate]:
        while True:
            item = await self._queue.get()
            if item is None:
                return
            yield item

    async def close(self) -> None:
        self.closed = True
        self._queue.put_nowait(None)


class FakeASRBackend(ASRBackend):
    def __init__(self, partial_text: str = "hel", final_text: str = "hello world") -> None:
        self.model_id = "fake-asr"
        self._loaded = True
        self.partial_text = partial_text
        self.final_text = final_text
        self.buffered_samples: int = 0
        self.final_samples_seen: list[int] = []

    def load(self) -> None:
        self._loaded = True

    def transcribe(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> ASRResult:
        self.final_samples_seen.append(int(pcm_16k.shape[0]))
        return ASRResult(text=self.final_text, is_final=True, latency_ms=2.0)

    def transcribe_chunk(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        is_final: bool = False,
        language: str | None = None,
    ) -> ASRResult:
        self.buffered_samples += int(pcm_16k.shape[0])
        if is_final:
            self.final_samples_seen.append(self.buffered_samples)
            return ASRResult(text=self.final_text, is_final=True, latency_ms=3.0)
        return ASRResult(text=self.partial_text, is_final=False, latency_ms=1.0)

    def reset(self) -> None:
        self.buffered_samples = 0


class ScriptedJevBackend(JevBackend):
    def __init__(self, decisions: list[JevDecision] | None = None) -> None:
        self.model_id = "fake-jev"
        self.step_ms = 160
        self._loaded = True
        self._decisions: list[JevDecision] = list(decisions or [])
        self.reset_count = 0

    def load(self) -> None:
        self._loaded = True

    def step(self, pcm_16k_chunk: np.ndarray, assistant_speaking: bool = False) -> JevDecision:
        if self._decisions:
            return self._decisions.pop(0)
        return JevDecision(turn_complete_prob=0.0, barge_in_prob=0.0, speech_prob=0.0, latency_ms=1.0)

    def reset(self) -> None:
        self.reset_count += 1


class FakeTTSBackend(TTSBackend):
    def __init__(
        self,
        *,
        chunks_per_clause: int = 2,
        chunk_samples: int = 2400,
        chunk_delay_s: float = 0.0,
    ) -> None:
        self.model_id = "fake-tts"
        self.sample_rate = 24000
        self._loaded = True
        self.chunks_per_clause = chunks_per_clause
        self.chunk_samples = chunk_samples
        self.chunk_delay_s = chunk_delay_s
        self.call_count = 0
        self.clauses_seen: list[str] = []

    def load(self) -> None:
        self._loaded = True

    async def synthesize_stream(
        self,
        text_input: TextStreamInput,
        cancel_event: CancelEvent | None = None,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[TTSChunk]:
        self.call_count += 1
        clauses: list[str] = []
        if isinstance(text_input, str):
            clauses.append(text_input)
        elif hasattr(text_input, "__aiter__"):
            async for item in text_input:  # type: ignore[union-attr]
                if is_cancelled(cancel_event):
                    return
                clauses.append(item)
        else:
            clauses.extend(text_input)  # type: ignore[arg-type]

        for clause_idx, clause in enumerate(clauses, start=1):
            self.clauses_seen.append(clause)
            for sub in range(self.chunks_per_clause):
                if self.chunk_delay_s > 0:
                    await asyncio.sleep(self.chunk_delay_s)
                if is_cancelled(cancel_event):
                    return
                yield TTSChunk(
                    samples=np.full(self.chunk_samples, 0.1, dtype=np.float32),
                    sample_rate=self.sample_rate,
                    is_final=(clause_idx == len(clauses) and sub == self.chunks_per_clause - 1),
                    latency_ms=4.0,
                    text_segment=clause,
                    clause_index=clause_idx,
                    is_clause_start=(sub == 0),
                    is_clause_end=(sub == self.chunks_per_clause - 1),
                )


async def _wait_until(predicate: Any, timeout_s: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("Timed out waiting for condition")
        await asyncio.sleep(0.01)


# ---------------------------------------------------------------------------
# 3. VoiceAgentMiddleware tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_voice_middleware_prompt_append_and_worker_guidance() -> None:
    prompt_no_worker = build_voice_system_prompt(system_prompt_append="Speak warmly in Chinese.")
    assert "Speak warmly in Chinese." in prompt_no_worker
    assert "delegate_task" not in prompt_no_worker

    prompt_with_worker = build_voice_system_prompt(
        worker_enabled=True,
        worker_summary="harness=connectors.demo:Worker",
        system_prompt_append="Be concise.",
    )
    for tool in ("delegate_task", "task_status", "task_message", "task_cancel"):
        assert tool in prompt_with_worker
    assert "connectors.demo:Worker" in prompt_with_worker
    assert "Be concise." in prompt_with_worker

    inner = FakeDialogueAgent(injection_mode="native")
    worker_cfg = WorkerAgentConfig(enabled=True, mode="async_delegate", plugin="connectors.demo:Worker")
    mw = VoiceAgentMiddleware(
        inner,
        system_prompt_append="Default to short Chinese replies.",
        worker_agent=worker_cfg,
    )
    assert inner.received_system_prompt is not None
    assert "Default to short Chinese replies." in inner.received_system_prompt
    assert "delegate_task" in inner.received_system_prompt
    assert mw.capabilities.silent_skip is True
    assert mw.capabilities.interruption_context is True


@pytest.mark.asyncio
async def test_voice_middleware_markdown_stripping_silent_guard_and_interruption() -> None:
    inner = FakeDialogueAgent(
        replies=[
            ["## Title\n", "- **Bold** answer with ", "`/tmp/secret.py` ", "and https://example.com done."],
            ["[SI", "LENT]"],
            ["Continuing right after."],
        ],
        injection_mode="preamble",
    )
    mw = VoiceAgentMiddleware(inner, system_prompt_append="Keep it punchy.")

    # Turn 1: preamble injected once + markdown/path/URL stripped in single pass
    out1 = "".join([c.text async for c in mw.chat_stream("Explain this")])
    assert "**" not in out1
    assert "##" not in out1
    assert "https://example.com" not in out1
    assert "/tmp/secret.py" not in out1
    assert "Bold" in out1 and "done." in out1
    assert mw.last_stop_reason == "completed"
    assert "[Voice assistant instructions:" in inner.received_prompts[0]
    assert "Keep it punchy." in inner.received_prompts[0]

    # Turn 2: [SILENT] split across chunks is completely suppressed
    out2 = [c async for c in mw.chat_stream("Okay thanks")]
    assert out2 == []
    assert mw.last_stop_reason == "silent"
    assert "[Voice assistant instructions:" not in inner.received_prompts[1]

    # Turn 3: interruption prefix injected once after record_interruption
    mw.record_interruption("Here is the first part")
    out3 = "".join([c.text async for c in mw.chat_stream("Stop there")])
    assert out3 == "Continuing right after."
    expected_prefix = format_interruption_prefix("Here is the first part")
    assert inner.received_prompts[2].startswith(expected_prefix)
    assert inner.interruptions == ["Here is the first part"]


# ---------------------------------------------------------------------------
# 4. TaskHub tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task_hub_tools_persistence_listeners_and_proactive_reports(tmp_path: Path) -> None:
    worker = FakeWorkerBackend()
    sessions_dir = tmp_path / "sessions"
    hub = TaskHub(worker, sessions_dir=sessions_dir, default_cwd="/repo")

    schema_names = [s["function"]["name"] for s in hub.openai_tools()]
    assert schema_names == ["delegate_task", "task_status", "task_message", "task_cancel"]

    seen_updates: list[TaskUpdate] = []

    async def on_update(upd: TaskUpdate) -> None:
        seen_updates.append(upd)

    hub.add_listener(on_update)
    await hub.start()

    reports: list[ProactiveReport] = []

    async def collect_reports() -> None:
        async for rep in hub.proactive_reports():
            reports.append(rep)

    report_task = asyncio.create_task(collect_reports())

    # 1) delegate_task
    res1 = await hub.delegate_task("Run full test suite", title="Test Suite")
    assert res1["ok"] is True
    tid1 = res1["task_id"]
    assert res1["status"] == "running"
    assert worker.submissions == [(tid1, "Run full test suite", "/repo")]
    assert hub.active_count == 1

    # 2) task_status (single & all)
    st_single = await hub.task_status(tid1)
    assert st_single["ok"] is True
    assert st_single["task"]["title"] == "Test Suite"
    st_all = await hub.task_status()
    assert st_all["active_count"] == 1
    assert len(st_all["tasks"]) == 1

    # 3) Worker asks for input -> triggers listener + ProactiveReport
    worker.push_update(TaskUpdate(tid1, "Test Suite", "needs_input", "Run slow integration tests too?"))
    await _wait_until(lambda: len(reports) == 1)
    assert hub.get_task(tid1).status == "needs_input"  # type: ignore[union-attr]
    assert "Run slow integration tests too?" in (reports[0].text or "")

    # 4) task_message reuses worker.submit(task_id, message)
    msg_res = await hub.task_message(tid1, "Yes, run all of them.")
    assert msg_res["ok"] is True
    assert msg_res["status"] == "running"
    assert worker.submissions[-1] == (tid1, "Yes, run all of them.", "/repo")

    # 5) Worker completes -> triggers listener + ProactiveReport
    worker.push_update(TaskUpdate(tid1, "Test Suite", "done", "All 42 tests passed."))
    await _wait_until(lambda: len(reports) == 2)
    assert hub.get_task(tid1).status == "done"  # type: ignore[union-attr]
    assert hub.active_count == 0
    assert "All 42 tests passed." in (reports[1].text or "")

    # 6) Second task cancelled via task_cancel
    res2 = await hub.execute_tool("delegate_task", json.dumps({"prompt": "Refactor module"}))
    tid2 = res2["task_id"]
    cancel_res = await hub.task_cancel(tid2)
    assert cancel_res == {"ok": True, "task_id": tid2, "cancelled": True, "status": "cancelled"}
    assert worker.cancelled_ids == [tid2]

    # Worker echoing cancelled after user task_cancel must not duplicate proactive report
    worker.push_update(TaskUpdate(tid2, "Refactor module", "cancelled", None))
    await asyncio.sleep(0.05)
    assert len(reports) == 2

    await hub.stop(close_worker=True)
    await asyncio.wait_for(report_task, timeout=1.0)
    assert worker.closed is True

    # Verify listeners saw lifecycle transitions
    assert any(u.task_id == tid1 and u.status == "needs_input" for u in seen_updates)
    assert any(u.task_id == tid1 and u.status == "done" for u in seen_updates)
    assert any(u.task_id == tid2 and u.status == "cancelled" for u in seen_updates)

    # Verify append-only tasks.jsonl persistence
    tasks_file = sessions_dir / "tasks.jsonl"
    assert tasks_file.is_file()
    entries = [json.loads(line) for line in tasks_file.read_text(encoding="utf-8").splitlines()]
    events = [(e["event"], e["task_id"], e["status"]) for e in entries]
    assert ("submitted", tid1, "running") in events
    assert ("update", tid1, "needs_input") in events
    assert ("message", tid1, "running") in events
    assert ("update", tid1, "done") in events
    assert ("cancelled", tid2, "cancelled") in events


@pytest.mark.asyncio
async def test_task_hub_immediate_worker_updates_inside_submit_are_not_clobbered(
    tmp_path: Path,
) -> None:
    class ImmediateWorkerBackend(WorkerBackend):
        def __init__(self) -> None:
            self._queue: asyncio.Queue[TaskUpdate | None] = asyncio.Queue()
            self._calls: dict[str, int] = {}

        async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None:
            count = self._calls.get(task_id, 0) + 1
            self._calls[task_id] = count
            if prompt == "progress":
                self._queue.put_nowait(TaskUpdate(task_id, "Progress Task", "running", "Checking..."))
            elif prompt == "instant_done":
                self._queue.put_nowait(TaskUpdate(task_id, "Fast Task", "done", "Finished instantly."))
            elif prompt == "ask_then_finish" and count == 1:
                self._queue.put_nowait(TaskUpdate(task_id, "Interactive Task", "needs_input", "Proceed?"))
            elif count >= 2:
                self._queue.put_nowait(TaskUpdate(task_id, "Interactive Task", "done", "Proceeded and done."))
            # Yield so _pump_updates() processes the update BEFORE submit() returns.
            await asyncio.sleep(0)

        async def cancel(self, task_id: str) -> bool:
            self._queue.put_nowait(TaskUpdate(task_id, "Progress Task", "cancelled", None))
            await asyncio.sleep(0)
            return True

        async def updates(self) -> AsyncIterator[TaskUpdate]:
            while (item := await self._queue.get()) is not None:
                yield item

        async def close(self) -> None:
            self._queue.put_nowait(None)

    worker = ImmediateWorkerBackend()
    hub = TaskHub(worker, sessions_dir=tmp_path / "sessions")
    seen: list[tuple[str, str, str | None]] = []

    async def listener(upd: TaskUpdate) -> None:
        seen.append((upd.task_id, upd.status, upd.summary))

    hub.add_listener(listener)
    await hub.start()

    # Case 1: immediate running(summary="Checking...") inside submit() must not be overwritten with None
    r1 = await hub.delegate_task("progress", title="Progress Task")
    tid1 = r1["task_id"]
    await _wait_until(lambda: (tid1, "running", "Checking...") in seen)
    t1_events = [(s, m) for tid, s, m in seen if tid == tid1]
    assert t1_events == [("running", None), ("running", "Checking...")]
    assert hub.get_task(tid1).summary == "Checking..."  # type: ignore[union-attr]

    # Immediate cancelled echo inside cancel() produces a single cancelled listener event
    c1 = await hub.task_cancel(tid1)
    assert c1["cancelled"] is True
    await asyncio.sleep(0.02)
    assert [(s, m) for tid, s, m in seen if tid == tid1 and s == "cancelled"] == [
        ("cancelled", "Checking...")
    ]

    # Case 2: immediate done inside delegate_task submit() must not revert to running
    r2 = await hub.delegate_task("instant_done", title="Fast Task")
    tid2 = r2["task_id"]
    await _wait_until(lambda: hub.get_task(tid2).status == "done")  # type: ignore[union-attr]
    t2_events = [(s, m) for tid, s, m in seen if tid == tid2]
    assert t2_events == [("running", None), ("done", "Finished instantly.")]
    assert r2["status"] == "done"
    assert hub.get_task(tid2).summary == "Finished instantly."  # type: ignore[union-attr]

    # Case 3: immediate needs_input -> immediate done inside task_message submit() must not revert
    r3 = await hub.delegate_task("ask_then_finish", title="Interactive Task")
    tid3 = r3["task_id"]
    await _wait_until(lambda: hub.get_task(tid3).status == "needs_input")  # type: ignore[union-attr]
    m3 = await hub.task_message(tid3, "Yes, proceed.")
    await _wait_until(lambda: hub.get_task(tid3).status == "done")  # type: ignore[union-attr]
    t3_events = [(s, m) for tid, s, m in seen if tid == tid3]
    assert t3_events == [
        ("running", None),
        ("needs_input", "Proceed?"),
        ("running", None),
        ("done", "Proceeded and done."),
    ]
    assert m3["status"] == "done"
    assert hub.get_task(tid3).summary == "Proceeded and done."  # type: ignore[union-attr]

    await hub.stop(close_worker=True)


# ---------------------------------------------------------------------------
# 5. OpenAICompatibleAgent tests (streaming, cancel, tool-calling -> TaskHub)
# ---------------------------------------------------------------------------


def _sse_body(events: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(ev)}\n\n" for ev in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


@pytest.mark.asyncio
async def test_openai_compat_streaming_history_health_and_cancel() -> None:
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}]})
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_body(
                [
                    {"choices": [{"delta": {"content": "Hello "}}]},
                    {"choices": [{"delta": {"content": "world!"}}]},
                ]
            ),
        )

    agent = OpenAICompatibleAgent(
        base_url="http://127.0.0.1:8000/v1",
        model="gpt-4o-mini",
        transport=httpx.MockTransport(handler),
    )
    mw = VoiceAgentMiddleware(agent, system_prompt_append="Short answers only.")
    await mw.start()

    health = await mw.health_check()
    assert health.available is True

    text = "".join([c.text async for c in mw.chat_stream("Hi there")])
    assert text == "Hello world!"
    assert len(agent.history) == 2
    assert captured_bodies[0]["messages"][0]["role"] == "system"
    assert "Short answers only." in captured_bodies[0]["messages"][0]["content"]

    # Turn 2 sends prior multi-turn history without lock contention
    text2 = "".join([c.text async for c in mw.chat_stream("Second turn")])
    assert text2 == "Hello world!"
    assert len(agent.history) == 4
    assert [m["role"] for m in captured_bodies[1]["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert captured_bodies[1]["messages"][1]["content"] == "Hi there"
    assert captured_bodies[1]["messages"][2]["content"] == "Hello world!"

    # Record interruption updates history cleanly; reset clears it
    agent.record_interruption("Hello")
    assert agent.history[-1]["content"] == "Hello"
    mw.reset_history()
    assert agent.history == []

    # Cooperative cancellation mid-stream
    class SlowSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield f"data: {json.dumps({'choices': [{'delta': {'content': 'First '}}]})}\n\n".encode()
            await asyncio.sleep(5.0)
            yield f"data: {json.dumps({'choices': [{'delta': {'content': 'Never'}}]})}\n\n".encode()

    slow_agent = OpenAICompatibleAgent(
        base_url="http://127.0.0.1:8000/v1",
        model="gpt-4o-mini",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=SlowSSEStream(),
            )
        ),
    )
    cancel_ev = asyncio.Event()
    collected: list[str] = []
    async for chunk in slow_agent.chat_stream("Tell a story", cancel_event=cancel_ev):
        collected.append(chunk.text)
        cancel_ev.set()
    assert "".join(collected) == "First "
    assert slow_agent.last_stop_reason == "cancelled"
    await mw.close()
    await slow_agent.close()


@pytest.mark.asyncio
async def test_openai_compat_tool_calling_dispatches_to_task_hub(tmp_path: Path) -> None:
    worker = FakeWorkerBackend()
    hub = TaskHub(worker, sessions_dir=tmp_path / "sessions")
    requests_seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append(body)
        if len(requests_seen) == 1:
            # Round 1: pre-tool spoken ack + fragmented streaming tool call
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_body(
                    [
                        {"choices": [{"delta": {"content": "Got it, starting that now. "}}]},
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_1",
                                                "type": "function",
                                                "function": {"name": "delegate_task", "arguments": '{"prompt": '},
                                            }
                                        ]
                                    }
                                }
                            ]
                        },
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "function": {"arguments": '"Build release", "title": "Release"}'},
                                            }
                                        ]
                                    }
                                }
                            ]
                        },
                    ]
                ),
            )
        # Round 2: final spoken confirmation after receiving tool output
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_body(
                [{"choices": [{"delta": {"content": "Release build is running in the background."}}]}]
            ),
        )

    raw_agent = OpenAICompatibleAgent(
        base_url="http://127.0.0.1:8000/v1",
        model="gpt-4o-mini",
        transport=httpx.MockTransport(handler),
    )
    mw = VoiceAgentMiddleware(raw_agent, worker_enabled=True)
    assert hub.attach_to_agent(mw) is True
    assert mw.capabilities.tool_access is True
    assert mw.capabilities.async_delegation is True

    reply = "".join([c.text async for c in mw.chat_stream("Please build the release.")])
    assert "Got it, starting that now." in reply
    assert "Release build is running in the background." in reply

    # Verify worker received the delegated prompt and round 2 received tool result
    assert len(worker.submissions) == 1
    task_id, prompt, _cwd = worker.submissions[0]
    assert prompt == "Build release"
    assert len(requests_seen) == 2
    assert len(requests_seen[0]["tools"]) == 4
    tool_msgs = [m for m in requests_seen[1]["messages"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    tool_payload = json.loads(tool_msgs[0]["content"])
    assert tool_payload["ok"] is True
    assert tool_payload["task_id"] == task_id
    await mw.close()


# ---------------------------------------------------------------------------
# 6. DuplexEngine full-duplex FSM tests
# ---------------------------------------------------------------------------


def _make_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        config_file=tmp_path / "config.json",
        pre_speech_buffer_ms=320,
        proactive_idle_settle_ms=10,
        reconnect_greeting=False,
        thresholds=DuplexThresholds(
            min_speech_ms=160,
            turn_complete_confirm_steps=1,
            barge_in_confirm_steps=1,
            barge_in_grace_ms=0,
            asr_partial_interval_ms=160,
            proactive_idle_grace_ms=10,
        ),
    )


@pytest.mark.asyncio
async def test_duplex_engine_full_turn_subtitle_once_per_clause_playback_done_and_dialogue_log(
    tmp_path: Path,
) -> None:
    events: list[dict[str, Any]] = []
    audio_frames: list[tuple[int, int, int, np.ndarray]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        audio_frames.append((turn_id, seq, sample_rate, samples))

    asr = FakeASRBackend(partial_text="hello", final_text="Hello assistant")
    jev = ScriptedJevBackend(
        [
            # Pre-speech silence frame (preserved in ring buffer)
            JevDecision(0.0, 0.0, 0.05),
            # Speech start -> IDLE -> LISTENING
            JevDecision(0.0, 0.0, 0.90),
            # Turn complete -> LISTENING -> THINKING
            JevDecision(0.95, 0.0, 0.10),
        ]
    )
    # 3 chunks per clause * 12000 samples (500ms each) => 3000ms total audio so playback_done window activates
    tts = FakeTTSBackend(chunks_per_clause=3, chunk_samples=12000)
    raw_agent = FakeDialogueAgent(replies=[["First sentence here. ", "Second sentence done."]])
    agent = VoiceAgentMiddleware(raw_agent)
    sessions_dir = tmp_path / "sessions"

    engine = DuplexEngine(
        asr=asr,
        jev=jev,
        tts=tts,
        agent=agent,
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
        sessions_dir=sessions_dir,
        debug=False,
    )
    await engine.start()

    frame_160ms = np.full(2560, 0.05, dtype=np.float32)
    silence_160ms = np.zeros(2560, dtype=np.float32)
    await engine.ingest_pcm_float32(silence_160ms)
    await engine.ingest_pcm_float32(frame_160ms)
    await engine.ingest_pcm_float32(silence_160ms)
    await engine.drain_audio_queue()

    await _wait_until(lambda: any(e["type"] == "tts_done" for e in events))

    # Pre-speech silence frame was preserved into ASR input (at least 3 frames = 7680 samples)
    assert asr.final_samples_seen and asr.final_samples_seen[0] >= 7680

    # Zero debug telemetry spam when debug=False
    assert not any(e["type"] in ("jev", "metrics") for e in events)

    # Structured on_audio received raw float32 arrays (no <III wire packing!)
    assert len(audio_frames) == 6  # 2 clauses * 3 chunks
    assert all(isinstance(samples, np.ndarray) for _, _, _, samples in audio_frames)
    assert [seq for _, seq, _, _ in audio_frames] == [1, 2, 3, 4, 5, 6]

    # Subtitle emitted STRICTLY ONCE per clause, bound to first audio chunk seq of each clause
    subtitles = [e for e in events if e["type"] == "subtitle"]
    assert len(subtitles) == 2
    assert subtitles[0]["clause_id"] == 1 and subtitles[0]["seq"] == 1
    assert subtitles[0]["text"] == "First sentence here."
    assert subtitles[1]["clause_id"] == 2 and subtitles[1]["seq"] == 4
    assert subtitles[1]["text"] == "Second sentence done."

    # Transcripts emitted cleanly for user and assistant
    user_finals = [e for e in events if e["type"] == "transcript" and e["role"] == "user" and e["final"]]
    asst_finals = [e for e in events if e["type"] == "transcript" and e["role"] == "assistant" and e["final"]]
    assert user_finals[0]["text"] == "Hello assistant"
    assert asst_finals[0]["text"] == "First sentence here. Second sentence done."

    # Still SPEAKING during playback tail window; stale turn_id ignored; active turn_id closes to IDLE
    assert engine.state == DuplexState.SPEAKING
    turn_id = engine.turn_id
    await engine.notify_playback_done(turn_id + 99)
    assert engine.state == DuplexState.SPEAKING
    await engine.notify_playback_done(turn_id)
    assert engine.state == DuplexState.IDLE

    # dialogue.jsonl recorded the completed turn
    dialogue_file = sessions_dir / "dialogue.jsonl"
    assert dialogue_file.is_file()
    rows = [json.loads(line) for line in dialogue_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["user"] == "Hello assistant"
    assert rows[0]["assistant"] == "First sentence here. Second sentence done."
    assert rows[0]["proactive"] is False

    await engine.stop()


@pytest.mark.asyncio
async def test_duplex_engine_barge_in_cancels_preserves_prespeech_and_reports_interruption(
    tmp_path: Path,
) -> None:
    events: list[dict[str, Any]] = []
    audio_frames: list[tuple[int, int, int, np.ndarray]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        audio_frames.append((turn_id, seq, sample_rate, samples))

    class BargeInJev(JevBackend):
        model_id = "barge-jev"
        step_ms = 160

        def __init__(self) -> None:
            self._loaded = True
            self._speaking_decisions = [
                # Backchannel while speaking -> MUST NOT interrupt
                JevDecision(0.0, 0.90, 0.90, is_backchannel=True),
                # Pre-barge speech frame (below barge threshold, captured in candidate buffer)
                JevDecision(0.0, 0.20, 0.80, is_backchannel=False),
                # Genuine barge-in frame -> cancels active turn & transitions INTERRUPTED -> LISTENING
                JevDecision(0.0, 0.95, 0.95, is_backchannel=False),
            ]

        def load(self) -> None:
            self._loaded = True

        def step(self, pcm_16k_chunk: np.ndarray, assistant_speaking: bool = False) -> JevDecision:
            if assistant_speaking and self._speaking_decisions:
                return self._speaking_decisions.pop(0)
            rms = float(np.sqrt(np.mean(np.square(pcm_16k_chunk))))
            if rms < 0.01:
                return JevDecision(0.95, 0.0, 0.05, is_backchannel=False)
            return JevDecision(0.0, 0.0, 0.85, is_backchannel=False)

        def reset(self) -> None:
            pass

    asr = FakeASRBackend(final_text="Wait stop")
    jev = BargeInJev()
    tts = FakeTTSBackend(chunks_per_clause=4, chunk_samples=4800, chunk_delay_s=0.05)
    raw_agent = FakeDialogueAgent(
        replies=[
            ["First spoken sentence. ", "Second sentence that should be cut off."],
            ["Okay, stopping now."],
        ]
    )
    agent = VoiceAgentMiddleware(raw_agent)

    engine = DuplexEngine(
        asr=asr,
        jev=jev,
        tts=tts,
        agent=agent,
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()

    await engine.inject_text("Tell me a long story")
    await _wait_until(lambda: engine.state == DuplexState.SPEAKING and len(audio_frames) >= 1)

    loud_160ms = np.full(2560, 0.08, dtype=np.float32)
    # 1) Backchannel ignored
    await engine.ingest_pcm_float32(loud_160ms)
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.SPEAKING
    assert not any(e["type"] == "audio_clear" for e in events)

    # 2) Candidate speech + genuine barge-in
    await engine.ingest_pcm_float32(loud_160ms)
    await engine.ingest_pcm_float32(loud_160ms)
    await engine.drain_audio_queue()

    assert any(e["type"] == "audio_clear" for e in events)
    states = [e["state"] for e in events if e["type"] == "state"]
    assert "interrupted" in states
    assert engine.state == DuplexState.LISTENING
    # Pre-barge speech frames preserved into LISTENING utterance (>= 2 frames = 5120 samples)
    assert engine._utterance_samples >= 5120

    # 3) Finalize interrupting turn -> middleware injects interruption context into next prompt
    await engine.ingest_pcm_float32(np.zeros(2560, dtype=np.float32))
    await engine.drain_audio_queue()
    await _wait_until(lambda: len(raw_agent.received_prompts) >= 2)
    assert "[Voice context: The user interrupted your previous reply after hearing:" in raw_agent.received_prompts[1]
    assert "First spoken sentence." in raw_agent.received_prompts[1]

    await engine.stop()


@pytest.mark.asyncio
async def test_duplex_engine_silent_skip_avoids_tts_and_speaking(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []
    audio_frames: list[Any] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        audio_frames.append((turn_id, seq, sample_rate, samples))

    tts = FakeTTSBackend()
    raw_agent = FakeDialogueAgent(replies=[["[SILENT]"]])
    agent = VoiceAgentMiddleware(raw_agent)
    sessions_dir = tmp_path / "sessions"

    engine = DuplexEngine(
        asr=FakeASRBackend(),
        jev=ScriptedJevBackend(),
        tts=tts,
        agent=agent,
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
        sessions_dir=sessions_dir,
    )
    await engine.start()

    await engine.inject_text("okay got it")
    await _wait_until(
        lambda: any(e["type"] == "state" and e["state"] == "idle" and e["reason"] == "silent" for e in events)
    )

    assert tts.call_count == 0
    assert audio_frames == []
    assert not any(e["type"] in ("subtitle", "tts_done") for e in events)
    assert not any(e["type"] == "state" and e["state"] == "speaking" for e in events)
    assert not (sessions_dir / "dialogue.jsonl").exists()
    await engine.stop()


@pytest.mark.asyncio
async def test_duplex_engine_proactive_delivery_from_task_hub(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []
    audio_frames: list[tuple[int, int, int, np.ndarray]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        audio_frames.append((turn_id, seq, sample_rate, samples))

    worker = FakeWorkerBackend()
    sessions_dir = tmp_path / "sessions"
    hub = TaskHub(worker, sessions_dir=sessions_dir)
    tts = FakeTTSBackend(chunks_per_clause=1, chunk_samples=480)
    agent = VoiceAgentMiddleware(FakeDialogueAgent())

    engine = DuplexEngine(
        asr=FakeASRBackend(),
        jev=ScriptedJevBackend(),
        tts=tts,
        agent=agent,
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
        task_hub=hub,
        sessions_dir=sessions_dir,
    )
    await hub.start()
    await engine.start()

    res = await hub.delegate_task("Deploy staging", title="Staging Deploy")
    tid = res["task_id"]
    worker.push_update(TaskUpdate(tid, "Staging Deploy", "done", "Staging is live."))

    await _wait_until(lambda: any(e["type"] == "tts_done" for e in events))
    await _wait_until(lambda: engine.state == DuplexState.IDLE)

    # Verify v1 `task` events emitted for both running & done
    task_events = [e for e in events if e["type"] == "task"]
    assert any(e["task_id"] == tid and e["status"] == "running" for e in task_events)
    assert any(
        e["task_id"] == tid and e["status"] == "done" and e.get("summary") == "Staging is live."
        for e in task_events
    )

    # Verify proactive report was spoken via TTS and logged to dialogue.jsonl
    assert len(audio_frames) >= 1
    subtitles = [e for e in events if e["type"] == "subtitle"]
    assert any("Staging Deploy finished." in s["text"] for s in subtitles)

    rows = [json.loads(line) for line in (sessions_dir / "dialogue.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["proactive"] is True
    assert "Staging is live." in rows[0]["assistant"]

    await engine.stop()
    await hub.stop(close_worker=True)


@pytest.mark.asyncio
async def test_duplex_engine_debug_mode_emits_jev_and_metrics(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    engine = DuplexEngine(
        asr=FakeASRBackend(),
        jev=ScriptedJevBackend([JevDecision(0.0, 0.0, 0.1)]),
        tts=FakeTTSBackend(chunks_per_clause=1, chunk_samples=480),
        agent=VoiceAgentMiddleware(FakeDialogueAgent(replies=[["Debug reply."]])),
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
        debug=True,
    )
    await engine.start()
    await engine.ingest_pcm_float32(np.zeros(2560, dtype=np.float32))
    await engine.drain_audio_queue()
    await engine.inject_text("ping")
    await _wait_until(lambda: any(e["type"] == "tts_done" for e in events))

    assert any(e["type"] == "jev" for e in events)
    assert any(e["type"] == "metrics" for e in events)
    await engine.stop()


@pytest.mark.asyncio
async def test_voice_middleware_and_duplex_engine_agent_task_updates(tmp_path: Path) -> None:
    # Default DialogueAgent & VoiceAgentMiddleware return None
    plain_inner = FakeDialogueAgent()
    assert plain_inner.task_updates() is None
    assert VoiceAgentMiddleware(plain_inner).task_updates() is None

    class TaskStreamingAgent(FakeDialogueAgent):
        def __init__(self) -> None:
            super().__init__()
            self._task_queue: asyncio.Queue[TaskUpdate | None] = asyncio.Queue()
            self.task_stream_closed: bool = False

        def push_task(self, update: TaskUpdate) -> None:
            self._task_queue.put_nowait(update)

        async def task_updates(self) -> AsyncIterator[TaskUpdate]:
            try:
                while True:
                    item = await self._task_queue.get()
                    if item is None:
                        return
                    yield item
            finally:
                self.task_stream_closed = True

    # 1. Direct forwarding check through VoiceAgentMiddleware
    direct_inner = TaskStreamingAgent()
    direct_mw = VoiceAgentMiddleware(direct_inner)
    direct_stream = direct_mw.task_updates()
    assert direct_stream is not None
    direct_inner.push_task(TaskUpdate("fwd-1", "Direct check", "running"))
    first_item = await direct_stream.__anext__()
    assert first_item == TaskUpdate("fwd-1", "Direct check", "running")
    await direct_stream.aclose()  # type: ignore[attr-defined]
    assert direct_inner.task_stream_closed is True

    # 2. End-to-end DuplexEngine pump (no TaskHub) + active_agent_task_ids + clean stop()
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    inner = TaskStreamingAgent()
    mw = VoiceAgentMiddleware(inner)
    engine = DuplexEngine(
        asr=FakeASRBackend(),
        jev=ScriptedJevBackend(),
        tts=FakeTTSBackend(chunks_per_clause=1, chunk_samples=480),
        agent=mw,
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()
    assert engine.active_agent_task_ids == frozenset()

    inner.push_task(TaskUpdate("t-1", "Compile release", "running"))
    await _wait_until(lambda: len([e for e in events if e["type"] == "task"]) == 1)
    assert events[-1] == {
        "type": "task",
        "task_id": "t-1",
        "title": "Compile release",
        "status": "running",
    }
    assert engine.active_agent_task_ids == frozenset({"t-1"})

    inner.push_task(TaskUpdate("t-1", "Compile release", "needs_input", "Enable LTO?"))
    await _wait_until(lambda: len([e for e in events if e["type"] == "task"]) == 2)
    assert events[-1] == {
        "type": "task",
        "task_id": "t-1",
        "title": "Compile release",
        "status": "needs_input",
        "summary": "Enable LTO?",
    }
    assert engine.active_agent_task_ids == frozenset({"t-1"})

    inner.push_task(TaskUpdate("t-1", "Compile release", "done", "Release binary ready."))
    await _wait_until(lambda: len([e for e in events if e["type"] == "task"]) == 3)
    assert events[-1] == {
        "type": "task",
        "task_id": "t-1",
        "title": "Compile release",
        "status": "done",
        "summary": "Release binary ready.",
    }
    assert engine.active_agent_task_ids == frozenset()

    await engine.stop()
    assert inner.task_stream_closed is True
    assert engine.active_agent_task_ids == frozenset()


@pytest.mark.asyncio
async def test_openai_compat_compresses_http_and_connect_errors() -> None:
    # 1. HTTP 401 with verbose nested JSON -> crisp 1-line OpenAICompatibleAuthError
    verbose_401 = json.dumps(
        {
            "error": {
                "message": "Incorrect API key provided: sk-xxx***yyy. You can find your API key at https://platform.openai.com/account/api-keys.",
                "type": "invalid_request_error",
                "param": None,
                "code": "invalid_api_key",
            }
        }
    )

    def handler_401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, content=verbose_401.encode("utf-8"))

    agent_401 = OpenAICompatibleAgent(
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        api_key="sk-fake",
        api_key_env="OPENAI_API_KEY",
        transport=httpx.MockTransport(handler_401),
    )
    await agent_401.start()
    h401 = await agent_401.health_check()
    assert h401.available is False
    assert h401.reason == "auth_required"
    assert h401.hint and "HTTP 401" in h401.hint and "OPENAI_API_KEY" in h401.hint
    assert "{" not in h401.hint and "\n" not in h401.hint

    with pytest.raises(OpenAICompatibleAuthError) as exc_401:
        async for _ in agent_401.chat_stream("hello"):
            pass
    msg_401 = str(exc_401.value)
    assert "HTTP 401" in msg_401 and "OPENAI_API_KEY" in msg_401
    assert "{" not in msg_401 and "\n" not in msg_401
    await agent_401.close()

    # 2. HTTP 429 -> clean 1-line rate limit message
    agent_429 = OpenAICompatibleAgent(
        base_url="http://127.0.0.1:8000/v1",
        model="gpt-4o-mini",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                429,
                json={"error": {"message": "Rate limit reached for requests", "code": "rate_limit_exceeded"}},
            )
        ),
    )
    await agent_429.start()
    with pytest.raises(OpenAICompatibleError) as exc_429:
        async for _ in agent_429.chat_stream("hello"):
            pass
    msg_429 = str(exc_429.value)
    assert "HTTP 429" in msg_429 and "Rate limit" in msg_429
    assert "{" not in msg_429 and "\n" not in msg_429
    await agent_429.close()

    # 3. ConnectError -> clean 1-line unreachable message
    def handler_conn(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("All connection attempts failed", request=request)

    agent_conn = OpenAICompatibleAgent(
        base_url="http://127.0.0.1:11434/v1",
        model="qwen2.5:7b",
        transport=httpx.MockTransport(handler_conn),
    )
    await agent_conn.start()
    h_conn = await agent_conn.health_check()
    assert h_conn.available is False
    assert h_conn.reason == "server_unreachable"
    assert h_conn.hint and "127.0.0.1:11434/v1" in h_conn.hint and "\n" not in h_conn.hint

    with pytest.raises(OpenAICompatibleError) as exc_conn:
        async for _ in agent_conn.chat_stream("hello"):
            pass
    msg_conn = str(exc_conn.value)
    assert "127.0.0.1:11434/v1" in msg_conn and "connect" in msg_conn.lower()
    assert "\n" not in msg_conn
    await agent_conn.close()


@pytest.mark.asyncio
async def test_duplex_engine_cancel_speaking_preserves_history(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []
    audio_frames: list[Any] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        audio_frames.append((turn_id, seq, sample_rate, samples))

    raw_agent = FakeDialogueAgent(
        replies=[["First spoken sentence. ", "Second sentence that gets cancelled."]]
    )
    agent = VoiceAgentMiddleware(raw_agent)
    tts = FakeTTSBackend(chunks_per_clause=4, chunk_samples=4800, chunk_delay_s=0.05)

    engine = DuplexEngine(
        asr=FakeASRBackend(),
        jev=ScriptedJevBackend(),
        tts=tts,
        agent=agent,
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()
    await engine.inject_text("Tell me something long")
    await _wait_until(lambda: engine.state == DuplexState.SPEAKING and len(audio_frames) >= 1)

    await engine.cancel_speaking()

    assert engine.state == DuplexState.IDLE
    assert raw_agent.reset_calls == 0  # MUST NOT wipe conversation history
    assert any(e["type"] == "audio_clear" and e.get("reason") == "cancel" for e in events)
    assert any(
        e["type"] == "state" and e.get("state") == "idle" and e.get("reason") == "cancel"
        for e in events
    )
    await engine.stop()


@pytest.mark.asyncio
async def test_duplex_engine_throttles_audio_loop_errors_with_remote_url(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    class _FailingRemoteJev(JevBackend):
        model_id = "remote-jev"
        step_ms = 160
        base_url = "http://192.168.1.99:8766"

        def __init__(self) -> None:
            self._loaded = True
            self.err_msg = "Connection refused"

        def load(self) -> None:
            self._loaded = True

        def step(self, pcm_16k_chunk: np.ndarray, assistant_speaking: bool = False) -> JevDecision:
            raise RuntimeError(self.err_msg)

        def reset(self) -> None:
            pass

    jev = _FailingRemoteJev()
    cfg = _make_config(tmp_path)
    cfg.backends.remote_url = "http://192.168.1.99:8766"

    engine = DuplexEngine(
        asr=FakeASRBackend(),
        jev=jev,
        tts=FakeTTSBackend(),
        agent=VoiceAgentMiddleware(FakeDialogueAgent()),
        config=cfg,
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()

    frame = np.zeros(2560, dtype=np.float32)
    # Feed 6 failing frames rapidly (simulating 6/sec LAN outage)
    for _ in range(6):
        await engine.ingest_pcm_float32(frame)
    await engine.drain_audio_queue()

    audio_errs = [e for e in events if e["type"] == "error" and e["code"] == "AUDIO_LOOP_ERROR"]
    assert len(audio_errs) == 1
    assert "http://192.168.1.99:8766" in audio_errs[0]["message"]

    # After throttle window (>5s) expires, the next identical error is emitted again
    engine._last_audio_error_ts -= 6.0
    await engine.ingest_pcm_float32(frame)
    await engine.drain_audio_queue()
    audio_errs = [e for e in events if e["type"] == "error" and e["code"] == "AUDIO_LOOP_ERROR"]
    assert len(audio_errs) == 2

    # A different error message bypasses the identical-error throttle immediately
    jev.err_msg = "HTTP 503 Service Unavailable"
    await engine.ingest_pcm_float32(frame)
    await engine.drain_audio_queue()
    audio_errs = [e for e in events if e["type"] == "error" and e["code"] == "AUDIO_LOOP_ERROR"]
    assert len(audio_errs) == 3
    assert "503" in audio_errs[-1]["message"]

    await engine.stop()
