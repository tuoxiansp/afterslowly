"""Comprehensive unit & integration tests for Wave 2 `afterslowly.runtime` domain layer."""

from __future__ import annotations

import ast
import asyncio
from collections.abc import AsyncIterator
import gc
import json
import logging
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
    ASRCapabilities,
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
from afterslowly.runtime.middleware import (
    build_self_control_prompt,
    resolve_cli_invocation,
)
from afterslowly.runtime.connectors.openai_compat import (
    OpenAICompatibleAgent,
    OpenAICompatibleAuthError,
    OpenAICompatibleConfig,
    OpenAICompatibleError,
    _anext_or_cancel,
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

    # Case 4: task_message can reuse a completed (`done`) session to preserve context,
    #         while cancelled sessions are rejected cleanly.
    m_reuse = await hub.task_message(tid3, "Follow-up on the same task.")
    assert m_reuse["ok"] is True
    assert m_reuse["task_id"] == tid3
    await _wait_until(lambda: hub.get_task(tid3).status == "done")  # type: ignore[union-attr]

    r_cancel = await hub.delegate_task("stay_running", title="Cancelled Session")
    tid_cancel = r_cancel["task_id"]
    cancel_res = await hub.task_cancel(tid_cancel)
    assert cancel_res["ok"] is True
    m_cancelled = await hub.task_message(tid_cancel, "Try messaging cancelled.")
    assert m_cancelled["ok"] is False
    assert m_cancelled["error"] == "task_cancelled"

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


# ---------------------------------------------------------------------------
# 7. Phase P0 runtime regressions: streaming ASR epoch/cursor, capabilities,
#    anti-false-barge-in, short_speech_timeout, unsent bounds, turn_metrics,
#    and OpenAI-compat extra_body + zero pending-task leak on cancel
# ---------------------------------------------------------------------------


class _RecordingASRBackend(ASRBackend):
    """Programmable ASR double that tracks exact chunk boundaries, resets, and capabilities."""

    def __init__(
        self,
        *,
        supports_streaming: bool = True,
        internal_empty_fallback: bool = False,
        partial_text: str = "part",
        final_text: str = "final ok",
        fallback_text: str = "fallback ok",
        attr_supports_streaming: bool | None = None,
    ) -> None:
        self.model_id = "recording-asr"
        self._loaded = True
        self._caps = ASRCapabilities(
            supports_streaming=supports_streaming,
            supports_language_hint=True,
            internal_empty_fallback=internal_empty_fallback,
        )
        # Allow testing single-source-of-truth (capabilities beats raw attribute)
        self.supports_streaming = (
            supports_streaming if attr_supports_streaming is None else attr_supports_streaming
        )
        self.partial_text = partial_text
        self.final_text = final_text
        self.fallback_text = fallback_text

        self.reset_calls: int = 0
        self.transcribe_calls: list[np.ndarray] = []
        self.chunk_calls: list[tuple[np.ndarray, bool]] = []
        self._stream_chunks: list[np.ndarray] = []
        self.final_reconstructed: list[np.ndarray] = []

        self.fail_next_partial: bool = False
        self.partial_started: asyncio.Event | None = None
        self.partial_release: asyncio.Event | None = None

    @property
    def capabilities(self) -> ASRCapabilities:
        return self._caps

    def load(self) -> None:
        self._loaded = True

    def reset(self) -> None:
        self.reset_calls += 1
        self._stream_chunks.clear()

    async def areset(self) -> None:
        self.reset()

    def transcribe(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> ASRResult:
        arr = np.array(pcm_16k, dtype=np.float32, copy=True)
        self.transcribe_calls.append(arr)
        return ASRResult(text=self.fallback_text, is_final=True, latency_ms=2.0)

    async def atranscribe(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> ASRResult:
        return self.transcribe(pcm_16k, sample_rate=sample_rate, language=language)

    def transcribe_chunk(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        is_final: bool = False,
        language: str | None = None,
    ) -> ASRResult:
        arr = np.array(pcm_16k, dtype=np.float32, copy=True)
        self.chunk_calls.append((arr, is_final))
        if arr.size > 0:
            self._stream_chunks.append(arr)
        if is_final:
            joined = (
                np.concatenate(self._stream_chunks)
                if self._stream_chunks
                else np.empty(0, dtype=np.float32)
            )
            self.final_reconstructed.append(joined)
            return ASRResult(text=self.final_text, is_final=True, latency_ms=3.0)
        return ASRResult(text=self.partial_text, is_final=False, latency_ms=1.0)

    async def atranscribe_chunk(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        is_final: bool = False,
        language: str | None = None,
    ) -> ASRResult:
        if not is_final:
            if self.partial_started is not None:
                self.partial_started.set()
            if self.partial_release is not None:
                await self.partial_release.wait()
            if self.fail_next_partial:
                self.fail_next_partial = False
                raise RuntimeError("transient partial failure")
        return self.transcribe_chunk(
            pcm_16k, sample_rate=sample_rate, is_final=is_final, language=language
        )


def _tagged_frame(tag: float, n: int = 2560) -> np.ndarray:
    """Create a 160ms PCM frame with distinct sample values for exact audio continuity checks."""
    return np.full(n, tag, dtype=np.float32)


@pytest.mark.asyncio
async def test_streaming_asr_epoch_and_inlock_cursor_all_race_paths(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    asr = _RecordingASRBackend(supports_streaming=True, partial_text="hel", final_text="hello")
    jev = ScriptedJevBackend(
        [
            # Turn 1: IDLE -> LISTENING (frame 1), partial on frame 2, finalize on frame 3
            JevDecision(0.0, 0.0, 0.90),
            JevDecision(0.0, 0.0, 0.90),
            JevDecision(0.95, 0.0, 0.05),
        ]
    )
    cfg = AppConfig(
        config_file=tmp_path / "config.json",
        pre_speech_buffer_ms=160,
        reconnect_greeting=False,
        thresholds=DuplexThresholds(
            min_speech_ms=160,
            turn_complete_confirm_steps=1,
            asr_partial_interval_ms=160,
            barge_in_grace_ms=0,
        ),
    )
    engine = DuplexEngine(
        asr=asr,
        jev=jev,
        tts=FakeTTSBackend(chunks_per_clause=1, chunk_samples=480),
        agent=VoiceAgentMiddleware(FakeDialogueAgent(replies=[["Reply one."], ["Reply two."]])),
        config=cfg,
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()
    assert not hasattr(engine, "_asr_pending_chunks")
    assert (engine._asr_stream_epoch, engine._asr_fed_samples) == (-1, 0)

    # --- Path 1: Normal partial + final (exact zero-drop / zero-dup audio continuity) ---
    f1 = _tagged_frame(0.05)
    f2 = _tagged_frame(0.06)
    f3 = _tagged_frame(0.01)
    await engine.ingest_pcm_float32(f1)
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.LISTENING
    await engine.ingest_pcm_float32(f2)
    await engine.drain_audio_queue()
    # Wait for partial ASR on [f1, f2] to finish
    await _wait_until(lambda: len(asr.chunk_calls) == 1)
    assert asr.chunk_calls[0][1] is False
    assert np.array_equal(asr.chunk_calls[0][0], np.concatenate([f1, f2]))
    assert engine._asr_fed_samples == 5120

    # Finalize on f3: terminal check runs BEFORE _schedule_partial_asr so NO extra partial fires!
    await engine.ingest_pcm_float32(f3)
    await engine.drain_audio_queue()
    await _wait_until(lambda: any(e["type"] == "tts_done" for e in events))
    await _wait_until(lambda: engine.state == DuplexState.IDLE)

    assert len(asr.chunk_calls) == 2
    assert asr.chunk_calls[1][1] is True
    assert np.array_equal(asr.chunk_calls[1][0], f3)
    assert np.array_equal(asr.final_reconstructed[-1], np.concatenate([f1, f2, f3]))
    # After finalization, cursor was reset to (-1, 0)
    assert (engine._asr_stream_epoch, engine._asr_fed_samples) == (-1, 0)

    # --- Path 2: Partial fails mid-call -> resets cursor (-1, 0) -> final replays full_audio[0:] ---
    asr.chunk_calls.clear()
    asr.final_reconstructed.clear()
    asr.fail_next_partial = True
    jev._decisions.extend(
        [
            JevDecision(0.0, 0.0, 0.90),  # IDLE -> LISTENING (f4)
            JevDecision(0.0, 0.0, 0.90),  # partial fails (f5)
            JevDecision(0.95, 0.0, 0.05),  # finalize (f6)
        ]
    )
    f4, f5, f6 = _tagged_frame(0.07), _tagged_frame(0.08), _tagged_frame(0.02)
    await engine.ingest_pcm_float32(f4)
    await engine.drain_audio_queue()
    await engine.ingest_pcm_float32(f5)
    await engine.drain_audio_queue()
    await _wait_until(lambda: any(e["type"] == "error" and e["code"] == "ASR_PARTIAL_ERROR" for e in events))
    assert (engine._asr_stream_epoch, engine._asr_fed_samples) == (-1, 0)

    resets_before_final = asr.reset_calls
    await engine.ingest_pcm_float32(f6)
    await engine.drain_audio_queue()
    await _wait_until(lambda: len(asr.final_reconstructed) == 1)
    await _wait_until(lambda: engine.state == DuplexState.IDLE)

    assert asr.reset_calls >= resets_before_final + 2  # pre-final reset + finally reset
    assert len(asr.chunk_calls) == 1 and asr.chunk_calls[0][1] is True
    assert np.array_equal(asr.chunk_calls[0][0], np.concatenate([f4, f5, f6]))
    assert np.array_equal(asr.final_reconstructed[0], np.concatenate([f4, f5, f6]))

    # --- Path 3: Stale partial from old epoch acquires _asr_lock AFTER epoch bump -> no-op ---
    asr.chunk_calls.clear()
    resets_before_stale = asr.reset_calls
    stale_epoch = engine._listening_epoch
    engine._reset_listening_buffers()  # bumps _listening_epoch
    await engine._run_partial_asr(stale_epoch, (f1,))
    assert asr.chunk_calls == []
    assert asr.reset_calls == resets_before_stale

    # --- Path 4: Cancelled old final MUST NOT clobber newer epoch E+1's live streaming cursor ---
    new_epoch = engine._listening_epoch
    old_epoch = new_epoch - 1
    engine._state = DuplexState.LISTENING
    engine._asr_stream_epoch = new_epoch
    engine._asr_fed_samples = 2560
    resets_before_cancelled = asr.reset_calls
    stale_cancel = asyncio.Event()
    stale_cancel.set()
    await engine._run_asr_then_response(
        turn_id=engine._turn_id,
        listening_epoch=old_epoch,
        full_audio=f1,
        cancel_event=stale_cancel,
        turn_trigger_ts=0.0,
    )
    assert asr.reset_calls == resets_before_cancelled
    assert (engine._asr_stream_epoch, engine._asr_fed_samples) == (new_epoch, 2560)

    # --- Path 5: Cancelled old final whose OWN epoch owns stream DOES reset & clear (-1, 0) ---
    await engine._run_asr_then_response(
        turn_id=engine._turn_id,
        listening_epoch=new_epoch,
        full_audio=f1,
        cancel_event=stale_cancel,
        turn_trigger_ts=0.0,
    )
    assert asr.reset_calls == resets_before_cancelled + 1
    assert (engine._asr_stream_epoch, engine._asr_fed_samples) == (-1, 0)

    # --- Path 6: reset() clears cursor to (-1, 0) under _asr_lock ---
    engine._asr_stream_epoch = 99
    engine._asr_fed_samples = 1234
    await engine.reset(reset_history=False)
    assert (engine._asr_stream_epoch, engine._asr_fed_samples) == (-1, 0)

    await engine.stop()


@pytest.mark.asyncio
async def test_non_streaming_asr_skips_partial_single_transcribe_zero_retry_and_uses_capabilities(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    # Deliberately set raw attr supports_streaming=True while capabilities.supports_streaming=False
    # to prove DuplexEngine uses self.asr.capabilities as the single source of truth!
    asr = _RecordingASRBackend(
        supports_streaming=False,
        internal_empty_fallback=False,
        fallback_text="",
        attr_supports_streaming=True,
    )
    jev = ScriptedJevBackend(
        [
            JevDecision(0.0, 0.0, 0.90),  # IDLE -> LISTENING
            JevDecision(0.0, 0.0, 0.90),  # would trigger partial if streaming
            JevDecision(0.95, 0.0, 0.05),  # finalize -> empty transcript
        ]
    )
    cfg = AppConfig(
        config_file=tmp_path / "config.json",
        pre_speech_buffer_ms=160,
        reconnect_greeting=False,
        thresholds=DuplexThresholds(
            min_speech_ms=160,
            turn_complete_confirm_steps=1,
            asr_partial_interval_ms=160,
        ),
    )
    engine = DuplexEngine(
        asr=asr,
        jev=jev,
        tts=FakeTTSBackend(),
        agent=VoiceAgentMiddleware(FakeDialogueAgent()),
        config=cfg,
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()
    resets_after_start = asr.reset_calls

    with caplog.at_level(logging.INFO, logger="afterslowly.runtime.duplex_engine"):
        for val in (0.05, 0.06, 0.0):
            await engine.ingest_pcm_float32(_tagged_frame(val))
        await engine.drain_audio_queue()
        await _wait_until(
            lambda: any(
                e["type"] == "state" and e["state"] == "idle" and e["reason"] == "empty_transcript"
                for e in events
            )
        )

    # Zero partial chunks, zero areset during turn, single atranscribe(full_audio), zero fallback retry
    assert asr.chunk_calls == []
    assert asr.reset_calls == resets_after_start
    assert len(asr.transcribe_calls) == 1
    assert asr.transcribe_calls[0].size == 2560 * 3
    assert any(
        "turn_metrics" in rec.message
        and "outcome=empty_transcript" in rec.message
        and "asr_fallback=False" in rec.message
        for rec in caplog.records
    )

    # Also verify _seed_listening_from_frames (L1046) skips partial ASR when not supports_streaming
    await engine._seed_listening_from_frames([_tagged_frame(0.05)], reason="barge_in_listening")
    await asyncio.sleep(0.02)
    assert asr.chunk_calls == []
    assert engine._asr_partial_task is None

    await engine.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("internal_empty_fallback", [False, True])
async def test_streaming_asr_internal_empty_fallback_both_paths(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    internal_empty_fallback: bool,
) -> None:
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    asr = _RecordingASRBackend(
        supports_streaming=True,
        internal_empty_fallback=internal_empty_fallback,
        final_text="",
        fallback_text="rescued transcript",
    )
    jev = ScriptedJevBackend(
        [
            JevDecision(0.0, 0.0, 0.90),
            JevDecision(0.95, 0.0, 0.05),
        ]
    )
    engine = DuplexEngine(
        asr=asr,
        jev=jev,
        tts=FakeTTSBackend(chunks_per_clause=1, chunk_samples=480),
        agent=VoiceAgentMiddleware(FakeDialogueAgent(replies=[["Got it."]])),
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()

    with caplog.at_level(logging.INFO, logger="afterslowly.runtime.duplex_engine"):
        await engine.ingest_pcm_float32(_tagged_frame(0.05))
        await engine.ingest_pcm_float32(_tagged_frame(0.0))
        await engine.drain_audio_queue()

        if internal_empty_fallback:
            await _wait_until(
                lambda: any(
                    e["type"] == "state" and e["state"] == "idle" and e["reason"] == "empty_transcript"
                    for e in events
                )
            )
            assert len(asr.transcribe_calls) == 0
            assert any(
                "turn_metrics" in rec.message
                and "outcome=empty_transcript" in rec.message
                and "asr_fallback=False" in rec.message
                for rec in caplog.records
            )
        else:
            await _wait_until(lambda: any(e["type"] == "tts_done" for e in events))
            await _wait_until(lambda: engine.state == DuplexState.IDLE)
            assert len(asr.transcribe_calls) == 1
            assert any(
                e["type"] == "transcript" and e["role"] == "user" and e["text"] == "rescued transcript"
                for e in events
            )
            assert any(
                "turn_metrics" in rec.message
                and "outcome=completed" in rec.message
                and "asr_fallback=True" in rec.message
                for rec in caplog.records
            )

    await engine.stop()


@pytest.mark.asyncio
async def test_listening_short_speech_timeout_and_no_rms_noise_keepalive_and_soft_opening_preserved(
    tmp_path: Path,
) -> None:
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    asr = _RecordingASRBackend(supports_streaming=False)
    # 1 soft opening frame (speech_prob=0.50, rms=0.004 >= 0.4*0.008) -> LISTENING (160ms < 320ms min_speech_ms)
    # Followed by 4 high-RMS non-speech noise frames (rms=0.03 >= 0.008, speech_prob=0.10 < 0.45) -> 640ms >= 480ms
    jev = ScriptedJevBackend(
        [
            JevDecision(0.0, 0.0, 0.50),
            JevDecision(0.0, 0.0, 0.10),
            JevDecision(0.0, 0.0, 0.10),
            JevDecision(0.0, 0.0, 0.10),
        ]
    )
    cfg = AppConfig(
        config_file=tmp_path / "config.json",
        pre_speech_buffer_ms=160,
        reconnect_greeting=False,
        thresholds=DuplexThresholds(
            min_speech_ms=320,
            silence_fallback_ms=480,
            speech_start_threshold=0.45,
            rms_energy_floor=0.008,
        ),
    )
    engine = DuplexEngine(
        asr=asr,
        jev=jev,
        tts=FakeTTSBackend(),
        agent=VoiceAgentMiddleware(FakeDialogueAgent()),
        config=cfg,
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()
    jev_resets_before = jev.reset_count

    # Soft opening (rms=0.004 < 0.008 floor, >= 0.4*0.008=0.0032) MUST still enter LISTENING
    await engine.ingest_pcm_float32(_tagged_frame(0.004))
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.LISTENING
    epoch_while_listening = engine._listening_epoch

    # Loud non-speech noise (rms=0.03, speech_prob=0.10) must NOT keep speech alive
    for _ in range(3):
        await engine.ingest_pcm_float32(_tagged_frame(0.03))
    await engine.drain_audio_queue()

    assert engine.state == DuplexState.IDLE
    assert any(
        e["type"] == "state" and e["state"] == "idle" and e["reason"] == "short_speech_timeout"
        for e in events
    )
    assert jev.reset_count == jev_resets_before + 1
    assert engine._listening_epoch > epoch_while_listening
    assert asr.transcribe_calls == []
    assert asr.chunk_calls == []

    # Also verify max_utterance_seconds cap triggers short_speech_timeout when speech < min_speech_ms
    events.clear()
    engine.config.max_utterance_seconds = 0.48  # 3 frames
    engine.thresholds.silence_fallback_ms = 5000  # larger than max_utterance cap
    jev._decisions.extend(
        [
            JevDecision(0.0, 0.0, 0.80),  # IDLE -> LISTENING (1 frame = 160ms speech)
            JevDecision(0.0, 0.0, 0.10),  # 2 frames
            JevDecision(0.0, 0.0, 0.10),  # 3 frames >= max_samples -> short_speech_timeout
        ]
    )
    for _ in range(3):
        await engine.ingest_pcm_float32(_tagged_frame(0.02))
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.IDLE
    assert any(
        e["type"] == "state" and e["state"] == "idle" and e["reason"] == "short_speech_timeout"
        for e in events
    )
    assert asr.transcribe_calls == []

    await engine.stop()


@pytest.mark.asyncio
async def test_speaking_historical_5_true_3_false_replay_and_grace_window(tmp_path: Path) -> None:
    # Real historical SPEAKING cases from backend.log & runtime.log (default thresholds!)
    true_cases = [
        ("L437", 0.6935, 1.0000, 0.08583),
        ("L4756", 0.5808, 0.6531, 0.01446),
        ("L4843", 0.4926, 0.9982, 0.04693),
        ("L5045", 0.5079, 0.9996, 0.08647),
        ("L7210", 0.7415, 0.9979, 0.06581),
    ]
    false_cases = [
        # L4268: non-speech frame (speech_prob=0.0628 < 0.45) with high rms
        ("L4268_low_speech_prob", 0.4621, 0.0628, 0.04682, False, False),
        # L5401: near-silence frame (rms=0.00062 < 0.008) with high speech_prob
        ("L5401_low_rms", 0.4541, 0.9604, 0.00062, False, False),
        # First-frame grace window pop (barge_in_grace_ms=100 protects 0 -> 160ms even at high scores)
        ("grace_first_frame_pop", 0.9200, 0.9800, 0.06000, False, True),
    ]

    async def _run_single_speaking_frame(
        *,
        barge_in_prob: float,
        speech_prob: float,
        rms: float,
        is_backchannel: bool = False,
        in_grace: bool = False,
    ) -> DuplexState:
        events: list[dict[str, Any]] = []
        audio_frames: list[Any] = []

        async def on_event(ev: dict[str, Any]) -> None:
            events.append(ev)

        async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
            audio_frames.append((turn_id, seq, sample_rate, samples))

        # Default DuplexThresholds: barge_in_grace_ms=100, confirm_steps=1, floor=0.008, speech_start=0.45
        cfg = AppConfig(
            config_file=tmp_path / "config.json",
            reconnect_greeting=False,
            thresholds=DuplexThresholds(),
        )
        decisions: list[JevDecision] = []
        if not in_grace:
            # Frame 1 consumes the 100ms grace window (0 -> 160ms) cleanly
            decisions.append(JevDecision(0.0, 0.0, 0.05))
        decisions.append(
            JevDecision(
                turn_complete_prob=0.0,
                barge_in_prob=barge_in_prob,
                speech_prob=speech_prob,
                is_backchannel=is_backchannel,
            )
        )
        jev = ScriptedJevBackend(decisions)
        tts = FakeTTSBackend(chunks_per_clause=6, chunk_samples=4800, chunk_delay_s=0.05)
        agent = VoiceAgentMiddleware(FakeDialogueAgent(replies=[["Long spoken reply sentence one. ", "Sentence two."]]))
        engine = DuplexEngine(
            asr=FakeASRBackend(),
            jev=jev,
            tts=tts,
            agent=agent,
            config=cfg,
            on_event=on_event,
            on_audio=on_audio,
        )
        await engine.start()
        await engine.inject_text("speak")
        await _wait_until(lambda: engine.state == DuplexState.SPEAKING and len(audio_frames) >= 1)

        if not in_grace:
            await engine.ingest_pcm_float32(np.zeros(2560, dtype=np.float32))
            await engine.drain_audio_queue()
            assert engine.state == DuplexState.SPEAKING

        await engine.ingest_pcm_float32(_tagged_frame(rms))
        await engine.drain_audio_queue()
        final_state = engine.state
        await engine.stop()
        return final_state

    # All 5 historical true SPEAKING barge-ins MUST trigger (zero false rejection!)
    for label, bi, sp, rms in true_cases:
        st = await _run_single_speaking_frame(barge_in_prob=bi, speech_prob=sp, rms=rms)
        assert st == DuplexState.LISTENING, f"True SPEAKING barge-in {label} was falsely rejected!"

    # All 3 false SPEAKING cases MUST be blocked (remain SPEAKING)
    for label, bi, sp, rms, bc, in_grace in false_cases:
        st = await _run_single_speaking_frame(
            barge_in_prob=bi, speech_prob=sp, rms=rms, is_backchannel=bc, in_grace=in_grace
        )
        assert st == DuplexState.SPEAKING, f"False SPEAKING case {label} falsely triggered barge-in!"


@pytest.mark.asyncio
async def test_thinking_multiframe_no_high_shortcut_invalid_resets_counter_and_l958_noise_filter(
    tmp_path: Path,
) -> None:
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    # Agent stays in THINKING long enough for us to feed frames deterministically
    class _HoldThinkingAgent(FakeDialogueAgent):
        def __init__(self) -> None:
            super().__init__()
            self.release = asyncio.Event()

        async def chat_stream(
            self, user_text: str, cancel_event: CancelEvent | None = None
        ) -> AsyncIterator[AgentChunk]:
            while not self.release.is_set():
                if is_cancelled(cancel_event):
                    return
                await asyncio.sleep(0.01)
            yield AgentChunk(text="Done.", is_final=True)

    # Confirm steps = 1 in config; THINKING MUST still require max(3, 1) = 3 consecutive valid frames
    cfg = AppConfig(
        config_file=tmp_path / "config.json",
        reconnect_greeting=False,
        thresholds=DuplexThresholds(
            barge_in_threshold=0.45,
            barge_in_high_threshold=0.68,
            barge_in_confirm_steps=1,
            speech_start_threshold=0.45,
            rms_energy_floor=0.008,
        ),
    )
    jev = ScriptedJevBackend(
        [
            # L958 noise checks: high RMS + low speech_prob -> NOT captured in _barge_candidate_chunks
            JevDecision(0.0, 0.95, 0.10),
            # L958 noise checks: low RMS + high speech_prob -> NOT captured in _barge_candidate_chunks
            JevDecision(0.0, 0.95, 0.95),
            # Valid frame 1 with bi=0.99 >= high_threshold -> NO single-frame shortcut! count=1
            JevDecision(0.0, 0.99, 0.95),
            # Valid frame 2 with bi=0.99 >= high_threshold -> count=2, still THINKING
            JevDecision(0.0, 0.99, 0.95),
            # Invalid frame (low speech_prob) -> MUST explicitly clear _consecutive_barge_in_steps = 0!
            JevDecision(0.0, 0.99, 0.10),
            # Valid frame 1 after clear -> count=1 (proves streak was broken!)
            JevDecision(0.0, 0.99, 0.95),
            # Valid frame 2 -> count=2
            JevDecision(0.0, 0.99, 0.95),
            # Invalid frame (low rms) -> MUST explicitly clear _consecutive_barge_in_steps = 0!
            JevDecision(0.0, 0.99, 0.95),
            # Backchannel frame -> ignored and clears count
            JevDecision(0.0, 0.99, 0.95, is_backchannel=True),
            # 3 consecutive valid frames (bi=0.50 >= 0.45, sp=0.80 >= 0.45, rms=0.03 >= 0.008) -> triggers!
            JevDecision(0.0, 0.50, 0.80),
            JevDecision(0.0, 0.50, 0.80),
            JevDecision(0.0, 0.50, 0.80),
        ]
    )
    agent = _HoldThinkingAgent()
    engine = DuplexEngine(
        asr=FakeASRBackend(),
        jev=jev,
        tts=FakeTTSBackend(),
        agent=VoiceAgentMiddleware(agent),
        config=cfg,
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()
    await engine.inject_text("think about this")
    await _wait_until(lambda: engine.state == DuplexState.THINKING)

    loud = _tagged_frame(0.05)
    quiet = _tagged_frame(0.002)

    # Frame 1: loud noise, low speech_prob -> filtered by L958 & hard gate
    await engine.ingest_pcm_float32(loud)
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.THINKING
    assert engine._barge_candidate_chunks == []
    assert engine._consecutive_barge_in_steps == 0

    # Frame 2: quiet frame, high speech_prob -> filtered by L958 & hard gate
    await engine.ingest_pcm_float32(quiet)
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.THINKING
    assert engine._barge_candidate_chunks == []
    assert engine._consecutive_barge_in_steps == 0

    # Frames 3-4: 2 valid high-confidence frames -> still THINKING (no high_threshold shortcut!)
    await engine.ingest_pcm_float32(loud)
    await engine.ingest_pcm_float32(loud)
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.THINKING
    assert engine._consecutive_barge_in_steps == 2
    assert len(engine._barge_candidate_chunks) >= 2

    # Frame 5: invalid low speech_prob -> explicitly resets counter to 0
    await engine.ingest_pcm_float32(loud)
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.THINKING
    assert engine._consecutive_barge_in_steps == 0

    # Frames 6-7: 2 valid frames -> count=2 (proves frame 5 broke streak)
    await engine.ingest_pcm_float32(loud)
    await engine.ingest_pcm_float32(loud)
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.THINKING
    assert engine._consecutive_barge_in_steps == 2

    # Frame 8: invalid low rms -> explicitly resets counter to 0
    await engine.ingest_pcm_float32(quiet)
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.THINKING
    assert engine._consecutive_barge_in_steps == 0

    # Frame 9: backchannel -> ignored
    await engine.ingest_pcm_float32(loud)
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.THINKING
    assert engine._consecutive_barge_in_steps == 0
    assert engine._barge_candidate_chunks == []

    # Frames 10-12: 3 consecutive valid frames -> triggers barge-in!
    await engine.ingest_pcm_float32(loud)
    await engine.ingest_pcm_float32(loud)
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.THINKING
    assert engine._consecutive_barge_in_steps == 2

    await engine.ingest_pcm_float32(loud)
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.LISTENING
    assert any(e["type"] == "state" and e["state"] == "interrupted" and e["reason"] == "jev_barge_in" for e in events)

    agent.release.set()
    await engine.stop()


@pytest.mark.asyncio
async def test_pending_unsent_texts_bounded_cap_and_ttl(tmp_path: Path) -> None:
    async def on_event(ev: dict[str, Any]) -> None:
        pass

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    engine = DuplexEngine(
        asr=FakeASRBackend(),
        jev=ScriptedJevBackend(),
        tts=FakeTTSBackend(),
        agent=VoiceAgentMiddleware(FakeDialogueAgent()),
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
    )

    # Cap at latest 3 items
    for i in range(1, 6):
        engine._enqueue_unsent_text(f"msg-{i}", turn_id=i)
    assert engine.pending_unsent_texts == ["msg-3", "msg-4", "msg-5"]
    coalesced, end_seq = engine._coalesce_unsent_batch("fallback")
    assert coalesced == "msg-3\nmsg-4\nmsg-5"
    assert end_seq == 5

    # 30s TTL expires old entries while preserving fresh ones
    engine._pending_unsent_timestamps[0] -= 31.0  # msg-3 expired
    engine._pending_unsent_timestamps[1] -= 35.0  # msg-4 expired
    assert engine.pending_unsent_texts == ["msg-5"]
    coalesced2, _ = engine._coalesce_unsent_batch("fallback")
    assert coalesced2 == "msg-5"

    # When all expire, coalesce cleanly falls back without any rejection/cooldown
    engine._pending_unsent_timestamps[0] -= 40.0
    coalesced3, seq3 = engine._coalesce_unsent_batch("fresh input")
    assert coalesced3 == "fresh input"
    assert seq3 == 0


@pytest.mark.asyncio
async def test_duplex_engine_turn_metrics_info_log_all_outcomes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    raw_agent = FakeDialogueAgent(replies=[["Hello there friend."], ["[SILENT]"], ["Slow reply."]])
    engine = DuplexEngine(
        asr=FakeASRBackend(final_text="Hi there"),
        jev=ScriptedJevBackend([JevDecision(0.0, 0.0, 0.90), JevDecision(0.95, 0.0, 0.05)]),
        tts=FakeTTSBackend(chunks_per_clause=1, chunk_samples=480),
        agent=VoiceAgentMiddleware(raw_agent),
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()

    with caplog.at_level(logging.INFO, logger="afterslowly.runtime.duplex_engine"):
        # 1) Completed voice turn
        await engine.ingest_pcm_float32(_tagged_frame(0.05))
        await engine.ingest_pcm_float32(_tagged_frame(0.0))
        await engine.drain_audio_queue()
        await _wait_until(lambda: any(e["type"] == "tts_done" for e in events))
        await _wait_until(lambda: engine.state == DuplexState.IDLE)

        # 2) Silent turn
        await engine.inject_text("okay")
        await _wait_until(
            lambda: any(e["type"] == "state" and e["state"] == "idle" and e["reason"] == "silent" for e in events)
        )

    metric_lines = [r.message for r in caplog.records if "turn_metrics" in r.message]
    assert len(metric_lines) >= 2
    completed_line = next(m for m in metric_lines if "outcome=completed" in m)
    for field in (
        "utterance_ms=",
        "asr_lock_wait_ms=",
        "asr_rpc_ms=",
        "asr_fallback=False",
        "llm_ttft_ms=",
        "clause_wait_ms=",
        "tts_ttfa_ms=",
        "e2e_ms=",
    ):
        assert field in completed_line, f"Missing {field} in {completed_line}"
    assert any("outcome=silent" in m for m in metric_lines)

    await engine.stop()


@pytest.mark.asyncio
async def test_openai_compat_extra_body_passthrough_protects_core_keys_and_plugin_factory() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_body([{"choices": [{"delta": {"content": "ok"}}]}]),
        )

    # 1) Direct config + kwargs merge, protecting model/messages/stream
    cfg = OpenAICompatibleConfig(
        base_url="http://127.0.0.1:8000/v1",
        model="qwen3-32b",
        extra_body={"reasoning_effort": "low", "model": "hijack", "stream": False},
    )
    agent = OpenAICompatibleAgent(
        cfg,
        extra_body={"thinking": {"type": "disabled"}, "messages": ["hijack"]},
        transport=httpx.MockTransport(handler),
    )
    out = "".join([c.text async for c in agent.chat_stream("hi")])
    assert out == "ok"
    assert len(captured) == 1
    body = captured[0]
    assert body["model"] == "qwen3-32b"
    assert body["stream"] is True
    assert isinstance(body["messages"], list) and body["messages"][-1]["content"] == "hi"
    assert body["reasoning_effort"] == "low"
    assert body["thinking"] == {"type": "disabled"}
    await agent.close()

    # 2) Plugin factory (_OPENAI_COMPAT_KWARGS) passes extra_body through cleanly
    registry = PluginRegistry()
    registry.register(openai_compatible_agent_descriptor())
    plugin_agent = registry.create(
        "agent",
        "openai-compatible",
        {
            "base_url": "http://127.0.0.1:8000/v1",
            "model": "gpt-4o-mini",
            "extra_body": {"reasoning_effort": "minimal"},
        },
    )
    assert isinstance(plugin_agent, OpenAICompatibleAgent)
    assert plugin_agent.config.extra_body == {"reasoning_effort": "minimal"}
    await plugin_agent.close()


@pytest.mark.asyncio
async def test_openai_compat_anext_or_cancel_has_zero_pending_task_leak() -> None:
    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()

    def _capture_handler(_loop: asyncio.AbstractEventLoop, ctx: dict[str, Any]) -> None:
        loop_errors.append(ctx)

    loop.set_exception_handler(_capture_handler)
    try:
        async def _blocking_iter() -> AsyncIterator[str]:
            await asyncio.sleep(60.0)
            yield "never"

        cancel_ev = asyncio.Event()
        it = _blocking_iter()
        before = set(asyncio.all_tasks())
        worker = asyncio.create_task(_anext_or_cancel(it, cancel_ev))
        await asyncio.sleep(0.02)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
        await it.aclose()
        await asyncio.sleep(0)
        gc.collect()
        after = set(asyncio.all_tasks()) - before
        assert after == set(), f"Leaked pending tasks: {after}"
        assert not any("destroyed but it is pending" in str(e.get("message", "")) for e in loop_errors)
    finally:
        loop.set_exception_handler(prev_handler)


@pytest.mark.asyncio
async def test_streaming_asr_partial_cancelled_mid_call_resets_cursor_and_replays_full_audio(
    tmp_path: Path,
) -> None:
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    asr = _RecordingASRBackend(supports_streaming=True, final_text="replayed ok")
    asr.partial_started = asyncio.Event()
    asr.partial_release = asyncio.Event()
    jev = ScriptedJevBackend(
        [
            JevDecision(0.0, 0.0, 0.90),  # IDLE -> LISTENING (f1)
            JevDecision(0.0, 0.0, 0.90),  # triggers partial (f2)
            JevDecision(0.95, 0.0, 0.05),  # finalize (f3)
        ]
    )
    cfg = AppConfig(
        config_file=tmp_path / "config.json",
        pre_speech_buffer_ms=160,
        reconnect_greeting=False,
        thresholds=DuplexThresholds(
            min_speech_ms=160,
            turn_complete_confirm_steps=1,
            asr_partial_interval_ms=160,
        ),
    )
    engine = DuplexEngine(
        asr=asr,
        jev=jev,
        tts=FakeTTSBackend(chunks_per_clause=1, chunk_samples=480),
        agent=VoiceAgentMiddleware(FakeDialogueAgent(replies=[["All good."]])),
        config=cfg,
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()

    f1, f2, f3 = _tagged_frame(0.05), _tagged_frame(0.06), _tagged_frame(0.01)
    await engine.ingest_pcm_float32(f1)
    await engine.ingest_pcm_float32(f2)
    await engine.drain_audio_queue()
    await asyncio.wait_for(asr.partial_started.wait(), timeout=1.0)

    # Cancel the in-flight partial ASR task while it holds _asr_lock
    assert engine._asr_partial_task is not None
    engine._asr_partial_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await engine._asr_partial_task
    assert (engine._asr_stream_epoch, engine._asr_fed_samples) == (-1, 0)

    # Now finalize: final ASR sees epoch mismatch (-1 != listening_epoch) -> areset + full_audio[0:]!
    asr.partial_started = None
    asr.partial_release = None
    await engine.ingest_pcm_float32(f3)
    await engine.drain_audio_queue()
    await _wait_until(lambda: len(asr.final_reconstructed) == 1)
    await _wait_until(lambda: engine.state == DuplexState.IDLE)

    assert np.array_equal(asr.final_reconstructed[0], np.concatenate([f1, f2, f3]))
    await engine.stop()


@pytest.mark.asyncio
async def test_duplex_engine_turn_cancel_has_zero_pending_task_leak(tmp_path: Path) -> None:
    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, Any]] = []
    prev_handler = loop.get_exception_handler()

    def _capture_handler(_loop: asyncio.AbstractEventLoop, ctx: dict[str, Any]) -> None:
        loop_errors.append(ctx)

    loop.set_exception_handler(_capture_handler)
    try:
        async def on_event(ev: dict[str, Any]) -> None:
            pass

        async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
            pass

        class _SlowAgent(FakeDialogueAgent):
            async def chat_stream(
                self, user_text: str, cancel_event: CancelEvent | None = None
            ) -> AsyncIterator[AgentChunk]:
                yield AgentChunk(text="First clause done. ", is_final=False)
                await asyncio.sleep(30.0)
                yield AgentChunk(text="Never.", is_final=True)

        class _StreamingTTS(FakeTTSBackend):
            async def synthesize_stream(
                self,
                text_input: TextStreamInput,
                cancel_event: CancelEvent | None = None,
                *,
                voice: str | None = None,
                language: str | None = None,
                speed: float | None = None,
            ) -> AsyncIterator[TTSChunk]:
                idx = 0
                assert hasattr(text_input, "__aiter__")
                async for clause in text_input:  # type: ignore[union-attr]
                    idx += 1
                    if is_cancelled(cancel_event):
                        return
                    yield TTSChunk(
                        samples=np.full(480, 0.1, dtype=np.float32),
                        sample_rate=self.sample_rate,
                        is_final=False,
                        text_segment=str(clause),
                        clause_index=idx,
                        is_clause_start=True,
                        is_clause_end=True,
                    )

        engine = DuplexEngine(
            asr=FakeASRBackend(),
            jev=ScriptedJevBackend(),
            tts=_StreamingTTS(),
            agent=VoiceAgentMiddleware(_SlowAgent()),
            config=_make_config(tmp_path),
            on_event=on_event,
            on_audio=on_audio,
        )
        await engine.start()
        await engine.inject_text("tell me slowly")
        await _wait_until(lambda: engine.state == DuplexState.SPEAKING)
        await asyncio.sleep(0.03)  # _tts_consumer now blocked inside _next_clause_or_cancel(clause_queue.get())
        await engine.cancel_speaking()
        await engine.stop()
        await asyncio.sleep(0.02)
        gc.collect()
        assert not any("destroyed but it is pending" in str(e.get("message", "")) for e in loop_errors)
    finally:
        loop.set_exception_handler(prev_handler)


# ---------------------------------------------------------------------------
# 8. Self-configuration prompt & DuplexEngine restart draining tests
# ---------------------------------------------------------------------------


def test_middleware_self_control_prompt_and_cli_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shlex

    # 1) Backward compatibility: omitting config_file leaves base prompt clean
    base_prompt = build_voice_system_prompt()
    assert "Self-Configuration & Graceful Self-Restart" not in base_prompt

    # 2) resolve_cli_invocation prefers executable next to sys.executable, quotes paths with spaces
    cli_inv = resolve_cli_invocation()
    assert "afterslowly" in cli_inv

    fake_bin_dir = tmp_path / "my venv" / "bin"
    fake_bin_dir.mkdir(parents=True)
    fake_py = fake_bin_dir / "python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_py.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(fake_py))
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert resolve_cli_invocation() == f"{shlex.quote(str(fake_py))} -m afterslowly.runtime.cli"

    fake_cli = fake_bin_dir / "afterslowly"
    fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_cli.chmod(0o755)
    assert resolve_cli_invocation() == shlex.quote(str(fake_cli))

    # 3) build_self_control_prompt & VoiceAgentMiddleware inject quoted paths & fast workflow flags
    cfg_path = tmp_path / "my inst" / "config.json"
    cfg_path.parent.mkdir(parents=True)
    quoted_cli = shlex.quote(str(fake_cli))
    quoted_cfg = shlex.quote(str(cfg_path.resolve()))
    section = build_self_control_prompt(cfg_path, cli_command=quoted_cli)
    assert str(cfg_path.resolve()) in section
    assert str(cfg_path.parent.resolve()) in section
    assert f"{quoted_cli} doctor --skip-probe --config-file {quoted_cfg} --json" in section
    assert f"{quoted_cli} probe --startup-only --config-file {quoted_cfg} --json" in section
    assert f"{quoted_cli} restart --graceful --config-file {quoted_cfg} --announce" in section
    assert "--json" in section
    assert "revert" in section.lower()
    assert ".env" in section

    inner = FakeDialogueAgent(injection_mode="native")
    mw = VoiceAgentMiddleware(
        inner,
        system_prompt_append="Speak concisely.",
        worker_enabled=True,
        config_file=cfg_path,
        cli_command=quoted_cli,
    )
    assert inner.received_system_prompt is not None
    assert "5. Foreground Coordinator & Background Session Management" in inner.received_system_prompt
    assert "Actively reuse background sessions" in inner.received_system_prompt
    assert "6. Self-Configuration & Graceful Self-Restart" in inner.received_system_prompt
    assert quoted_cfg in inner.received_system_prompt
    assert "restart --graceful" in inner.received_system_prompt
    assert "Speak concisely." in inner.received_system_prompt


@pytest.mark.asyncio
async def test_duplex_engine_is_turn_active_during_tool_wait_and_restart_drain(
    tmp_path: Path,
) -> None:
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    tool_release = asyncio.Event()
    ack_sent = asyncio.Event()

    class _PreToolAckAgent(FakeDialogueAgent):
        async def chat_stream(
            self, user_text: str, cancel_event: CancelEvent | None = None
        ) -> AsyncIterator[AgentChunk]:
            yield AgentChunk(text="Applying your change now. ", is_final=False)
            ack_sent.set()
            await tool_release.wait()
            yield AgentChunk(text="Restarting in a moment.", is_final=True)

    class _ImmediateTTS(FakeTTSBackend):
        async def synthesize_stream(
            self,
            text_input: TextStreamInput,
            cancel_event: CancelEvent | None = None,
            *,
            voice: str | None = None,
            language: str | None = None,
            speed: float | None = None,
        ) -> AsyncIterator[TTSChunk]:
            assert hasattr(text_input, "__aiter__")
            idx = 0
            async for clause in text_input:  # type: ignore[union-attr]
                idx += 1
                if is_cancelled(cancel_event):
                    return
                yield TTSChunk(
                    samples=np.full(12000, 0.1, dtype=np.float32),  # 500ms @ 24kHz
                    sample_rate=self.sample_rate,
                    is_final=False,
                    text_segment=str(clause),
                    clause_index=idx,
                    is_clause_start=True,
                    is_clause_end=True,
                )

    jev = ScriptedJevBackend([JevDecision(0.0, 0.0, 0.95)])
    engine = DuplexEngine(
        asr=FakeASRBackend(),
        jev=jev,
        tts=_ImmediateTTS(),
        agent=VoiceAgentMiddleware(_PreToolAckAgent()),
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()
    assert engine.is_turn_active is False

    turn_id = await engine.inject_text("switch model and restart")
    await asyncio.wait_for(ack_sent.wait(), timeout=1.0)
    await _wait_until(lambda: engine.state == DuplexState.SPEAKING)
    assert engine.is_turn_active is True

    # Simulate client finishing pre-tool ack playback WHILE chat_stream() is still blocked in tool
    await engine.notify_playback_done(turn_id)
    assert engine.is_turn_active is True

    # Trigger restart drain while tool + final reply are still running
    engine.begin_restart_drain()
    assert engine.restart_draining is True
    assert engine.is_turn_active is True

    # Let tool complete and final confirmation sentence stream
    tool_release.set()
    await _wait_until(lambda: any(e["type"] == "tts_done" for e in events))
    # Still waiting on playback tail window -> is_turn_active MUST remain True!
    assert engine.is_turn_active is True

    # Client completes playback of final confirmation -> engine settles to IDLE & inactive
    await engine.notify_playback_done(turn_id)
    assert engine.state == DuplexState.IDLE
    assert engine.is_turn_active is False

    # While draining in IDLE, incoming speech MUST NOT trigger IDLE -> LISTENING
    await engine.ingest_pcm_float32(_tagged_frame(0.08))
    await engine.drain_audio_queue()
    assert engine.state == DuplexState.IDLE
    assert engine.is_turn_active is False

    await engine.stop()


@pytest.mark.asyncio
async def test_duplex_engine_sliding_playhead_survives_long_tool_pause(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []

    async def on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    class _AckPauseClosingAgent(FakeDialogueAgent):
        async def chat_stream(
            self, user_text: str, cancel_event: CancelEvent | None = None
        ) -> AsyncIterator[AgentChunk]:
            yield AgentChunk(text="Checking now. ", is_final=False)
            # Pause longer than total_audio_ms (200ms + 300ms = 500ms)
            await asyncio.sleep(0.65)
            yield AgentChunk(text="Done, restarting now.", is_final=True)

    class _SizedTTS(FakeTTSBackend):
        async def synthesize_stream(
            self,
            text_input: TextStreamInput,
            cancel_event: CancelEvent | None = None,
            *,
            voice: str | None = None,
            language: str | None = None,
            speed: float | None = None,
        ) -> AsyncIterator[TTSChunk]:
            assert hasattr(text_input, "__aiter__")
            idx = 0
            async for clause in text_input:  # type: ignore[union-attr]
                idx += 1
                if is_cancelled(cancel_event):
                    return
                n_samples = 4800 if idx == 1 else 7200  # 200ms then 300ms @ 24kHz
                yield TTSChunk(
                    samples=np.full(n_samples, 0.1, dtype=np.float32),
                    sample_rate=self.sample_rate,
                    is_final=False,
                    text_segment=str(clause),
                    clause_index=idx,
                    is_clause_start=True,
                    is_clause_end=True,
                )

    engine = DuplexEngine(
        asr=FakeASRBackend(),
        jev=ScriptedJevBackend(),
        tts=_SizedTTS(),
        agent=VoiceAgentMiddleware(_AckPauseClosingAgent()),
        config=_make_config(tmp_path),
        on_event=on_event,
        on_audio=on_audio,
    )
    await engine.start()
    turn_id = await engine.inject_text("apply config")
    await _wait_until(lambda: any(e["type"] == "tts_done" for e in events), timeout_s=3.0)

    # Sliding playhead_end keeps ~300ms remaining after the post-tool clause,
    # so _playback_wait_task MUST be active instead of dropping straight to IDLE.
    assert engine.state == DuplexState.SPEAKING
    assert engine.is_turn_active is True
    assert engine._playback_wait_task is not None
    assert not engine._playback_wait_task.done()

    await asyncio.sleep(0.05)
    assert engine.state == DuplexState.SPEAKING
    assert engine.is_turn_active is True

    await engine.notify_playback_done(turn_id)
    assert engine.state == DuplexState.IDLE
    assert engine.is_turn_active is False
    await engine.stop()


@pytest.mark.asyncio
async def test_duplex_engine_restart_drain_blocks_inject_text_listening_and_barge_in(
    tmp_path: Path,
) -> None:
    # 1) inject_text is ignored while draining
    events1: list[dict[str, Any]] = []

    async def on_event1(ev: dict[str, Any]) -> None:
        events1.append(ev)

    async def on_audio_noop(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
        pass

    engine1 = DuplexEngine(
        asr=FakeASRBackend(),
        jev=ScriptedJevBackend(),
        tts=FakeTTSBackend(chunks_per_clause=1, chunk_samples=480),
        agent=VoiceAgentMiddleware(FakeDialogueAgent(replies=[["Should never run."]])),
        config=_make_config(tmp_path),
        on_event=on_event1,
        on_audio=on_audio_noop,
    )
    await engine1.start()
    engine1.begin_restart_drain()
    tid_before = engine1._turn_id
    tid_after = await engine1.inject_text("blocked during drain")
    assert tid_after == tid_before
    assert engine1.state == DuplexState.IDLE
    assert engine1.is_turn_active is False
    assert not any(e["type"] == "transcript" for e in events1)
    await engine1.stop()

    # 2) LISTENING exits to IDLE(reason="restart_drain") without finalizing to ASR
    events2: list[dict[str, Any]] = []

    async def on_event2(ev: dict[str, Any]) -> None:
        events2.append(ev)

    asr2 = _RecordingASRBackend(supports_streaming=False, final_text="must not transcribe")
    jev2 = ScriptedJevBackend(
        [
            JevDecision(0.0, 0.0, 0.92),  # IDLE -> LISTENING
            JevDecision(0.99, 0.0, 0.01),  # would finalize if not draining
        ]
    )
    engine2 = DuplexEngine(
        asr=asr2,
        jev=jev2,
        tts=FakeTTSBackend(chunks_per_clause=1, chunk_samples=480),
        agent=VoiceAgentMiddleware(FakeDialogueAgent(replies=[["unused"]])),
        config=_make_config(tmp_path),
        on_event=on_event2,
        on_audio=on_audio_noop,
    )
    await engine2.start()
    await engine2.ingest_pcm_float32(_tagged_frame(0.06))
    await engine2.drain_audio_queue()
    assert engine2.state == DuplexState.LISTENING

    engine2.begin_restart_drain()
    await engine2.ingest_pcm_float32(_tagged_frame(0.0))
    await engine2.drain_audio_queue()
    assert engine2.state == DuplexState.IDLE
    assert engine2._utterance_samples == 0
    assert asr2.transcribe_calls == []
    assert asr2.final_reconstructed == []
    assert any(
        e["type"] == "state" and e["state"] == "idle" and e.get("reason") == "restart_drain"
        for e in events2
    )
    await engine2.stop()

    # 3) SPEAKING/THINKING ignores barge-in frames while draining so closing speech finishes
    events3: list[dict[str, Any]] = []

    async def on_event3(ev: dict[str, Any]) -> None:
        events3.append(ev)

    release_closing = asyncio.Event()

    class _ClosingAgent(FakeDialogueAgent):
        async def chat_stream(
            self, user_text: str, cancel_event: CancelEvent | None = None
        ) -> AsyncIterator[AgentChunk]:
            yield AgentChunk(text="Restarting now. ", is_final=False)
            await release_closing.wait()
            yield AgentChunk(text="Back soon.", is_final=True)

    class _ImmediateStreamingTTS(FakeTTSBackend):
        async def synthesize_stream(
            self,
            text_input: TextStreamInput,
            cancel_event: CancelEvent | None = None,
            *,
            voice: str | None = None,
            language: str | None = None,
            speed: float | None = None,
        ) -> AsyncIterator[TTSChunk]:
            assert hasattr(text_input, "__aiter__")
            idx = 0
            async for clause in text_input:  # type: ignore[union-attr]
                idx += 1
                if is_cancelled(cancel_event):
                    return
                yield TTSChunk(
                    samples=np.full(12000, 0.1, dtype=np.float32),
                    sample_rate=self.sample_rate,
                    is_final=False,
                    text_segment=str(clause),
                    clause_index=idx,
                    is_clause_start=True,
                    is_clause_end=True,
                )

    jev3 = ScriptedJevBackend(
        [
            JevDecision(0.0, 0.99, 0.99, is_backchannel=False),
            JevDecision(0.0, 0.99, 0.99, is_backchannel=False),
            JevDecision(0.0, 0.99, 0.99, is_backchannel=False),
        ]
    )
    cfg3 = _make_config(tmp_path)
    cfg3.thresholds.barge_in_grace_ms = 0
    engine3 = DuplexEngine(
        asr=FakeASRBackend(),
        jev=jev3,
        tts=_ImmediateStreamingTTS(),
        agent=VoiceAgentMiddleware(_ClosingAgent()),
        config=cfg3,
        on_event=on_event3,
        on_audio=on_audio_noop,
    )
    await engine3.start()
    turn_id = await engine3.inject_text("restart please")
    await _wait_until(lambda: engine3.state == DuplexState.SPEAKING)
    engine3.begin_restart_drain()

    for _ in range(3):
        await engine3.ingest_pcm_float32(_tagged_frame(0.1))
    await engine3.drain_audio_queue()

    assert engine3.state == DuplexState.SPEAKING
    assert engine3._consecutive_barge_in_steps == 0
    assert not any(e["type"] == "audio_clear" for e in events3)

    release_closing.set()
    await _wait_until(lambda: any(e["type"] == "tts_done" for e in events3))
    await engine3.notify_playback_done(turn_id)
    assert engine3.state == DuplexState.IDLE
    await engine3.stop()
