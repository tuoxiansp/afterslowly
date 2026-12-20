"""Tests for After Slowly v3 runtime boundary & entry layer:

- ``afterslowly/runtime/probe.py``
- ``afterslowly/runtime/server.py``
- ``afterslowly/runtime/cli.py``
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import AsyncIterator
import json
import logging
import os
from pathlib import Path
import socket
import stat
import struct
import subprocess
import sys
import tempfile
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from afterslowly.core.audio_utils import float32_to_pcm16_bytes
from afterslowly.core.config import AppConfig
from afterslowly.core.interfaces import (
    ASRBackend,
    ASRResult,
    AgentCapabilities,
    AgentChunk,
    AvailabilityResult,
    CancelEvent,
    DialogueAgent,
    JevBackend,
    JevDecision,
    TTSBackend,
    TTSChunk,
    TaskUpdate,
    TextStreamInput,
    WorkerBackend,
    is_cancelled,
)
from afterslowly.runtime.middleware import VoiceAgentMiddleware
from afterslowly.runtime.probe import AgentCapabilityProbe, discover_environment
from afterslowly.runtime.server import (
    AUDIO_FRAME_HEADER_FMT,
    AUDIO_FRAME_HEADER_SIZE,
    LOG_FORMAT,
    configure_logging,
    create_app,
    pack_tts_audio_frame,
)
from afterslowly.runtime.task_hub import TaskHub

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers & in-memory test fakes
# ---------------------------------------------------------------------------


def _extract_imported_modules(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    return imported


def _has_prefix(mod: str, prefixes: tuple[str, ...]) -> bool:
    return any(mod == p or mod.startswith(p + ".") for p in prefixes)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_cli_subprocess(
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout: float = 25.0,
) -> subprocess.CompletedProcess[str]:
    run_env = dict(os.environ if env is None else env)
    run_env.pop("DUPLEX_CONFIG_FILE", None)
    run_env.pop("DUPLEX_HOST", None)
    run_env.pop("DUPLEX_PORT", None)
    # Never mutate the user's real ~/.config/afterslowly/active-instance during tests
    run_env.setdefault(
        "AFTERSLOWLY_ACTIVE_INSTANCE_FILE",
        str(Path(tempfile.gettempdir()) / f"afterslowly-pytest-active-{os.getpid()}"),
    )
    run_env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + run_env["PYTHONPATH"] if run_env.get("PYTHONPATH") else ""
    )
    return subprocess.run(
        [sys.executable, "-m", "afterslowly.runtime.cli", *args],
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=run_env,
        timeout=timeout,
        check=False,
    )


class _StubASR(ASRBackend):
    model_id = "stub-asr"
    sample_rate = 16000

    def __init__(self, transcript: str = "hello from mic") -> None:
        self._loaded = True
        self._transcript = transcript
        self.reset_calls = 0

    def load(self) -> None:
        self._loaded = True

    def transcribe(
        self, pcm_16k: np.ndarray, *, sample_rate: int = 16000, language: str | None = None
    ) -> ASRResult:
        return ASRResult(text=self._transcript, is_final=True, language="en")

    def transcribe_chunk(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        is_final: bool = False,
        language: str | None = None,
    ) -> ASRResult:
        return ASRResult(text=self._transcript, is_final=is_final, language="en")

    def reset(self) -> None:
        self.reset_calls += 1


class _StubTurnDetector(JevBackend):
    model_id = "stub-jev"
    sample_rate = 16000
    step_ms = 160

    def __init__(self) -> None:
        self._loaded = True
        self.reset_calls = 0

    def load(self) -> None:
        self._loaded = True

    def step(
        self, pcm_16k_chunk: np.ndarray, assistant_speaking: bool = False
    ) -> JevDecision:
        rms = float(np.sqrt(np.mean(np.square(pcm_16k_chunk, dtype=np.float32)))) if pcm_16k_chunk.size else 0.0
        if rms > 0.02:
            return JevDecision(turn_complete_prob=0.1, barge_in_prob=0.0, speech_prob=0.9)
        return JevDecision(turn_complete_prob=0.9, barge_in_prob=0.0, speech_prob=0.05)

    def reset(self) -> None:
        self.reset_calls += 1


class _StubTTS(TTSBackend):
    model_id = "stub-tts"
    sample_rate = 24000

    def __init__(self) -> None:
        self._loaded = True
        self.reset_calls = 0
        self.last_speed: float | None = None

    def load(self) -> None:
        self._loaded = True

    def reset(self) -> None:
        self.reset_calls += 1

    async def synthesize_stream(
        self,
        text_input: TextStreamInput,
        cancel_event: CancelEvent | None = None,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[TTSChunk]:
        self.last_speed = speed
        clauses: list[str] = []
        if isinstance(text_input, str):
            clauses.append(text_input)
        elif hasattr(text_input, "__aiter__"):
            async for seg in text_input:  # type: ignore[union-attr]
                if seg:
                    clauses.append(str(seg))
        else:
            for seg in text_input:
                if seg:
                    clauses.append(str(seg))

        tone = np.full(1200, 0.1, dtype=np.float32)  # 50ms @ 24kHz
        for idx, clause in enumerate(clauses, start=1):
            if is_cancelled(cancel_event):
                return
            yield TTSChunk(
                samples=tone,
                sample_rate=self.sample_rate,
                is_final=(idx == len(clauses)),
                text_segment=clause,
                clause_index=idx,
                is_clause_start=True,
                is_clause_end=True,
            )


class _StubAgent(DialogueAgent):
    model_id = "stub-agent"

    def __init__(self) -> None:
        self._loaded = True
        self.history: list[str] = []
        self.reset_calls = 0
        self.system_prompt: str | None = None

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            incremental_streaming=True,
            cooperative_cancel=True,
            multi_turn_state=True,
            system_prompt_injection="native",
            interruption_context=True,
            silent_skip=True,
        )

    def set_system_prompt(self, prompt: str | None) -> None:
        self.system_prompt = prompt

    async def start(self) -> None:
        self._loaded = True

    def reset_history(self) -> None:
        self.history.clear()
        self.reset_calls += 1

    async def chat_stream(
        self, user_text: str, cancel_event: CancelEvent | None = None
    ) -> AsyncIterator[AgentChunk]:
        self.history.append(user_text)
        parts = ["First sentence here. ", "Second sentence done."]
        for idx, part in enumerate(parts):
            if is_cancelled(cancel_event):
                return
            yield AgentChunk(text=part, is_final=(idx == len(parts) - 1))


class _StubWorker(WorkerBackend):
    def __init__(self) -> None:
        self._queue: asyncio.Queue[TaskUpdate | None] = asyncio.Queue()
        self.submitted: list[tuple[str, str, str | None]] = []

    async def submit(
        self, task_id: str, prompt: str, *, cwd: str | None = None
    ) -> None:
        self.submitted.append((task_id, prompt, cwd))
        await self._queue.put(
            TaskUpdate(task_id=task_id, title="Build project", status="running")
        )

    async def emit_update(self, update: TaskUpdate) -> None:
        await self._queue.put(update)

    async def cancel(self, task_id: str) -> bool:
        await self._queue.put(
            TaskUpdate(task_id=task_id, title="Build project", status="cancelled")
        )
        return True

    async def updates(self) -> AsyncIterator[TaskUpdate]:
        while True:
            item = await self._queue.get()
            if item is None:
                return
            yield item

    async def close(self) -> None:
        self._queue.put_nowait(None)


_DEMO_CONNECTOR_SOURCE = '''"""Minimal ~30-line custom user-space connector + stub speech backends."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import re
import numpy as np

from afterslowly.core.interfaces import (
    ASRBackend, ASRResult, AgentChunk, CancelEvent, DialogueAgent,
    JevBackend, JevDecision, TTSBackend, TTSChunk, TextStreamInput, is_cancelled,
)


class DemoAgent(DialogueAgent):
    model_id = "demo-agent-v1"

    def __init__(self) -> None:
        self._memory: list[str] = []

    async def start(self) -> None:
        self._loaded = True

    def reset_history(self) -> None:
        self._memory.clear()

    async def chat_stream(
        self, user_text: str, cancel_event: CancelEvent | None = None
    ) -> AsyncIterator[AgentChunk]:
        self._memory.append(user_text)
        low = user_text.lower()
        if "what code" in low:
            found = next((m.group(0) for h in self._memory for m in [re.search(r"NOVA-\\d+", h)] if m), None)
            reply_parts = ["The code is ", found + "."] if found else ["I do not know ", "any code."]
        elif "count slowly" in low:
            reply_parts = [f"{i} word " for i in range(1, 30)]
        else:
            reply_parts = ["Ready now. ", "One two three four five."]
        for idx, part in enumerate(reply_parts):
            if is_cancelled(cancel_event):
                return
            await asyncio.sleep(0.005)
            yield AgentChunk(text=part, is_final=(idx == len(reply_parts) - 1))


class DemoASR(ASRBackend):
    model_id = "demo-asr"
    def load(self) -> None: self._loaded = True
    def transcribe(self, pcm_16k, *, sample_rate=16000, language=None): return ASRResult("demo", True)
    def transcribe_chunk(self, pcm_16k, *, sample_rate=16000, is_final=False, language=None): return ASRResult("demo", is_final)
    def reset(self) -> None: pass


class DemoTurnDetector(JevBackend):
    model_id = "demo-jev"
    def load(self) -> None: self._loaded = True
    def step(self, pcm_16k_chunk, assistant_speaking=False): return JevDecision(0.1, 0.0, 0.1)
    def reset(self) -> None: pass


class DemoTTS(TTSBackend):
    model_id = "demo-tts"
    def load(self) -> None: self._loaded = True
    async def synthesize_stream(self, text_input: TextStreamInput, cancel_event=None, **kwargs):
        yield TTSChunk(samples=np.zeros(480, dtype=np.float32), sample_rate=24000, is_final=True, text_segment="ok")
'''


# ---------------------------------------------------------------------------
# 1. Static AST & runtime import boundary tests
# ---------------------------------------------------------------------------


def test_boundary_ast_import_invariants() -> None:
    runtime_dir = REPO_ROOT / "afterslowly" / "runtime"
    assert not (runtime_dir / "legacy_compat.py").exists()
    probe_mods = _extract_imported_modules(runtime_dir / "probe.py")
    server_mods = _extract_imported_modules(runtime_dir / "server.py")
    cli_mods = _extract_imported_modules(runtime_dir / "cli.py")

    # probe.py must NEVER import server.py, fastapi, uvicorn, mlx, backend, or speech
    probe_forbidden = (
        "afterslowly.runtime.server",
        "afterslowly.speech",
        "fastapi",
        "uvicorn",
        "websockets",
        "mlx",
        "mlx_audio",
        "mlx_qwen3_asr",
        "mlx_qwen_audio_jev",
        "scipy",
        "soundfile",
        "backend",
    )
    assert [m for m in probe_mods if _has_prefix(m, probe_forbidden)] == []

    # server.py and cli.py must NEVER hard-import mlx, backend, or legacy_compat
    edge_forbidden = (
        "mlx",
        "mlx_audio",
        "mlx_qwen3_asr",
        "mlx_qwen_audio_jev",
        "backend",
        "scipy",
        "soundfile",
        "afterslowly.runtime.legacy_compat",
    )
    for name, mods in (("server.py", server_mods), ("cli.py", cli_mods)):
        bad = [m for m in mods if _has_prefix(m, edge_forbidden)]
        assert bad == [], f"Forbidden imports in {name}: {bad}"

    # server.py must be 100% pure v1 with zero legacy HTTP/compat routes
    server_src = (runtime_dir / "server.py").read_text(encoding="utf-8")
    for banned_route in (
        "legacy_compat",
        "/api/health",
        "/api/config",
        "/api/reset",
        "/api/onboarding",
        "/api/plugins",
        "/api/test/",
        "StaticFiles",
    ):
        assert banned_route not in server_src


def test_boundary_runtime_import_pulls_zero_mlx_or_backend() -> None:
    script = (
        "import sys; "
        "import afterslowly.runtime.probe, afterslowly.runtime.server, afterslowly.runtime.cli; "
        "bad = [m for m in sys.modules if m == 'mlx' or m.startswith(('mlx.', 'mlx_', 'backend'))]; "
        "assert not bad, f'Forbidden transitive imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 2. Probe failure error_code & next_action contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_probe_failed_checks_emit_error_code_and_next_action() -> None:
    class _BrokenAgent(DialogueAgent):
        model_id = "broken-agent"

        async def start(self) -> None:
            raise RuntimeError("401 Unauthorized: invalid API key")

        def reset_history(self) -> None:
            pass

        async def chat_stream(
            self, user_text: str, cancel_event: CancelEvent | None = None
        ) -> AsyncIterator[AgentChunk]:
            if False:
                yield AgentChunk(text="")

    report = await AgentCapabilityProbe(timeout_s=2.0).probe_agent(
        _BrokenAgent(), plugin_id="broken-test"
    )
    assert report.passed is False
    assert report.error_code == "AUTH_REQUIRED"
    assert report.next_action and len(report.next_action) > 5
    p1 = report.checks[0]
    assert p1.id == "P1" and p1.status == "fail"
    assert p1.error_code == "AUTH_REQUIRED"
    assert p1.next_action

    # Nonexistent plugin via probe_plugin also emits error_code + next_action
    missing_report = await AgentCapabilityProbe(timeout_s=2.0).probe_plugin(
        "nonexistent-plugin-xyz"
    )
    assert missing_report.passed is False
    assert missing_report.error_code == "PLUGIN_NOT_FOUND"
    assert missing_report.next_action
    assert missing_report.checks[0].error_code == "PLUGIN_NOT_FOUND"
    assert missing_report.checks[0].next_action


# ---------------------------------------------------------------------------
# 3. Full Agent-First CLI golden loop (subprocess in empty temp dir)
# ---------------------------------------------------------------------------


def test_cli_agent_first_golden_loop_end_to_end(tmp_path: Path) -> None:
    inst_dir = tmp_path / "my-afterslowly"
    inst_dir.mkdir()
    active_ptr = tmp_path / "active-instance"
    secret_sentinel = "sk-SUPER-SECRET-NEVER-LEAK-99999"
    env = dict(os.environ)
    env["OPENAI_API_KEY"] = secret_sentinel
    env["AFTERSLOWLY_ACTIVE_INSTANCE_FILE"] = str(active_ptr)

    # 1. guide (plain & --json)
    res_guide_txt = _run_cli_subprocess(["guide"], cwd=inst_dir, env=env)
    assert res_guide_txt.returncode == 0
    assert "afterslowly start --daemon --json" in res_guide_txt.stdout
    assert "afterslowly restart --daemon --json" in res_guide_txt.stdout
    assert "open -a AfterSlowly" in res_guide_txt.stdout
    assert "AfterSlowly.app" in res_guide_txt.stdout
    assert "./scripts/run_desktop.sh" not in res_guide_txt.stdout
    assert "DuplexVoice.app" not in res_guide_txt.stdout
    assert "afterslowly-shell" not in res_guide_txt.stdout

    res_guide = _run_cli_subprocess(["guide", "--json"], cwd=inst_dir, env=env)
    assert res_guide.returncode == 0
    assert res_guide.stderr == ""
    guide_body = json.loads(res_guide.stdout)
    assert guide_body["ok"] is True
    assert guide_body["command"] == "guide"
    assert guide_body["data"]["desktop_shell"]["launch_command"] == "open -a AfterSlowly"
    assert guide_body["data"]["desktop_shell"]["server_url"] == "http://127.0.0.1:8765"
    assert "AfterSlowly.app" in guide_body["data"]["desktop_shell"]["app_bundle"]
    assert "cancel" in guide_body["data"]["wire_protocol"]["c2s_events"]
    assert "./scripts/run_desktop.sh" not in res_guide.stdout
    assert "DuplexVoice.app" not in res_guide.stdout
    assert "afterslowly-shell" not in res_guide.stdout
    assert "fix_hint" not in guide_body
    assert "next_action" in guide_body

    # 2. discover --json (secret-safe, zero stderr)
    res_disc = _run_cli_subprocess(
        ["discover", "--no-local-endpoints", "--json"], cwd=inst_dir, env=env
    )
    assert res_disc.returncode == 0
    assert res_disc.stderr == ""
    assert secret_sentinel not in res_disc.stdout
    disc_body = json.loads(res_disc.stdout)
    assert disc_body["ok"] is True
    assert disc_body["data"]["api_keys"]["OPENAI_API_KEY"]["present"] is True
    assert "OPENAI_API_KEY" in disc_body["data"]["detected_builtin_keys"]

    # 3. init <tmp> --json (exact 8 items, 1-page AGENTS.md <= 45 lines, .env 0600, active-instance set)
    res_init = _run_cli_subprocess(
        ["init", str(inst_dir), "--no-local-endpoints", "--json"], cwd=inst_dir, env=env
    )
    assert res_init.returncode == 0
    assert res_init.stderr == ""
    init_body = json.loads(res_init.stdout)
    assert init_body["ok"] is True
    assert init_body["command"] == "init"
    assert active_ptr.is_file()
    assert active_ptr.read_text(encoding="utf-8").strip() == str(inst_dir.resolve())

    top_items = {p.name for p in inst_dir.iterdir()}
    assert top_items == {
        "pyproject.toml",
        "config.json",
        ".env",
        ".gitignore",
        "AGENTS.md",
        "connectors",
        "sessions",
        "logs",
    }
    assert stat.S_IMODE((inst_dir / ".env").stat().st_mode) == 0o600
    assert (inst_dir / "connectors" / "__init__.py").is_file()
    agents_text = (inst_dir / "AGENTS.md").read_text(encoding="utf-8")
    agents_lines = agents_text.splitlines()
    assert 10 <= len(agents_lines) <= 45
    assert "open -a AfterSlowly" in agents_text
    assert "AfterSlowly.app" in agents_text
    assert "self._loaded = True" in agents_text
    assert "WorkerBackend" in agents_text
    assert "tts_speed" in agents_text
    assert "coordinator_agent.extra.system_prompt_append" in agents_text
    assert "afterslowly restart --daemon --json" in agents_text
    assert "./scripts/run_desktop.sh" not in agents_text
    assert "DuplexVoice.app" not in agents_text
    assert "afterslowly-shell" not in agents_text
    assert secret_sentinel not in (inst_dir / "config.json").read_text(encoding="utf-8")
    assert secret_sentinel not in (inst_dir / ".env").read_text(encoding="utf-8")

    # Idempotency: custom .env & custom connectors/demo.py must not be clobbered
    (inst_dir / ".env").write_text("MY_CUSTOM_ENV=keep-me\n", encoding="utf-8")
    (inst_dir / "connectors" / "demo.py").write_text(_DEMO_CONNECTOR_SOURCE, encoding="utf-8")
    res_init_2 = _run_cli_subprocess(
        ["init", str(inst_dir), "--no-local-endpoints", "--json"], cwd=inst_dir, env=env
    )
    assert res_init_2.returncode == 0
    assert (inst_dir / ".env").read_text(encoding="utf-8") == "MY_CUSTOM_ENV=keep-me\n"
    assert (inst_dir / "connectors" / "demo.py").is_file()

    # 4. probe custom connector (isolated: sessions/ remains untouched!)
    res_probe = _run_cli_subprocess(
        ["probe", "--plugin", "connectors.demo:DemoAgent", "--json"],
        cwd=inst_dir,
        env=env,
    )
    assert res_probe.returncode == 0, res_probe.stdout
    assert res_probe.stderr == ""
    probe_body = json.loads(res_probe.stdout)
    assert probe_body["ok"] is True
    assert probe_body["data"]["passed"] is True
    assert probe_body["data"]["verified_capabilities"]["multi_turn_state"] is True
    assert probe_body["data"]["verified_capabilities"]["session_reset"] is True
    assert list((inst_dir / "sessions").iterdir()) == []

    # 5. Reconfigure instance to use fast stub connectors + run doctor --skip-probe --json
    res_cfg = _run_cli_subprocess(
        [
            "init",
            str(inst_dir),
            "--coordinator",
            "connectors.demo:DemoAgent",
            "--asr",
            "connectors.demo:DemoASR",
            "--turn-detector",
            "connectors.demo:DemoTurnDetector",
            "--tts",
            "connectors.demo:DemoTTS",
            "--no-local-endpoints",
            "--json",
        ],
        cwd=inst_dir,
        env=env,
    )
    assert res_cfg.returncode == 0

    res_doc = _run_cli_subprocess(
        ["doctor", "--skip-probe", "--no-local-endpoints", "--json"],
        cwd=inst_dir,
        env=env,
    )
    assert res_doc.returncode == 0, res_doc.stdout
    assert res_doc.stderr == ""
    doc_body = json.loads(res_doc.stdout)
    assert doc_body["ok"] is True
    assert doc_body["data"]["healthy"] is True

    # 6. start --daemon --json -> status --json -> stop --json (zero hanging!)
    port = _find_free_port()
    try:
        res_start = _run_cli_subprocess(
            ["start", "--daemon", "--port", str(port), "--timeout", "15", "--json"],
            cwd=inst_dir,
            env=env,
        )
        assert res_start.returncode == 0, res_start.stdout
        assert res_start.stderr == ""
        start_body = json.loads(res_start.stdout)
        assert start_body["ok"] is True
        assert start_body["data"]["ready"] is True
        assert start_body["data"]["health"]["version"] == "1"
        assert (inst_dir / "logs" / "runtime.pid").is_file()
        assert (inst_dir / "logs" / "runtime.log").is_file()
        pid_lines = (inst_dir / "logs" / "runtime.pid").read_text(encoding="utf-8").splitlines()
        assert int(pid_lines[0]) == start_body["data"]["pid"]
        assert int(pid_lines[1]) == port

        # status --json WITHOUT --port auto-detects non-default port from runtime.pid line 2!
        res_status = _run_cli_subprocess(["status", "--json"], cwd=inst_dir, env=env)
        assert res_status.returncode == 0
        assert res_status.stderr == ""
        status_body = json.loads(res_status.stdout)
        assert status_body["ok"] is True
        assert status_body["data"]["running"] is True
        assert status_body["data"]["pid_alive"] is True
        assert status_body["data"]["ready"] is True
        assert status_body["data"]["port"] == port
        assert status_body["data"]["health"]["models"]["agent"] == "connectors.demo:DemoAgent"

        # restart --daemon --json stops old PID, preserves non-default port, and starts new PID!
        res_restart = _run_cli_subprocess(
            ["restart", "--daemon", "--timeout", "15", "--json"], cwd=inst_dir, env=env
        )
        assert res_restart.returncode == 0, res_restart.stdout
        assert res_restart.stderr == ""
        restart_body = json.loads(res_restart.stdout)
        assert restart_body["ok"] is True
        assert restart_body["command"] == "restart"
        assert restart_body["data"]["ready"] is True
        assert restart_body["data"]["port"] == port
        assert restart_body["data"]["previous_pid"] == start_body["data"]["pid"]
        assert restart_body["data"]["pid"] != start_body["data"]["pid"]
    finally:
        res_stop = _run_cli_subprocess(["stop", "--json"], cwd=inst_dir, env=env)

    assert res_stop.returncode == 0, res_stop.stdout
    assert res_stop.stderr == ""
    stop_body = json.loads(res_stop.stdout)
    assert stop_body["ok"] is True
    assert stop_body["data"]["stopped"] is True
    assert not (inst_dir / "logs" / "runtime.pid").exists()

    res_status_after = _run_cli_subprocess(
        ["status", "--port", str(port), "--json"], cwd=inst_dir, env=env
    )
    assert res_status_after.returncode == 0
    after_body = json.loads(res_status_after.stdout)
    assert after_body["data"]["running"] is False
    assert after_body["data"]["pid_alive"] is False


def test_cli_json_error_envelope_and_exit_code_2(tmp_path: Path) -> None:
    # Bad CLI flag -> exit 2, JSON envelope on stdout, zero stderr
    res_bad = _run_cli_subprocess(["status", "--bogus-flag", "--json"], cwd=tmp_path)
    assert res_bad.returncode == 2
    assert res_bad.stderr == ""
    body = json.loads(res_bad.stdout)
    assert body["ok"] is False
    assert body["error_code"] == "INVALID_ARGUMENTS"
    assert body["next_action"]
    assert "fix_hint" not in body

    # Raw secret passed to --api-key-env -> rejected with exit 2
    res_sec = _run_cli_subprocess(
        ["init", str(tmp_path), "--api-key-env", "sk-12345-raw", "--json"], cwd=tmp_path
    )
    assert res_sec.returncode == 2
    assert res_sec.stderr == ""
    sec_body = json.loads(res_sec.stdout)
    assert sec_body["ok"] is False
    assert sec_body["error_code"] == "INVALID_ARGUMENTS"

    # Corrupt config.json -> exit 2 on strict commands
    (tmp_path / "config.json").write_text("{corrupt json", encoding="utf-8")
    res_corrupt = _run_cli_subprocess(["probe", "--json"], cwd=tmp_path)
    assert res_corrupt.returncode == 2
    assert res_corrupt.stderr == ""
    corrupt_body = json.loads(res_corrupt.stdout)
    assert corrupt_body["ok"] is False
    assert corrupt_body["error_code"] == "INVALID_CONFIG"
    assert corrupt_body["next_action"]


def test_cli_worker_daemon_lifecycle_and_doctor_remote_health(tmp_path: Path) -> None:
    inst_dir = tmp_path / "worker-inst"
    inst_dir.mkdir()
    (inst_dir / "connectors").mkdir()
    (inst_dir / "connectors" / "__init__.py").write_text("", encoding="utf-8")
    (inst_dir / "connectors" / "demo.py").write_text(_DEMO_CONNECTOR_SOURCE, encoding="utf-8")

    port = _find_free_port()
    env = dict(os.environ)
    env["DUPLEX_WORKER_ASR_PLUGIN"] = "connectors.demo:DemoASR"
    env["DUPLEX_WORKER_TURN_DETECTOR_PLUGIN"] = "connectors.demo:DemoTurnDetector"
    env["DUPLEX_WORKER_TTS_PLUGIN"] = "connectors.demo:DemoTTS"
    env.pop("DUPLEX_WORKER_TOKEN", None)

    try:
        res_w = _run_cli_subprocess(
            ["worker", "--host", "127.0.0.1", "--port", str(port), "--daemon", "--timeout", "15", "--json"],
            cwd=inst_dir,
            env=env,
        )
        assert res_w.returncode == 0, res_w.stdout
        assert res_w.stderr == ""
        w_body = json.loads(res_w.stdout)
        assert w_body["ok"] is True
        assert w_body["data"]["ready"] is True
        assert (inst_dir / "logs" / "worker.pid").is_file()

        # Init thin-client config pointing to this LAN worker and verify doctor checks /v1/health!
        res_init = _run_cli_subprocess(
            [
                "init",
                str(inst_dir),
                "--remote-url",
                f"http://127.0.0.1:{port}",
                "--coordinator",
                "connectors.demo:DemoAgent",
                "--no-local-endpoints",
                "--json",
            ],
            cwd=inst_dir,
            env=env,
        )
        assert res_init.returncode == 0

        res_doc = _run_cli_subprocess(
            ["doctor", "--skip-probe", "--no-local-endpoints", "--json"],
            cwd=inst_dir,
            env=env,
        )
        assert res_doc.returncode == 0, res_doc.stdout
        doc_body = json.loads(res_doc.stdout)
        assert doc_body["ok"] is True
        assert doc_body["data"]["speech"]["remote_worker"]["ready"] is True
    finally:
        res_stop = _run_cli_subprocess(["stop", "--worker", "--json"], cwd=inst_dir, env=env)

    assert res_stop.returncode == 0
    assert json.loads(res_stop.stdout)["data"]["stopped"] is True


# ---------------------------------------------------------------------------
# 4. Pure v1 HTTP GET /health + WS /ws/duplex (4 C->S, 8 S->C, <III, TaskHub)
# ---------------------------------------------------------------------------


def test_v1_http_health_and_ws_protocol_complete(tmp_path: Path) -> None:
    cfg = AppConfig(config_file=tmp_path / "config.json", preload_models=False)
    asr = _StubASR()
    td = _StubTurnDetector()
    tts = _StubTTS()
    agent = _StubAgent()
    worker = _StubWorker()
    hub = TaskHub(worker=worker, sessions_dir=tmp_path / "sessions")

    app = create_app(
        config=cfg,
        asr=asr,
        turn_detector=td,
        tts=tts,
        agent=agent,
        worker=worker,
        task_hub=hub,
    )

    # Mandatory VoiceAgentMiddleware wraps the coordinator
    assert isinstance(app.state.runtime.agent, VoiceAgentMiddleware)

    with TestClient(app) as client:
        # Exact Blueprint §5.1A GET /health schema + additive UX diagnostic fields
        resp = client.get("/health")
        assert resp.status_code == 200
        h = resp.json()
        assert h == {
            "ok": True,
            "ready": True,
            "phase": "ready",
            "version": "1",
            "audio": {"in_hz": 16000, "out_hz": 24000},
            "tts_speed": cfg.tts_speed,
            "active_sessions": 0,
            "active_tasks": 0,
            "models": {
                "asr": cfg.backends.asr,
                "turn_detector": cfg.backends.turn_detector,
                "agent": cfg.coordinator_agent.plugin,
                "tts": cfg.backends.tts,
            },
            "error": None,
            "loading_stage": None,
            "model_status": {
                "asr": "ready",
                "turn_detector": "ready",
                "tts": "ready",
                "agent": "ready",
            },
            "model_errors": {},
        }

        # Removed legacy routes MUST return 404
        assert client.get("/api/health").status_code == 404
        assert client.post("/api/config", json={"tts_speed": 1.2}).status_code == 404
        assert client.post("/api/reset").status_code == 404
        for dead in ("/", "/api/onboarding/status", "/api/onboarding/discover", "/api/plugins", "/api/test/inject-text"):
            assert client.get(dead).status_code == 404

        seen_s2c_types: set[str] = set()
        binary_frames: list[bytes] = []

        # Default /ws/duplex (without ?v=1) speaks pure Wire Contract v1 directly
        with client.websocket_connect("/ws/duplex") as ws:
            # 1. Handshake session events
            ev1 = ws.receive_json()
            ev2 = ws.receive_json()
            assert ev1["type"] == "session"
            assert ev2["type"] == "session" and ev2["ready"] is True and ev2["session_id"]
            seen_s2c_types.add("session")

            # Active session count reflected on /health
            assert client.get("/health").json()["active_sessions"] == 1

            # 2. C->S config
            ws.send_json({"type": "config", "tts_speed": 1.45})
            cfg_ev = ws.receive_json()
            assert cfg_ev["type"] == "session"
            assert cfg_ev["tts_speed"] == pytest.approx(1.45)

            # 3. C->S error check (unknown event)
            ws.send_json({"type": "not_a_v1_event"})
            err_ev = ws.receive_json()
            assert err_ev["type"] == "error"
            assert err_ev["code"] == "UNKNOWN_EVENT"
            assert err_ev["recoverable"] is True
            seen_s2c_types.add("error")

            # 4. C->S text -> expect state, transcript, subtitle, <III binary PCM, tts_done
            ws.send_json({"type": "text", "text": "Hello v1"})
            subtitles: list[dict[str, Any]] = []
            transcripts: list[dict[str, Any]] = []
            turn_id = -1
            for _ in range(40):
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    binary_frames.append(msg["bytes"])
                elif msg.get("text") is not None:
                    ev = json.loads(msg["text"])
                    seen_s2c_types.add(ev["type"])
                    if ev["type"] == "subtitle":
                        subtitles.append(ev)
                    elif ev["type"] == "transcript":
                        transcripts.append(ev)
                    elif ev["type"] == "tts_done":
                        turn_id = ev["turn_id"]
                        break

            assert turn_id >= 1
            assert len(subtitles) >= 1
            assert {"turn_id", "seq", "clause_id", "text"} <= set(subtitles[0].keys())
            assert any(t["role"] == "user" and t["final"] is True for t in transcripts)
            assert any(t["role"] == "assistant" and t["final"] is True for t in transcripts)
            assert len(binary_frames) >= 1
            t_id, seq, sr = struct.unpack(AUDIO_FRAME_HEADER_FMT, binary_frames[0][:AUDIO_FRAME_HEADER_SIZE])
            assert t_id == turn_id
            assert seq == subtitles[0]["seq"]
            assert sr == 24000
            pcm_payload = binary_frames[0][AUDIO_FRAME_HEADER_SIZE:]
            assert len(pcm_payload) > 0 and len(pcm_payload) % 2 == 0

            # 5. C->S playback_done
            ws.send_json({"type": "playback_done", "turn_id": turn_id})

            # 6. C->S binary raw 16kHz PCM16
            ws.send_bytes(float32_to_pcm16_bytes(np.zeros(2560, dtype=np.float32)))

            # 6b. C->S cancel (stops speaking cleanly WITHOUT clearing history)
            resets_before_cancel = agent.reset_calls
            ws.send_json({"type": "cancel"})
            cancel_events: list[dict[str, Any]] = []
            for _ in range(10):
                ev = ws.receive_json()
                seen_s2c_types.add(ev["type"])
                cancel_events.append(ev)
                if ev["type"] == "state" and ev.get("reason") == "cancel":
                    break
            assert any(
                e["type"] == "audio_clear" and e.get("reason") == "cancel"
                for e in cancel_events
            )
            assert any(
                e["type"] == "state" and e.get("state") == "idle" and e.get("reason") == "cancel"
                for e in cancel_events
            )
            assert agent.reset_calls == resets_before_cancel

            # 7. TaskHub task event broadcast on v1 WS
            engine = next(iter(app.state.active_engines))
            # Emit task update via TaskHub -> engine listener -> WS `task` event
            ws.send_json({"type": "reset", "reset_history": True})
            reset_events: list[dict[str, Any]] = []
            for _ in range(20):
                ev = ws.receive_json()
                seen_s2c_types.add(ev["type"])
                reset_events.append(ev)
                if ev["type"] == "audio_clear":
                    break
            assert any(e["type"] == "audio_clear" for e in reset_events)

            # Submit a task through TaskHub on the running portal loop
            async def _trigger_task() -> None:
                await hub.delegate_task("Run build", title="Build project")

            client.portal.call(_trigger_task)
            task_ev: dict[str, Any] | None = None
            for _ in range(20):
                ev = ws.receive_json()
                seen_s2c_types.add(ev["type"])
                if ev["type"] == "task":
                    task_ev = ev
                    break
            assert task_ev is not None
            assert task_ev["title"] == "Build project"
            assert task_ev["status"] == "running"
            assert client.get("/health").json()["active_tasks"] == 1
            assert engine is not None

        # Verify ALL 8 v1 S->C event types were received!
        assert {
            "session",
            "state",
            "subtitle",
            "transcript",
            "tts_done",
            "audio_clear",
            "task",
            "error",
        } <= seen_s2c_types


def test_pack_tts_audio_frame_wire_format() -> None:
    samples = np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
    frame = pack_tts_audio_frame(7, 3, 24000, samples)
    assert len(frame) == 12 + 4 * 2
    assert struct.unpack("<III", frame[:12]) == (7, 3, 24000)


# ---------------------------------------------------------------------------
# 5. Pure v1 query params (?v=1, ?debug=1) & DialogueAgent.task_updates()
# ---------------------------------------------------------------------------


def test_v1_ws_query_params_and_agent_task_updates(tmp_path: Path) -> None:
    class _TaskEmittingAgent(_StubAgent):
        def __init__(self) -> None:
            super().__init__()
            self._task_queue: asyncio.Queue[TaskUpdate | None] = asyncio.Queue()

        def push_task(self, update: TaskUpdate) -> None:
            self._task_queue.put_nowait(update)

        async def task_updates(self) -> AsyncIterator[TaskUpdate]:
            while True:
                item = await self._task_queue.get()
                if item is None:
                    return
                yield item

    cfg = AppConfig(config_file=tmp_path / "config.json", preload_models=False)
    agent = _TaskEmittingAgent()
    app = create_app(
        config=cfg,
        asr=_StubASR(),
        turn_detector=_StubTurnDetector(),
        tts=_StubTTS(),
        agent=agent,
    )

    with TestClient(app) as client:
        # Legacy HTTP routes are gone (404)
        assert client.get("/api/health").status_code == 404
        assert client.post("/api/config", json={"tts_speed": 1.35}).status_code == 404
        assert client.post("/api/reset").status_code == 404

        # 1. Default /ws/duplex streams agent.task_updates() as v1 `task` events & updates /health active_tasks
        with client.websocket_connect("/ws/duplex") as ws:
            ev1 = ws.receive_json()
            ev2 = ws.receive_json()
            assert ev1["type"] == "session"
            assert ev2["type"] == "session" and ev2["ready"] is True and ev2["session_id"]

            async def _push(upd: TaskUpdate) -> None:
                agent.push_task(upd)

            client.portal.call(_push, TaskUpdate("t3-1", "Inspect repo", "running", "Scanning files"))
            t_run = ws.receive_json()
            assert t_run == {
                "type": "task",
                "task_id": "t3-1",
                "title": "Inspect repo",
                "status": "running",
                "summary": "Scanning files",
            }
            assert client.get("/health").json()["active_tasks"] == 1

            client.portal.call(_push, TaskUpdate("t3-1", "Inspect repo", "needs_input", "Include tests?"))
            t_need = ws.receive_json()
            assert t_need["type"] == "task" and t_need["status"] == "needs_input"
            assert t_need["summary"] == "Include tests?"
            assert client.get("/health").json()["active_tasks"] == 1

            client.portal.call(_push, TaskUpdate("t3-1", "Inspect repo", "done", "Finished cleanly."))
            t_done = ws.receive_json()
            assert t_done == {
                "type": "task",
                "task_id": "t3-1",
                "title": "Inspect repo",
                "status": "done",
                "summary": "Finished cleanly.",
            }
            assert client.get("/health").json()["active_tasks"] == 0

        # 2. Optional ?v=1 and ?debug=1 query params are accepted harmlessly on pure v1 /ws/duplex
        with client.websocket_connect("/ws/duplex?v=1&debug=1") as ws:
            s1 = ws.receive_json()
            s2 = ws.receive_json()
            assert s1["type"] == "session"
            assert s2["type"] == "session" and s2["ready"] is True and s2["session_id"]

            ws.send_bytes(float32_to_pcm16_bytes(np.zeros(2560, dtype=np.float32)))
            jev_ev = ws.receive_json()
            assert jev_ev["type"] == "jev"


def test_server_dynamic_userspace_resolution_and_error_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inst_dir = tmp_path / "dyn_inst"
    (inst_dir / "connectors").mkdir(parents=True)
    (inst_dir / "connectors" / "__init__.py").write_text("", encoding="utf-8")
    worker_ext = '''
class DemoWorker(WorkerBackend):
    async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None:
        pass
    async def cancel(self, task_id: str) -> bool:
        return False
    async def updates(self):
        if False:
            yield TaskUpdate(task_id="", title="", status="done")
'''
    (inst_dir / "connectors" / "dyn_demo.py").write_text(
        _DEMO_CONNECTOR_SOURCE
        + "\nfrom afterslowly.core.interfaces import TaskUpdate, WorkerBackend\n"
        + worker_ext,
        encoding="utf-8",
    )

    cfg_path = inst_dir / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "version": 2,
                "coordinator_agent": {
                    "plugin": "connectors.dyn_demo:DemoAgent",
                    "extra": {"system_prompt_append": "Always stay concise."},
                },
                "worker_agent": {
                    "enabled": True,
                    "mode": "async_delegate",
                    "plugin": "connectors.dyn_demo:DemoWorker",
                },
                "backends": {
                    "asr": "connectors.dyn_demo:DemoASR",
                    "turn_detector": "connectors.dyn_demo:DemoTurnDetector",
                    "tts": "connectors.dyn_demo:DemoTTS",
                },
            }
        ),
        encoding="utf-8",
    )

    try:
        cfg = AppConfig(config_file=cfg_path, preload_models=False)
        app = create_app(config=cfg)
        with TestClient(app) as client:
            # Before first load: phase == "loading"
            h_before = client.get("/health").json()
            assert h_before["ready"] is False
            assert h_before["phase"] == "loading"

            # Connecting to default /ws/duplex triggers dynamic loading via PluginRegistry
            with client.websocket_connect("/ws/duplex") as ws:
                last_session = None
                for _ in range(10):
                    ev = ws.receive_json()
                    if ev["type"] == "session" and ev.get("session_id"):
                        last_session = ev
                        break
                assert last_session is not None
                assert last_session["ready"] is True
                assert last_session["phase"] == "ready"

            # Coordinator wrapped in mandatory VoiceAgentMiddleware & TaskHub wired
            assert isinstance(app.state.runtime.agent, VoiceAgentMiddleware)
            assert "Always stay concise." in app.state.runtime.agent.system_prompt
            assert app.state.runtime.task_hub is not None
            assert app.state.runtime.task_hub.has_worker is True

        # Backend load failure -> phase == "error", ok == False
        bad_cfg = AppConfig(config_file=tmp_path / "bad_config.json", preload_models=False)
        bad_cfg.coordinator_agent.plugin = "nonexistent-broken-plugin"
        bad_app = create_app(
            config=bad_cfg,
            asr=_StubASR(),
            turn_detector=_StubTurnDetector(),
            tts=_StubTTS(),
        )
        with TestClient(bad_app) as client:
            for ws_path in ("/ws/duplex", "/ws/duplex?v=1"):
                with client.websocket_connect(ws_path) as ws:
                    saw_err = False
                    for _ in range(10):
                        ev = ws.receive_json()
                        if ev["type"] == "error" and ev["code"] == "BACKEND_LOAD_FAILED":
                            assert ev["recoverable"] is False
                            saw_err = True
                            break
                    assert saw_err is True
            h_err = client.get("/health").json()
            assert h_err["ok"] is False
            assert h_err["ready"] is False
            assert h_err["phase"] == "error"
            assert h_err["loading_stage"] is None
            assert h_err["error"] and "agent:" in h_err["error"]
            assert h_err["model_status"] == {
                "asr": "ready",
                "turn_detector": "ready",
                "tts": "ready",
                "agent": "error",
            }
            assert "agent" in h_err["model_errors"] and h_err["model_errors"]["agent"]
    finally:
        for mod_name in list(sys.modules):
            if mod_name == "connectors" or mod_name.startswith("connectors."):
                sys.modules.pop(mod_name, None)
        sys.path[:] = [p for p in sys.path if p != str(inst_dir.resolve())]


def test_cli_serve_compat_alias_parser_and_already_running(tmp_path: Path) -> None:
    from afterslowly.runtime.cli import build_parser

    parser = build_parser()
    parsed = parser.parse_args(["serve", "--host", "127.0.0.1", "--port", "9999"])
    assert parsed.command == "serve"
    assert parsed.host == "127.0.0.1"
    assert parsed.port == 9999

    # Simulate an already-running daemon PID (current test process PID)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True)
    (logs_dir / "runtime.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    res = _run_cli_subprocess(["start", "--daemon", "--json"], cwd=tmp_path)
    assert res.returncode == 1
    assert res.stderr == ""
    body = json.loads(res.stdout)
    assert body["ok"] is False
    assert body["error_code"] == "ALREADY_RUNNING"
    assert body["next_action"]


# ---------------------------------------------------------------------------
# 6. UX Audit Batch 1-3 regression tests (presets, pre-flight, recovery, worker probe)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_server_fast_preflight_skips_heavy_speech_on_agent_auth_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MISSING_PREFLIGHT_KEY_XYZ", raising=False)

    class _TrackingASR(_StubASR):
        def __init__(self) -> None:
            super().__init__()
            self._loaded = False
            self.load_called = False

        def load(self) -> None:
            self.load_called = True
            self._loaded = True

    class _TrackingTD(_StubTurnDetector):
        def __init__(self) -> None:
            super().__init__()
            self._loaded = False
            self.load_called = False

        def load(self) -> None:
            self.load_called = True
            self._loaded = True

    class _TrackingTTS(_StubTTS):
        def __init__(self) -> None:
            super().__init__()
            self._loaded = False
            self.load_called = False

        def load(self) -> None:
            self.load_called = True
            self._loaded = True

    cfg = AppConfig(config_file=tmp_path / "config.json", preload_models=False)
    cfg.coordinator_agent.plugin = "openai-compatible"
    cfg.coordinator_agent.base_url = "https://api.openai.com/v1"
    cfg.coordinator_agent.api_key_env = "MISSING_PREFLIGHT_KEY_XYZ"

    asr = _TrackingASR()
    td = _TrackingTD()
    tts = _TrackingTTS()
    app = create_app(config=cfg, asr=asr, turn_detector=td, tts=tts)

    await app.state.runtime.ensure_loaded()

    # Fast pre-flight MUST abort BEFORE loading heavy speech models
    assert asr.load_called is False
    assert td.load_called is False
    assert tts.load_called is False

    health = app.state.runtime.v1_health_payload(active_sessions=0)
    assert health["ok"] is False
    assert health["ready"] is False
    assert health["phase"] == "error"
    assert health["loading_stage"] is None
    assert health["model_status"] == {
        "asr": "unloaded",
        "turn_detector": "unloaded",
        "tts": "unloaded",
        "agent": "error",
    }
    assert "MISSING_PREFLIGHT_KEY_XYZ" in (health["error"] or "")
    assert "MISSING_PREFLIGHT_KEY_XYZ" in health["model_errors"]["agent"]


def test_cli_init_provider_presets_overrides_and_no_set_active(tmp_path: Path) -> None:
    active_ptr = tmp_path / "active-instance"
    env = dict(os.environ)
    env["AFTERSLOWLY_ACTIVE_INSTANCE_FILE"] = str(active_ptr)
    env["OPENAI_API_KEY"] = "sk-should-not-interfere-with-presets"

    expected_presets = {
        "ollama": ("ollama", "http://127.0.0.1:11434/v1", None, "qwen2.5:7b"),
        "lmstudio": ("lmstudio", "http://127.0.0.1:1234/v1", None, "local-model"),
        "deepseek": ("deepseek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-chat"),
        "openrouter": ("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openai/gpt-4o-mini"),
        "groq": ("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    }

    for name, (exp_prov, exp_url, exp_key, exp_model) in expected_presets.items():
        d = tmp_path / f"inst-{name}"
        res = _run_cli_subprocess(
            ["init", str(d), "--coordinator", name, "--no-local-endpoints", "--json"],
            cwd=tmp_path,
            env=env,
        )
        assert res.returncode == 0, res.stdout
        assert res.stderr == ""
        body = json.loads(res.stdout)
        coord = body["data"]["coordinator_agent"]
        assert coord["plugin"] == "openai-compatible"
        assert coord["provider"] == exp_prov
        assert coord["base_url"] == exp_url
        assert coord["api_key_env"] == exp_key
        assert coord["model"] == exp_model
        assert stat.S_IMODE((d / ".env").stat().st_mode) == 0o600
        assert active_ptr.read_text(encoding="utf-8").strip() == str(d.resolve())

    # Explicit overrides win over preset defaults, and --no-set-active preserves pointer
    prev_ptr = active_ptr.read_text(encoding="utf-8")
    custom_dir = tmp_path / "inst-override"
    res_ov = _run_cli_subprocess(
        [
            "init",
            str(custom_dir),
            "--coordinator",
            "ollama",
            "--coordinator-model",
            "llama3.2",
            "--coordinator-base-url",
            "http://192.168.1.50:11434/v1",
            "--api-key-env",
            "CUSTOM_OLLAMA_KEY",
            "--no-set-active",
            "--no-local-endpoints",
            "--json",
        ],
        cwd=tmp_path,
        env=env,
    )
    assert res_ov.returncode == 0, res_ov.stdout
    ov_body = json.loads(res_ov.stdout)
    coord_ov = ov_body["data"]["coordinator_agent"]
    assert coord_ov["base_url"] == "http://192.168.1.50:11434/v1"
    assert coord_ov["api_key_env"] == "CUSTOM_OLLAMA_KEY"
    assert coord_ov["model"] == "llama3.2"
    assert ov_body["data"]["active_instance_file"] is None
    assert active_ptr.read_text(encoding="utf-8") == prev_ptr


def test_cli_repo_root_cwd_safety_suggests_home_instance(tmp_path: Path) -> None:
    fake_repo = tmp_path / "fake-repo"
    (fake_repo / "afterslowly").mkdir(parents=True)
    (fake_repo / "afterslowly" / "__init__.py").write_text("__version__ = '0.1.0'\n", encoding="utf-8")

    env = dict(os.environ)
    env["AFTERSLOWLY_ACTIVE_INSTANCE_FILE"] = str(tmp_path / "active-instance")
    env["XDG_CONFIG_HOME"] = str(tmp_path / "empty-xdg")
    env.pop("DUPLEX_CONFIG_FILE", None)
    env.pop("DUPLEX_HOST", None)
    env.pop("DUPLEX_PORT", None)
    free_port = _find_free_port()

    # Invoke via installed console script (or -I/-c) so fake_repo/afterslowly doesn't shadow package import
    cli_bin = Path(sys.executable).parent / "afterslowly"
    cmd_prefix = (
        [str(cli_bin)]
        if cli_bin.is_file()
        else [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, %r); from afterslowly.runtime.cli import main; main()" % str(REPO_ROOT),
        ]
    )

    for argv in (
        ["discover", "--no-local-endpoints", "--json"],
        ["doctor", "--skip-probe", "--no-local-endpoints", "--json"],
        ["start", "--daemon", "--port", str(free_port), "--json"],
        ["status", "--port", str(free_port), "--json"],
        ["stop", "--json"],
    ):
        res = subprocess.run(
            [*cmd_prefix, *argv],
            cwd=str(fake_repo),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=25.0,
            check=False,
        )
        assert res.stderr == "", f"Unexpected stderr for {argv}: {res.stderr}"
        body = json.loads(res.stdout)
        next_action = body.get("next_action") or ""
        assert "afterslowly init ~/my-afterslowly --json" in next_action, (
            f"Expected ~/my-afterslowly guidance for {argv}, got: {next_action!r}"
        )
        assert "init ." not in next_action


def test_cli_invalid_config_force_recovery_doctor_exit_2_and_warnings(tmp_path: Path) -> None:
    inst_dir = tmp_path / "broken-inst"
    inst_dir.mkdir()
    env = dict(os.environ)
    env["AFTERSLOWLY_ACTIVE_INSTANCE_FILE"] = str(tmp_path / "active-instance")

    # 1. Invalid config.json -> doctor exits 2, init without --force exits 2
    broken_payload = '{"tts_speed": 0.1}\n'
    (inst_dir / "config.json").write_text(broken_payload, encoding="utf-8")

    res_doc = _run_cli_subprocess(
        ["doctor", "--skip-probe", "--no-local-endpoints", "--json"], cwd=inst_dir, env=env
    )
    assert res_doc.returncode == 2
    assert res_doc.stderr == ""
    doc_body = json.loads(res_doc.stdout)
    assert doc_body["ok"] is False
    assert doc_body["error_code"] == "INVALID_CONFIG"
    assert "--force" in (doc_body["next_action"] or "")

    res_init_no_force = _run_cli_subprocess(
        ["init", str(inst_dir), "--no-local-endpoints", "--json"], cwd=inst_dir, env=env
    )
    assert res_init_no_force.returncode == 2
    assert json.loads(res_init_no_force.stdout)["error_code"] == "INVALID_CONFIG"

    # 2. init --force backs up broken config to config.json.bak and writes fresh clean config
    res_init_force = _run_cli_subprocess(
        ["init", str(inst_dir), "--force", "--no-local-endpoints", "--json"],
        cwd=inst_dir,
        env=env,
    )
    assert res_init_force.returncode == 0, res_init_force.stdout
    assert res_init_force.stderr == ""
    force_body = json.loads(res_init_force.stdout)
    assert force_body["ok"] is True
    bak_path = inst_dir / "config.json.bak"
    assert bak_path.is_file()
    assert bak_path.read_text(encoding="utf-8") == broken_payload
    assert force_body["data"]["backed_up_config"] == str(bak_path)

    # 3. Unknown / misplaced keys emit actionable warnings in doctor --json
    raw_cfg = json.loads((inst_dir / "config.json").read_text(encoding="utf-8"))
    raw_cfg["tts_voice"] = "serena"
    raw_cfg["unknown_top_key"] = 123
    raw_cfg["coordinator_agent"]["system_prompt_append"] = "Speak slowly."
    raw_cfg["coordinator_agent"]["extra"] = {"system_prompt": "Custom override"}
    raw_cfg["worker_agent"]["cwd"] = "/tmp"
    (inst_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    res_warn = _run_cli_subprocess(
        ["doctor", "--skip-probe", "--no-local-endpoints", "--json"], cwd=inst_dir, env=env
    )
    assert res_warn.stderr == ""
    warn_body = json.loads(res_warn.stdout)
    warnings = warn_body["data"]["warnings"]
    joined = "\n".join(warnings)
    assert "coordinator_agent.extra.system_prompt_append" in joined
    assert "DUPLEX_TTS_VOICE" in joined
    assert "unknown_top_key" in joined
    assert "coordinator_agent.extra.system_prompt" in joined
    assert "worker_agent.extra.cwd" in joined


def test_cli_probe_worker_auto_and_explicit_kind(tmp_path: Path) -> None:
    inst_dir = tmp_path / "worker-probe-inst"
    (inst_dir / "connectors").mkdir(parents=True)
    (inst_dir / "sessions").mkdir(parents=True)
    (inst_dir / "connectors" / "__init__.py").write_text("", encoding="utf-8")
    (inst_dir / "connectors" / "dummy_worker.py").write_text(
        '''from __future__ import annotations
import asyncio
from collections.abc import AsyncIterator
from afterslowly.core.interfaces import TaskUpdate, WorkerBackend

class DummyWorker(WorkerBackend):
    def __init__(self) -> None:
        self._q: asyncio.Queue[TaskUpdate | None] = asyncio.Queue()

    async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None:
        await self._q.put(TaskUpdate(task_id=task_id, title="Probe", status="running"))

    async def cancel(self, task_id: str) -> bool:
        await self._q.put(TaskUpdate(task_id=task_id, title="Probe", status="cancelled"))
        return True

    async def updates(self) -> AsyncIterator[TaskUpdate]:
        while (item := await self._q.get()) is not None:
            yield item

    async def close(self) -> None:
        self._q.put_nowait(None)

class SilentStubWorker(WorkerBackend):
    async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None:
        pass
    async def cancel(self, task_id: str) -> bool:
        return False
    async def updates(self) -> AsyncIterator[TaskUpdate]:
        if False:
            yield TaskUpdate(task_id="", title="", status="done")
''',
        encoding="utf-8",
    )

    # 1. Auto-detection detects WorkerBackend subclass without passing --kind
    res_auto = _run_cli_subprocess(
        ["probe", "--plugin", "connectors.dummy_worker:DummyWorker", "--json"],
        cwd=inst_dir,
    )
    assert res_auto.returncode == 0, res_auto.stdout
    assert res_auto.stderr == ""
    auto_body = json.loads(res_auto.stdout)
    assert auto_body["ok"] is True
    assert auto_body["data"]["kind"] == "worker"
    assert auto_body["data"]["verified_capabilities"]["worker_submit"] is True
    assert auto_body["data"]["verified_capabilities"]["worker_cancel"] is True
    assert auto_body["data"]["metrics"]["updates_observed"] >= 1
    assert list((inst_dir / "sessions").iterdir()) == []

    # 2. Explicit --kind worker also works on minimal silent stub worker
    res_stub = _run_cli_subprocess(
        ["probe", "--kind", "worker", "--plugin", "connectors.dummy_worker:SilentStubWorker", "--json"],
        cwd=inst_dir,
    )
    assert res_stub.returncode == 0, res_stub.stdout
    assert json.loads(res_stub.stdout)["data"]["kind"] == "worker"

    # 3. Explicit --kind agent on a WorkerBackend fails cleanly pointing to --kind worker
    res_wrong = _run_cli_subprocess(
        ["probe", "--kind", "agent", "--plugin", "connectors.dummy_worker:DummyWorker", "--json"],
        cwd=inst_dir,
    )
    assert res_wrong.returncode == 1
    wrong_body = json.loads(res_wrong.stdout)
    assert wrong_body["ok"] is False
    assert wrong_body["error_code"] == "INVALID_AGENT_PLUGIN"
    assert "--kind worker" in (wrong_body["next_action"] or "")


def test_cli_discover_distinguishes_external_provider_keys(tmp_path: Path) -> None:
    env = dict(os.environ)
    for k in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "DEEPSEEK_API_KEY",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
    ):
        env.pop(k, None)
    secret_ant = "sk-ant-EXTERNAL-SECRET-9999"
    env["ANTHROPIC_API_KEY"] = secret_ant
    env["AFTERSLOWLY_ACTIVE_INSTANCE_FILE"] = str(tmp_path / "active-instance")

    res = _run_cli_subprocess(
        ["discover", "--no-local-endpoints", "--json"], cwd=tmp_path, env=env
    )
    assert res.returncode == 0
    assert res.stderr == ""
    assert secret_ant not in res.stdout
    body = json.loads(res.stdout)
    data = body["data"]
    assert data["detected_builtin_keys"] == []
    assert data["detected_external_keys"] == ["ANTHROPIC_API_KEY"]
    assert "OPENAI_API_KEY" in data["supported_builtin_keys"]
    hints_text = " ".join(data["recommended_preset"]["hints"])
    assert "ANTHROPIC_API_KEY" in hints_text
    assert "No local LLM server or API key env var detected" not in hints_text


def test_cli_start_daemon_error_cleans_zombie_and_status_error_and_timeouts(tmp_path: Path) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading
    from afterslowly.runtime.cli import _read_pid_and_port, _uses_local_mlx

    inst_dir = tmp_path / "zombie-check"
    (inst_dir / "connectors").mkdir(parents=True)
    (inst_dir / "connectors" / "__init__.py").write_text("", encoding="utf-8")
    (inst_dir / "connectors" / "demo.py").write_text(_DEMO_CONNECTOR_SOURCE, encoding="utf-8")

    cfg_path = inst_dir / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "version": 2,
                "coordinator_agent": {
                    "plugin": "openai-compatible",
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "base_url": "https://api.openai.com/v1",
                    "api_key_env": "MISSING_ZOMBIE_TEST_KEY",
                },
                "backends": {
                    "asr": "connectors.demo:DemoASR",
                    "turn_detector": "connectors.demo:DemoTurnDetector",
                    "tts": "connectors.demo:DemoTTS",
                },
            }
        ),
        encoding="utf-8",
    )

    env = dict(os.environ)
    env.pop("MISSING_ZOMBIE_TEST_KEY", None)
    env["AFTERSLOWLY_ACTIVE_INSTANCE_FILE"] = str(tmp_path / "active-instance")
    port = _find_free_port()

    res_start = _run_cli_subprocess(
        ["start", "--daemon", "--port", str(port), "--timeout", "15", "--json"],
        cwd=inst_dir,
        env=env,
    )
    assert res_start.returncode == 1
    assert res_start.stderr == ""
    body = json.loads(res_start.stdout)
    assert body["ok"] is False
    assert body["error_code"] == "RUNTIME_LOAD_ERROR"
    assert "MISSING_ZOMBIE_TEST_KEY" in (body["reason"] or "")
    # Zombie process & runtime.pid MUST be cleaned up!
    assert not (inst_dir / "logs" / "runtime.pid").exists()
    spawned_pid = int(body["data"]["pid"])
    with pytest.raises(ProcessLookupError):
        os.kill(spawned_pid, 0)

    # status --json when running && phase == "error" -> exact stop && doctor next_action
    class _ErrorHealthHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            payload = json.dumps(
                {"ok": False, "ready": False, "phase": "error", "error": "agent: bad key"}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    err_port = _find_free_port()
    srv = HTTPServer(("127.0.0.1", err_port), _ErrorHealthHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        (inst_dir / "logs").mkdir(parents=True, exist_ok=True)
        (inst_dir / "logs" / "runtime.pid").write_text(f"{os.getpid()}\n{err_port}\n", encoding="utf-8")
        res_st = _run_cli_subprocess(["status", "--json"], cwd=inst_dir, env=env)
        assert res_st.returncode == 0
        st_body = json.loads(res_st.stdout)
        assert st_body["data"]["running"] is True
        assert st_body["data"]["phase"] == "error"
        assert st_body["data"]["port"] == err_port
        assert "afterslowly stop --json && afterslowly doctor --json" in (
            st_body["next_action"] or ""
        )
    finally:
        srv.shutdown()
        srv.server_close()

    # Single-line runtime.pid backward compatibility + MLX timeout helper
    single_pid = tmp_path / "single.pid"
    single_pid.write_text("4242\n", encoding="utf-8")
    assert _read_pid_and_port(single_pid) == (4242, None)
    dual_pid = tmp_path / "dual.pid"
    dual_pid.write_text("4242\n18765\n", encoding="utf-8")
    assert _read_pid_and_port(dual_pid) == (4242, 18765)

    mlx_cfg = AppConfig(config_file=tmp_path / "mlx.json")
    assert _uses_local_mlx(mlx_cfg) is True
    mlx_cfg.backends.asr = "remote-http"
    mlx_cfg.backends.turn_detector = "remote-http"
    mlx_cfg.backends.tts = "remote-http"
    assert _uses_local_mlx(mlx_cfg) is False


def test_server_configure_logging_configures_connectors_logger() -> None:
    root = logging.getLogger()
    pkg = logging.getLogger("afterslowly")
    conn = logging.getLogger("connectors")

    saved_root_handlers = list(root.handlers)
    saved_pkg_handlers, saved_pkg_level = list(pkg.handlers), pkg.level
    saved_conn_handlers, saved_conn_level = list(conn.handlers), conn.level

    try:
        # Remove any root StreamHandler to test standalone daemon logging setup
        root.handlers = [h for h in root.handlers if not isinstance(h, logging.StreamHandler)]
        pkg.handlers.clear()
        conn.handlers.clear()

        configure_logging("INFO")

        assert pkg.level == logging.INFO
        assert conn.level == logging.INFO
        pkg_stream = [h for h in pkg.handlers if isinstance(h, logging.StreamHandler)]
        conn_stream = [h for h in conn.handlers if isinstance(h, logging.StreamHandler)]
        assert len(pkg_stream) == 1
        assert len(conn_stream) == 1
        assert pkg_stream[0] is conn_stream[0]
        assert conn_stream[0].level == logging.INFO
        assert conn_stream[0].formatter is not None
        assert conn_stream[0].formatter._fmt == LOG_FORMAT

        # Idempotent re-configuration updates level without duplicating handlers
        configure_logging("DEBUG")
        assert pkg.level == logging.DEBUG
        assert conn.level == logging.DEBUG
        assert conn_stream[0].level == logging.DEBUG
        assert len([h for h in conn.handlers if isinstance(h, logging.StreamHandler)]) == 1

        # User-space child connector logger inherits effective level & emits cleanly
        child = logging.getLogger("connectors.demo_user_agent")
        assert child.getEffectiveLevel() == logging.DEBUG
        assert child.isEnabledFor(logging.INFO)
    finally:
        root.handlers = saved_root_handlers
        pkg.handlers = saved_pkg_handlers
        pkg.setLevel(saved_pkg_level)
        conn.handlers = saved_conn_handlers
        conn.setLevel(saved_conn_level)



