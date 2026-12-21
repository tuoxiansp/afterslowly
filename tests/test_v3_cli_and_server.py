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


# ---------------------------------------------------------------------------
# 7. Graceful self-restart watcher, self-safe CLI restart, active-instance
#    fallback, and isolated in-place os.execv E2E tests
# ---------------------------------------------------------------------------


def test_server_restart_watcher_valid_drains_broadcasts_and_invalid_aborts(
    tmp_path: Path,
) -> None:
    import time as _time
    from afterslowly.core.config import read_restart_request, write_restart_request

    inst_dir = tmp_path / "watcher-inst"
    inst_dir.mkdir(parents=True)
    cfg_path = inst_dir / "config.json"
    cfg_path.write_text(json.dumps({"version": 2, "tts_speed": 1.2}), encoding="utf-8")

    release_turn = asyncio.Event()

    class _SlowTurnAgent(_StubAgent):
        async def chat_stream(
            self, user_text: str, cancel_event: CancelEvent | None = None
        ) -> AsyncIterator[AgentChunk]:
            while not release_turn.is_set():
                if is_cancelled(cancel_event):
                    return
                await asyncio.sleep(0.01)
            yield AgentChunk(text="Restarting now.", is_final=True)

    class _DummyUvicornServer:
        should_exit: bool = False

    cfg = AppConfig(config_file=cfg_path, preload_models=False)
    app = create_app(
        config=cfg,
        asr=_StubASR(),
        turn_detector=_StubTurnDetector(),
        tts=_StubTTS(),
        agent=_SlowTurnAgent(),
        enable_restart_watcher=True,
        restart_poll_interval_s=0.02,
        restart_drain_timeout_s=3.0,
    )
    dummy_srv = _DummyUvicornServer()
    app.state.uvicorn_server = dummy_srv

    # Verify VoiceAgentMiddleware wired from server.py omits self-control prompt for tool-less agent (Finding #7)
    assert isinstance(app.state.runtime.agent, VoiceAgentMiddleware)
    assert "Self-Configuration & Graceful Self-Restart" not in app.state.runtime.agent.system_prompt
    assert str(cfg_path.resolve()) not in app.state.runtime.agent.system_prompt

    with TestClient(app) as client:
        with client.websocket_connect("/ws/duplex?v=1") as ws:
            s1 = ws.receive_json()
            s2 = ws.receive_json()
            assert s1["type"] == "session"
            assert s2["type"] == "session" and s2["ready"] is True

            # Case A: Invalid config.json aborts restart, unlinks trigger, emits CONFIG_INVALID
            cfg_path.write_text("{broken json", encoding="utf-8")
            trig = write_restart_request(
                cfg.logs_dir, reason="config_updated", source="cli_self_restart"
            )
            assert trig.is_file()
            err_ev = ws.receive_json()
            assert err_ev["type"] == "error"
            assert err_ev["code"] == "CONFIG_INVALID"
            assert err_ev["recoverable"] is True
            assert not trig.exists()
            assert app.state.restart_requested is False
            assert dummy_srv.should_exit is False

            # Case B: Valid config + in-flight turn -> drains before broadcasting restarting
            cfg_path.write_text(json.dumps({"version": 2, "tts_speed": 1.5}), encoding="utf-8")
            ws.send_json({"type": "text", "text": "change speed and restart"})
            # Consume user transcript + thinking state
            saw_thinking = False
            for _ in range(10):
                ev = ws.receive_json()
                if ev["type"] == "state" and ev["state"] == "thinking":
                    saw_thinking = True
                    break
            assert saw_thinking is True

            trig2 = write_restart_request(
                cfg.logs_dir, reason="config_updated", source="cli_self_restart"
            )
            assert read_restart_request(trig2) is not None
            # Wait briefly while turn is still active: trigger consumed, draining active, NOT exited yet!
            deadline = _time.monotonic() + 1.5
            while trig2.exists() and _time.monotonic() < deadline:
                _time.sleep(0.02)
            assert not trig2.exists()
            _time.sleep(0.08)
            assert app.state.restart_requested is False
            assert dummy_srv.should_exit is False
            engine = next(iter(app.state.active_engines))
            assert engine.restart_draining is True
            assert engine.is_turn_active is True

            # Release turn -> let TTS finish -> server drains and broadcasts state(reason="restarting")
            async def _release() -> None:
                release_turn.set()

            client.portal.call(_release)

            saw_restarting = False
            for _ in range(30):
                msg = ws.receive()
                if msg.get("text"):
                    ev = json.loads(msg["text"])
                    if ev["type"] == "tts_done":
                        ws.send_json({"type": "playback_done", "turn_id": ev["turn_id"]})
                    elif ev["type"] == "state" and ev.get("reason") == "restarting":
                        assert ev["state"] == "idle"
                        saw_restarting = True
                        break
            assert saw_restarting is True

            # Wait for watcher to set restart_requested & should_exit after WS flush
            deadline2 = _time.monotonic() + 1.5
            while not app.state.restart_requested and _time.monotonic() < deadline2:
                _time.sleep(0.02)
            assert app.state.restart_requested is True
            assert dummy_srv.should_exit is True


def test_cli_restart_self_detection_eperm_fallback_invalid_config_and_active_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from afterslowly.core.config import RESTART_REQUEST_FILENAME, read_restart_request, write_active_instance
    from afterslowly.runtime.cli import _is_ancestor_pid, run_cli

    inst_dir = tmp_path / "self-restart-inst"
    (inst_dir / "logs").mkdir(parents=True)
    cfg_path = inst_dir / "config.json"
    cfg_path.write_text(json.dumps({"version": 2, "tts_speed": 1.2}), encoding="utf-8")

    # Spawn a harmless sleeping dummy process as the "running daemon PID"
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        pid_file = inst_dir / "logs" / "runtime.pid"
        pid_file.write_text(f"{sleeper.pid}\n18765\n", encoding="utf-8")
        trigger_path = inst_dir / "logs" / RESTART_REQUEST_FILENAME

        # 1) Invalid config.json -> exit 2 BEFORE touching running daemon PID!
        cfg_path.write_text("{corrupt", encoding="utf-8")
        rc_bad = run_cli(["restart", "--config-file", str(cfg_path), "--json"])
        out_bad = json.loads(capsys.readouterr().out)
        assert rc_bad == 2
        assert out_bad["ok"] is False
        assert out_bad["error_code"] == "INVALID_CONFIG"
        assert sleeper.poll() is None  # still alive!
        assert not trigger_path.exists()

        # Restore valid config
        cfg_path.write_text(json.dumps({"version": 2, "tts_speed": 1.3}), encoding="utf-8")

        # 2) Explicit --graceful flag -> self_exec schedule
        rc_grace = run_cli(["restart", "--graceful", "--config-file", str(cfg_path), "--json"])
        out_grace = json.loads(capsys.readouterr().out)
        assert rc_grace == 0
        assert out_grace["ok"] is True
        assert out_grace["data"]["mode"] == "self_exec"
        assert out_grace["data"]["scheduled"] is True
        assert out_grace["data"]["pid"] == sleeper.pid
        req1 = read_restart_request(trigger_path)
        assert req1 is not None and req1["version"] == 1 and req1["source"] == "cli_self_restart"
        trigger_path.unlink()

        # 3) AFTERSLOWLY_RUNTIME_PID == existing_pid -> automatic self_exec schedule
        monkeypatch.setenv("AFTERSLOWLY_RUNTIME_PID", str(sleeper.pid))
        rc_env = run_cli(["restart", "--config-file", str(cfg_path), "--json"])
        out_env = json.loads(capsys.readouterr().out)
        assert rc_env == 0
        assert out_env["ok"] is True
        assert out_env["data"]["mode"] == "self_exec"
        assert out_env["data"]["scheduled"] is True
        req2 = read_restart_request(trigger_path)
        assert req2 is not None and req2["source"] == "cli_self_restart"
        trigger_path.unlink()
        monkeypatch.delenv("AFTERSLOWLY_RUNTIME_PID", raising=False)

        # 4) _is_ancestor_pid detects own parent PID safely
        assert _is_ancestor_pid(os.getppid()) is True
        assert _is_ancestor_pid(sleeper.pid) is False

        # 5) PermissionError on os.kill(SIGTERM) falls back cleanly to cli_eperm_fallback!
        orig_kill = os.kill

        def _deny_sigterm(pid: int, sig: int) -> None:
            if pid == sleeper.pid and sig != 0:
                raise PermissionError("Operation not permitted")
            orig_kill(pid, sig)

        monkeypatch.setattr(os, "kill", _deny_sigterm)
        rc_eperm = run_cli(["restart", "--config-file", str(cfg_path), "--json"])
        out_eperm = json.loads(capsys.readouterr().out)
        assert rc_eperm == 0
        assert out_eperm["ok"] is True
        assert out_eperm["data"]["mode"] == "self_exec"
        assert out_eperm["data"]["scheduled"] is True
        req3 = read_restart_request(trigger_path)
        assert req3 is not None and req3["source"] == "cli_eperm_fallback"
        trigger_path.unlink()
        monkeypatch.setattr(os, "kill", orig_kill)

        # 6) Active-instance fallback from source repo root for doctor/status/restart/stop
        fake_repo = tmp_path / "repo-root"
        (fake_repo / "afterslowly").mkdir(parents=True)
        (fake_repo / "afterslowly" / "__init__.py").write_text("__version__ = '0.1.0'\n", encoding="utf-8")
        active_ptr = tmp_path / "active-instance-ptr"
        write_active_instance(inst_dir, pointer_file=active_ptr)

        env = dict(os.environ)
        env["AFTERSLOWLY_ACTIVE_INSTANCE_FILE"] = str(active_ptr)
        env.pop("DUPLEX_CONFIG_FILE", None)
        env.pop("AFTERSLOWLY_INSTANCE_DIR", None)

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

        res_status = subprocess.run(
            [*cmd_prefix, "status", "--json"],
            cwd=str(fake_repo),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=25.0,
            check=False,
        )
        assert res_status.returncode == 0, res_status.stderr or res_status.stdout
        assert res_status.stderr == ""
        st_body = json.loads(res_status.stdout)
        assert st_body["data"]["pid"] == sleeper.pid
        assert st_body["data"]["port"] == 18765

        res_doc = subprocess.run(
            [*cmd_prefix, "doctor", "--skip-probe", "--no-local-endpoints", "--json"],
            cwd=str(fake_repo),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=25.0,
            check=False,
        )
        assert res_doc.stderr == ""
        doc_body = json.loads(res_doc.stdout)
        assert Path(doc_body["data"]["config_file"]).resolve() == cfg_path.resolve()
        assert doc_body["data"]["config_exists"] is True

        res_restart = subprocess.run(
            [*cmd_prefix, "restart", "--graceful", "--json"],
            cwd=str(fake_repo),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=25.0,
            check=False,
        )
        assert res_restart.returncode == 0, res_restart.stderr or res_restart.stdout
        assert res_restart.stderr == ""
        rs_body = json.loads(res_restart.stdout)
        assert rs_body["ok"] is True
        assert rs_body["data"]["mode"] == "self_exec"
        assert Path(rs_body["data"]["config_file"]).resolve() == cfg_path.resolve()
        assert trigger_path.is_file()
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)


def test_cli_exec_self_restart_and_live_daemon_inplace_os_execv_same_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time as _time
    import httpx
    from afterslowly.runtime.cli import _exec_self_restart

    # Part 1: Unit test _exec_self_restart env cleanup & argv construction
    captured_exec: list[tuple[str, list[str]]] = []

    def _fake_execv(path: str, argv: list[str]) -> None:
        captured_exec.append((path, list(argv)))
        raise RuntimeError("execv_intercepted")

    monkeypatch.setenv("TEST_DOTENV_ONLY_KEY", "old_val")
    monkeypatch.setenv("TEST_EXPLICIT_SHELL_KEY", "keep_val")
    monkeypatch.setattr(os, "execv", _fake_execv)
    cfg_unit = tmp_path / "u" / "config.json"
    with pytest.raises(RuntimeError, match="execv_intercepted"):
        _exec_self_restart(
            host="127.0.0.1",
            port=18765,
            config_file=cfg_unit,
            loaded_dotenv_keys=["TEST_DOTENV_ONLY_KEY"],
        )
    assert "TEST_DOTENV_ONLY_KEY" not in os.environ
    assert os.environ.get("TEST_EXPLICIT_SHELL_KEY") == "keep_val"
    assert os.environ.get("DUPLEX_CONFIG_FILE") == str(cfg_unit.resolve())
    assert len(captured_exec) == 1
    assert captured_exec[0][0] == sys.executable
    assert captured_exec[0][1] == [
        sys.executable,
        "-m",
        "afterslowly.runtime.cli",
        "start",
        "--host",
        "127.0.0.1",
        "--port",
        "18765",
        "--config-file",
        str(cfg_unit.resolve()),
    ]
    monkeypatch.undo()

    # Part 2: Real isolated live daemon in-place os.execv self-restart keeping exact SAME PID!
    inst_dir = tmp_path / "live-exec-inst"
    (inst_dir / "connectors").mkdir(parents=True)
    (inst_dir / "connectors" / "__init__.py").write_text("", encoding="utf-8")
    (inst_dir / "connectors" / "demo.py").write_text(_DEMO_CONNECTOR_SOURCE, encoding="utf-8")
    (inst_dir / "sessions").mkdir(parents=True)
    (inst_dir / "logs").mkdir(parents=True)

    cfg_path = inst_dir / "config.json"
    base_cfg = {
        "version": 2,
        "tts_speed": 1.2,
        "coordinator_agent": {"plugin": "connectors.demo:DemoAgent"},
        "backends": {
            "asr": "connectors.demo:DemoASR",
            "turn_detector": "connectors.demo:DemoTurnDetector",
            "tts": "connectors.demo:DemoTTS",
        },
    }
    cfg_path.write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")

    port = _find_free_port()
    env = dict(os.environ)
    env["AFTERSLOWLY_ACTIVE_INSTANCE_FILE"] = str(tmp_path / "live-active-instance")

    try:
        res_start = _run_cli_subprocess(
            ["start", "--daemon", "--port", str(port), "--timeout", "15", "--json"],
            cwd=inst_dir,
            env=env,
        )
        assert res_start.returncode == 0, res_start.stdout
        start_body = json.loads(res_start.stdout)
        orig_pid = int(start_body["data"]["pid"])
        assert start_body["data"]["health"]["tts_speed"] == pytest.approx(1.2)

        # Safety check: invalid config -> exit 2, daemon untouched on orig_pid
        cfg_path.write_text("{invalid json", encoding="utf-8")
        res_bad = _run_cli_subprocess(["restart", "--json"], cwd=inst_dir, env=env)
        assert res_bad.returncode == 2
        assert json.loads(res_bad.stdout)["error_code"] == "INVALID_CONFIG"
        os.kill(orig_pid, 0)

        # Valid config update (tts_speed 1.2 -> 1.5) + self-restart via AFTERSLOWLY_RUNTIME_PID
        updated_cfg = dict(base_cfg, tts_speed=1.5)
        cfg_path.write_text(json.dumps(updated_cfg, indent=2), encoding="utf-8")

        self_env = dict(env)
        self_env["AFTERSLOWLY_RUNTIME_PID"] = str(orig_pid)
        res_self = _run_cli_subprocess(["restart", "--json"], cwd=inst_dir, env=self_env)
        assert res_self.returncode == 0, res_self.stdout
        self_body = json.loads(res_self.stdout)
        assert self_body["ok"] is True
        assert self_body["data"]["mode"] == "self_exec"
        assert self_body["data"]["scheduled"] is True

        # Wait for in-place os.execv reload -> SAME PID, ready=True, tts_speed=1.5!
        deadline = _time.monotonic() + 15.0
        reloaded_health: dict[str, Any] | None = None
        while _time.monotonic() < deadline:
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
                if r.status_code == 200:
                    h = r.json()
                    if h.get("ready") is True and abs(float(h.get("tts_speed", 0.0)) - 1.5) < 1e-3:
                        reloaded_health = h
                        break
            except Exception:
                pass
            _time.sleep(0.15)

        assert reloaded_health is not None, "Daemon did not reload tts_speed=1.5 in time"
        pid_lines = (inst_dir / "logs" / "runtime.pid").read_text(encoding="utf-8").splitlines()
        assert int(pid_lines[0]) == orig_pid
        os.kill(orig_pid, 0)
    finally:
        res_stop = _run_cli_subprocess(["stop", "--json"], cwd=inst_dir, env=env)
        assert res_stop.returncode == 0, res_stop.stdout


@pytest.mark.asyncio
async def test_probe_isolated_config_forces_persist_session_false_and_startup_only(
    tmp_path: Path,
) -> None:
    from afterslowly.core.config import write_active_instance
    from afterslowly.runtime.probe import _prepare_isolated_plugin_config

    # 1) _prepare_isolated_plugin_config unconditionally forces persist_session=False even when absent
    isolated_empty = _prepare_isolated_plugin_config({})
    assert isolated_empty == {"persist_session": False}

    isolated_full = _prepare_isolated_plugin_config(
        {
            "persist_session": True,
            "session_file": "/tmp/acp-session.json",
            "sessions_dir": "/tmp/sessions",
            "thread_id": "t-123",
            "model": "demo-model",
        }
    )
    assert isolated_full == {"persist_session": False, "model": "demo-model"}

    # 2) AgentCapabilityProbe(startup_only=True) runs ONLY P1 (0 LLM turns, close() still called)
    class _SpyAgent(_StubAgent):
        def __init__(self, *, healthy: bool = True) -> None:
            super().__init__()
            self._loaded = False
            self._healthy = healthy
            self.start_calls = 0
            self.health_calls = 0
            self.chat_calls = 0
            self.close_calls = 0

        async def start(self) -> None:
            self.start_calls += 1
            self._loaded = True

        async def health_check(self) -> AvailabilityResult:
            self.health_calls += 1
            return AvailabilityResult(
                available=self._healthy,
                reason=None if self._healthy else "boot failed",
            )

        async def chat_stream(
            self, user_text: str, cancel_event: CancelEvent | None = None
        ) -> AsyncIterator[AgentChunk]:
            self.chat_calls += 1
            yield AgentChunk(text="should not be called", is_final=True)

        async def close(self) -> None:
            self.close_calls += 1

    spy_ok = _SpyAgent(healthy=True)
    probe = AgentCapabilityProbe(startup_only=True)
    rep_ok = await probe.probe_agent(spy_ok)
    assert rep_ok.passed is True
    assert [c.id for c in rep_ok.checks] == ["P1"]
    assert spy_ok.start_calls == 1
    assert spy_ok.health_calls == 1
    assert spy_ok.chat_calls == 0
    assert spy_ok.close_calls == 1

    spy_bad = _SpyAgent(healthy=False)
    rep_bad = await probe.probe_agent(spy_bad)
    assert rep_bad.passed is False
    assert [c.id for c in rep_bad.checks] == ["P1"]
    assert rep_bad.checks[0].status == "fail"
    assert spy_bad.chat_calls == 0
    assert spy_bad.close_calls == 1

    # 3) CLI `probe --startup-only --json` resolves active-instance fallback, skips LLM turns,
    #    and passes persist_session=False into the plugin constructor.
    inst_dir = tmp_path / "probe-startup-inst"
    (inst_dir / "connectors").mkdir(parents=True)
    (inst_dir / "sessions").mkdir(parents=True)
    (inst_dir / "connectors" / "__init__.py").write_text("", encoding="utf-8")
    marker_path = inst_dir / "probe_marker.json"
    (inst_dir / "connectors" / "spy_connector.py").write_text(
        f"""from __future__ import annotations
import json
from pathlib import Path
from collections.abc import AsyncIterator
from afterslowly.core.interfaces import AgentChunk, AvailabilityResult, DialogueAgent

MARKER = Path({str(marker_path)!r})

class SpyConnector(DialogueAgent):
    def __init__(self, *, persist_session: bool = True) -> None:
        self._loaded = False
        self._persist = persist_session
        self._chat_called = False
        MARKER.write_text(json.dumps({{"persist_session": persist_session, "chat_called": False}}), encoding="utf-8")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    async def start(self) -> None:
        self._loaded = True

    async def health_check(self) -> AvailabilityResult:
        return AvailabilityResult(available=self._loaded)

    async def chat_stream(self, user_text: str, cancel_event=None) -> AsyncIterator[AgentChunk]:
        self._chat_called = True
        MARKER.write_text(json.dumps({{"persist_session": self._persist, "chat_called": True}}), encoding="utf-8")
        yield AgentChunk(text="never", is_final=True)

    def reset_history(self) -> None:
        pass
""",
        encoding="utf-8",
    )
    (inst_dir / "config.json").write_text(
        json.dumps(
            {
                "version": 2,
                "coordinator_agent": {"plugin": "connectors.spy_connector:SpyConnector"},
            }
        ),
        encoding="utf-8",
    )

    fake_repo = tmp_path / "repo-root-probe"
    (fake_repo / "afterslowly").mkdir(parents=True)
    (fake_repo / "afterslowly" / "__init__.py").write_text("__version__ = '0.1.0'\n", encoding="utf-8")
    active_ptr = tmp_path / "probe-active-instance"
    write_active_instance(inst_dir, pointer_file=active_ptr)

    env = dict(os.environ)
    env["AFTERSLOWLY_ACTIVE_INSTANCE_FILE"] = str(active_ptr)
    env.pop("DUPLEX_CONFIG_FILE", None)
    env.pop("AFTERSLOWLY_INSTANCE_DIR", None)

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
    res = subprocess.run(
        [*cmd_prefix, "probe", "--startup-only", "--json"],
        cwd=str(fake_repo),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        timeout=25.0,
        check=False,
    )
    assert res.returncode == 0, res.stderr or res.stdout
    assert res.stderr == ""
    body = json.loads(res.stdout)
    assert body["ok"] is True
    assert body["data"]["passed"] is True
    assert [c["id"] for c in body["data"]["checks"]] == ["P1"]
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker == {"persist_session": False, "chat_called": False}


def test_cli_start_foreground_does_not_clobber_or_unlink_live_foreign_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn
    from afterslowly.runtime.cli import run_cli

    inst_dir = tmp_path / "pid-guard-inst"
    (inst_dir / "logs").mkdir(parents=True)
    cfg_path = inst_dir / "config.json"
    cfg_path.write_text(json.dumps({"version": 2, "tts_speed": 1.2}), encoding="utf-8")
    pid_file = inst_dir / "logs" / "runtime.pid"

    observed_pid_during_run: list[str] = []

    def _fake_server_run(self: uvicorn.Server) -> None:
        observed_pid_during_run.append(
            pid_file.read_text(encoding="utf-8") if pid_file.exists() else ""
        )

    monkeypatch.setattr(uvicorn.Server, "run", _fake_server_run)

    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        foreign_content = f"{sleeper.pid}\n18765\n"
        pid_file.write_text(foreign_content, encoding="utf-8")

        rc = run_cli(["start", "--config-file", str(cfg_path), "--port", "18766"])
        assert rc == 0
        # Live foreign PID MUST NOT be overwritten during run or unlinked on exit
        assert observed_pid_during_run == [foreign_content]
        assert pid_file.is_file()
        assert pid_file.read_text(encoding="utf-8") == foreign_content
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)

    # Once the old PID is dead (stale), foreground start takes ownership and unlinks on clean exit
    observed_pid_during_run.clear()
    rc2 = run_cli(["start", "--config-file", str(cfg_path), "--port", "18766"])
    assert rc2 == 0
    assert observed_pid_during_run == [f"{os.getpid()}\n18766\n"]
    assert not pid_file.exists()


def test_cli_restart_preserves_dotenv_keys_and_graceful_not_running_and_real_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import afterslowly.runtime.cli as cli_mod
    from afterslowly.runtime.cli import run_cli

    inst_dir = tmp_path / "restart-fixes-inst"
    (inst_dir / "logs").mkdir(parents=True)
    cfg_path = inst_dir / "config.json"
    cfg_path.write_text(json.dumps({"version": 2, "tts_speed": 1.2}), encoding="utf-8")
    (inst_dir / ".env").write_text("TEST_RESTART_DOTENV_ONLY=from_file\n", encoding="utf-8")
    pid_file = inst_dir / "logs" / "runtime.pid"

    # 1) Finding #6a: --graceful when no runtime is running returns NOT_RUNNING (exit 1),
    #    never falling through to foreground _cmd_start
    start_called = False

    def _forbid_start(*_args: Any, **_kwargs: Any) -> int:
        nonlocal start_called
        start_called = True
        return 0

    monkeypatch.setattr(cli_mod, "_cmd_start", _forbid_start)
    rc_not_run = run_cli(["restart", "--graceful", "--config-file", str(cfg_path), "--json"])
    out_not_run = json.loads(capsys.readouterr().out)
    assert rc_not_run == 1
    assert out_not_run["ok"] is False
    assert out_not_run["error_code"] == "NOT_RUNNING"
    assert out_not_run["data"]["scheduled"] is False
    assert start_called is False
    monkeypatch.undo()

    # 2) Finding #6b: _schedule_self_restart reports real existing_port (or cfg.port), ignoring unapplied --port
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        pid_file.write_text(f"{sleeper.pid}\n18765\n", encoding="utf-8")
        rc_port = run_cli(
            ["restart", "--graceful", "--port", "19999", "--config-file", str(cfg_path), "--json"]
        )
        out_port = json.loads(capsys.readouterr().out)
        assert rc_port == 0
        assert out_port["data"]["mode"] == "self_exec"
        assert out_port["data"]["port"] == 18765

        # Single-line PID file without port falls back to cfg.port (8765)
        pid_file.write_text(f"{sleeper.pid}\n", encoding="utf-8")
        rc_cfg_port = run_cli(
            ["restart", "--graceful", "--port", "19999", "--config-file", str(cfg_path), "--json"]
        )
        out_cfg_port = json.loads(capsys.readouterr().out)
        assert rc_cfg_port == 0
        assert out_cfg_port["data"]["port"] == 8765
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)
        if pid_file.exists():
            pid_file.unlink()

    # 3) Finding #5: _cmd_restart captures .env keys BEFORE _load_app_config and forwards them to _cmd_start
    monkeypatch.delenv("TEST_RESTART_DOTENV_ONLY", raising=False)
    captured_strip_keys: list[str] = []

    def _fake_launch_daemon(**kwargs: Any) -> int:
        captured_strip_keys.extend(kwargs.get("strip_env_keys") or ())
        return 0

    monkeypatch.setattr(cli_mod, "_launch_daemon_service", _fake_launch_daemon)
    try:
        rc_daemon = run_cli(["restart", "--daemon", "--config-file", str(cfg_path), "--json"])
        assert rc_daemon == 0
        assert "TEST_RESTART_DOTENV_ONLY" in captured_strip_keys
    finally:
        os.environ.pop("TEST_RESTART_DOTENV_ONLY", None)


def test_server_wrap_agent_only_injects_self_control_for_native_tool_agents(
    tmp_path: Path,
) -> None:
    from afterslowly.core.registry import PluginRegistry
    from afterslowly.runtime.server import RuntimeState

    inst_dir = tmp_path / "wrap-agent-inst"
    inst_dir.mkdir(parents=True)
    cfg_path = inst_dir / "config.json"
    cfg_path.write_text(json.dumps({"version": 2, "tts_speed": 1.2}), encoding="utf-8")
    cfg = AppConfig(config_file=cfg_path, preload_models=False)

    class _DummyWorker(WorkerBackend):
        async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None:
            pass

        async def cancel(self, task_id: str) -> bool:
            return False

        async def updates(self) -> AsyncIterator[TaskUpdate]:
            if False:
                yield TaskUpdate(task_id="", title="", status="done")

    class _NativeToolAgent(_StubAgent):
        @property
        def capabilities(self) -> AgentCapabilities:
            return AgentCapabilities(tool_access=True)

    # 1) Tool-less agent (even with TaskHub attached) MUST NOT receive self-control file/CLI instructions
    rt_toolless = RuntimeState(
        config=cfg,
        plugins=PluginRegistry(),
        agent=_StubAgent(),
        worker=_DummyWorker(),
    )
    assert isinstance(rt_toolless.agent, VoiceAgentMiddleware)
    assert "Self-Configuration & Graceful Self-Restart" not in rt_toolless.agent.system_prompt
    assert str(cfg_path.resolve()) not in rt_toolless.agent.system_prompt
    assert "Foreground Coordinator & Background Session Management" in rt_toolless.agent.system_prompt

    # 2) Agent with capabilities.tool_access=True DOES receive self-control instructions
    rt_tools = RuntimeState(
        config=cfg,
        plugins=PluginRegistry(),
        agent=_NativeToolAgent(),
        worker=_DummyWorker(),
    )
    assert isinstance(rt_tools.agent, VoiceAgentMiddleware)
    assert "Self-Configuration & Graceful Self-Restart" in rt_tools.agent.system_prompt
    assert str(cfg_path.resolve()) in rt_tools.agent.system_prompt
    assert "probe --startup-only" in rt_tools.agent.system_prompt
    assert "restart --graceful" in rt_tools.agent.system_prompt


def test_server_restart_watcher_stale_trigger_overlapping_trigger_and_new_ws_draining(
    tmp_path: Path,
) -> None:
    import time as _time
    from afterslowly.core.config import RESTART_REQUEST_FILENAME, write_restart_request

    inst_dir = tmp_path / "watcher-edge-inst"
    (inst_dir / "logs").mkdir(parents=True)
    cfg_path = inst_dir / "config.json"
    cfg_path.write_text(json.dumps({"version": 2, "tts_speed": 1.2}), encoding="utf-8")

    # Pre-boot stale trigger written with requested_at far in the past (Finding #4a)
    trigger_path = inst_dir / "logs" / RESTART_REQUEST_FILENAME
    trigger_path.write_text(
        json.dumps(
            {
                "version": 1,
                "requested_at": _time.time() - 30.0,
                "reason": "stale_preboot",
                "source": "old_process",
            }
        ),
        encoding="utf-8",
    )

    release_turn = asyncio.Event()

    class _SlowTurnAgent(_StubAgent):
        async def chat_stream(
            self, user_text: str, cancel_event: CancelEvent | None = None
        ) -> AsyncIterator[AgentChunk]:
            while not release_turn.is_set():
                if is_cancelled(cancel_event):
                    return
                await asyncio.sleep(0.01)
            yield AgentChunk(text="Restarting now.", is_final=True)

    class _DummyUvicornServer:
        should_exit: bool = False

    cfg = AppConfig(config_file=cfg_path, preload_models=False)
    app = create_app(
        config=cfg,
        asr=_StubASR(),
        turn_detector=_StubTurnDetector(),
        tts=_StubTTS(),
        agent=_SlowTurnAgent(),
        enable_restart_watcher=True,
        restart_poll_interval_s=0.02,
        restart_drain_timeout_s=3.0,
    )
    dummy_srv = _DummyUvicornServer()
    app.state.uvicorn_server = dummy_srv

    with TestClient(app) as client:
        # 1) Stale pre-boot trigger is unlinked and ignored (no restart, no draining)
        deadline = _time.monotonic() + 1.5
        while trigger_path.exists() and _time.monotonic() < deadline:
            _time.sleep(0.02)
        assert not trigger_path.exists()
        _time.sleep(0.06)
        assert app.state.restart_requested is False
        assert app.state.restart_draining is False
        assert dummy_srv.should_exit is False

        # 2) Start an active turn on WS1 and write a fresh trigger
        with client.websocket_connect("/ws/duplex?v=1") as ws1:
            assert ws1.receive_json()["type"] == "session"
            assert ws1.receive_json()["type"] == "session"
            ws1.send_json({"type": "text", "text": "hold turn open"})
            for _ in range(10):
                ev = ws1.receive_json()
                if ev["type"] == "state" and ev["state"] == "thinking":
                    break

            write_restart_request(cfg.logs_dir, reason="config_updated", source="cli_self_restart")
            deadline2 = _time.monotonic() + 1.5
            while not app.state.restart_draining and _time.monotonic() < deadline2:
                _time.sleep(0.02)
            assert app.state.restart_draining is True
            assert not trigger_path.exists()

            # 3) Write an overlapping duplicate trigger during drain (Finding #4b)
            write_restart_request(cfg.logs_dir, reason="duplicate_during_drain", source="cli_self_restart")
            assert trigger_path.is_file()

            # 4) Connect a brand-new WS2 while restart_draining is True (Finding #8 server side)
            with client.websocket_connect("/ws/duplex?v=1") as ws2:
                assert ws2.receive_json()["type"] == "session"
                s2 = ws2.receive_json()
                assert s2["type"] == "session" and s2["ready"] is True
                assert len(app.state.active_engines) == 2
                assert all(eng.restart_draining for eng in app.state.active_engines)

                # Sending text on newly attached WS2 during drain must NOT start a new turn
                ws2.send_json({"type": "text", "text": "must be ignored"})

                # Release WS1 turn -> finishes -> watcher unlinks overlapping trigger before restart_requested
                async def _release() -> None:
                    release_turn.set()

                client.portal.call(_release)

                saw_restarting = False
                for _ in range(30):
                    msg = ws1.receive()
                    if msg.get("text"):
                        ev = json.loads(msg["text"])
                        if ev["type"] == "tts_done":
                            ws1.send_json({"type": "playback_done", "turn_id": ev["turn_id"]})
                        elif ev["type"] == "state" and ev.get("reason") == "restarting":
                            saw_restarting = True
                            break
                assert saw_restarting is True

                deadline3 = _time.monotonic() + 1.5
                while not app.state.restart_requested and _time.monotonic() < deadline3:
                    _time.sleep(0.02)
                assert app.state.restart_requested is True
                assert dummy_srv.should_exit is True
                assert not trigger_path.exists()


def test_post_restart_greeting_state_machine_and_network_blip_silence(tmp_path: Path) -> None:
    """Reconnect greeting speaks strictly ONCE after a planned restart — never on cold start or network blips."""
    import time as _time

    from afterslowly.runtime.server import DEFAULT_POST_RESTART_GREETING, POST_RESTART_GREETING_TTL_S

    def _collect_greeting_subtitles(app_obj: Any) -> list[str]:
        subtitles: list[str] = []
        with TestClient(app_obj) as client:
            with client.websocket_connect("/ws/duplex?v=1") as ws:
                assert ws.receive_json()["type"] == "session"
                s_ready = ws.receive_json()
                assert s_ready["type"] == "session" and s_ready["ready"] is True
                # Poll briefly for proactive TTS greeting or confirm silence
                _time.sleep(0.25)
                ws.send_json({"type": "cancel"})
                for _ in range(15):
                    msg = ws.receive()
                    if msg.get("text"):
                        ev = json.loads(msg["text"])
                        if ev["type"] == "subtitle":
                            subtitles.append(ev["text"])
                        elif ev["type"] == "audio_clear" and ev.get("reason") == "cancel":
                            break
        return subtitles

    def _make_cfg(
        *,
        reconnect_greeting: bool = True,
        reconnect_greeting_text: str | None = None,
    ) -> AppConfig:
        cfg_file = tmp_path / "config.json"
        cfg_file.write_text('{"version": 2}\n', encoding="utf-8")
        return AppConfig(
            config_file=cfg_file,
            preload_models=False,
            reconnect_greeting=reconnect_greeting,
            reconnect_greeting_text=reconnect_greeting_text,
            reconnect_greeting_delay_ms=10,
            proactive_idle_settle_ms=10,
        )

    # 1) Cold start (post_restart_pending=False) must NOT speak even when reconnect_greeting_text is set
    cold_app = create_app(
        config=_make_cfg(reconnect_greeting=True, reconnect_greeting_text="我回来了"),
        asr=_StubASR(),
        turn_detector=_StubTurnDetector(),
        tts=_StubTTS(),
        agent=_StubAgent(),
        enable_restart_watcher=False,
        post_restart_pending=False,
    )
    assert _collect_greeting_subtitles(cold_app) == []

    # 2) Planned restart with explicit --announce speaks ONCE, then second WS reconnect (network blip) is silent
    announce_app = create_app(
        config=_make_cfg(reconnect_greeting=True, reconnect_greeting_text="配置里的默认问候"),
        asr=_StubASR(),
        turn_detector=_StubTurnDetector(),
        tts=_StubTTS(),
        agent=_StubAgent(),
        enable_restart_watcher=False,
        post_restart_pending=True,
        post_restart_announce="重启好了，现在是 1.4 倍语速。",
    )
    assert announce_app.state.post_restart_pending is True
    with TestClient(announce_app) as client:
        first_subs: list[str] = []
        with client.websocket_connect("/ws/duplex?v=1") as ws1:
            assert ws1.receive_json()["type"] == "session"
            assert ws1.receive_json()["ready"] is True
            for _ in range(20):
                msg = ws1.receive()
                if msg.get("text"):
                    ev = json.loads(msg["text"])
                    if ev["type"] == "subtitle":
                        first_subs.append(ev["text"])
                    elif ev["type"] == "tts_done":
                        break
        assert any("1.4 倍语速" in s for s in first_subs)
        assert announce_app.state.post_restart_pending is False

        # Second connect (simulated transient network blip) MUST stay silent
        second_subs: list[str] = []
        with client.websocket_connect("/ws/duplex?v=1") as ws2:
            assert ws2.receive_json()["type"] == "session"
            assert ws2.receive_json()["ready"] is True
            _time.sleep(0.2)
            ws2.send_json({"type": "cancel"})
            for _ in range(15):
                msg = ws2.receive()
                if msg.get("text"):
                    ev = json.loads(msg["text"])
                    if ev["type"] == "subtitle":
                        second_subs.append(ev["text"])
                    elif ev["type"] == "audio_clear" and ev.get("reason") == "cancel":
                        break
        assert second_subs == []

    # 3) Planned restart without --announce falls back to reconnect_greeting_text, then DEFAULT_POST_RESTART_GREETING
    cfg_text_app = create_app(
        config=_make_cfg(reconnect_greeting=True, reconnect_greeting_text="小慢回来啦"),
        asr=_StubASR(),
        turn_detector=_StubTurnDetector(),
        tts=_StubTTS(),
        agent=_StubAgent(),
        enable_restart_watcher=False,
        post_restart_pending=True,
    )
    assert any("小慢回来啦" in s for s in _collect_greeting_subtitles(cfg_text_app))

    default_text_app = create_app(
        config=_make_cfg(reconnect_greeting=True, reconnect_greeting_text=None),
        asr=_StubASR(),
        turn_detector=_StubTurnDetector(),
        tts=_StubTTS(),
        agent=_StubAgent(),
        enable_restart_watcher=False,
        post_restart_pending=True,
    )
    assert any(DEFAULT_POST_RESTART_GREETING in s for s in _collect_greeting_subtitles(default_text_app))

    # 4) reconnect_greeting=False suppresses post-restart announcement
    disabled_app = create_app(
        config=_make_cfg(reconnect_greeting=False, reconnect_greeting_text="不应播报"),
        asr=_StubASR(),
        turn_detector=_StubTurnDetector(),
        tts=_StubTTS(),
        agent=_StubAgent(),
        enable_restart_watcher=False,
        post_restart_pending=True,
        post_restart_announce="不应播报",
    )
    assert _collect_greeting_subtitles(disabled_app) == []

    # 5) Expired post_restart_at (> TTL) stays silent
    expired_app = create_app(
        config=_make_cfg(reconnect_greeting=True),
        asr=_StubASR(),
        turn_detector=_StubTurnDetector(),
        tts=_StubTTS(),
        agent=_StubAgent(),
        enable_restart_watcher=False,
        post_restart_pending=True,
        post_restart_announce="过期的播报",
        post_restart_at=_time.time() - (POST_RESTART_GREETING_TTL_S + 10.0),
    )
    assert _collect_greeting_subtitles(expired_app) == []


def test_cli_restart_announce_env_handoff_and_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from afterslowly.core.config import read_restart_request, sanitize_restart_announce, write_restart_request
    from afterslowly.runtime.cli import (
        _POST_RESTART_ANNOUNCE_ENV,
        _POST_RESTART_AT_ENV,
        _POST_RESTART_ENV,
        _exec_self_restart,
        _pop_post_restart_handoff,
    )

    assert sanitize_restart_announce("  重启好了，\n  现在是 1.4 倍速。 ") == "重启好了， 现在是 1.4 倍速。"
    assert sanitize_restart_announce("   ") is None
    assert sanitize_restart_announce(None) is None

    trig = write_restart_request(
        tmp_path / "logs",
        reason="config_updated",
        source="cli_self_restart",
        announce="回来了，已切到 1.4 倍速",
    )
    parsed = read_restart_request(trig)
    assert parsed is not None
    assert parsed["announce"] == "回来了，已切到 1.4 倍速"

    captured_env: dict[str, str] = {}

    def _fake_execv(exe: str, argv: list[str]) -> NoReturn:
        captured_env[_POST_RESTART_ENV] = os.environ.get(_POST_RESTART_ENV, "")
        captured_env[_POST_RESTART_AT_ENV] = os.environ.get(_POST_RESTART_AT_ENV, "")
        captured_env[_POST_RESTART_ANNOUNCE_ENV] = os.environ.get(_POST_RESTART_ANNOUNCE_ENV, "")
        raise RuntimeError("EXECV_INTERCEPTED")

    monkeypatch.setattr(os, "execv", _fake_execv)
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text('{"version": 2}\n', encoding="utf-8")

    with pytest.raises(RuntimeError, match="EXECV_INTERCEPTED"):
        _exec_self_restart(
            host="127.0.0.1",
            port=8765,
            config_file=cfg_file,
            announce="重启好了，1.4 倍速",
        )

    assert captured_env[_POST_RESTART_ENV] == "1"
    assert float(captured_env[_POST_RESTART_AT_ENV]) > 0
    assert captured_env[_POST_RESTART_ANNOUNCE_ENV] == "重启好了，1.4 倍速"

    # _pop_post_restart_handoff consumes & clears env vars so child subprocesses never inherit them
    pending, ann, ts = _pop_post_restart_handoff()
    assert pending is True
    assert ann == "重启好了，1.4 倍速"
    assert ts is not None
    assert _POST_RESTART_ENV not in os.environ
    assert _POST_RESTART_AT_ENV not in os.environ
    assert _POST_RESTART_ANNOUNCE_ENV not in os.environ
    assert _pop_post_restart_handoff() == (False, None, None)






