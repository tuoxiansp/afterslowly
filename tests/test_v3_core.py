"""Unit tests for After Slowly v3 core package (`afterslowly.core`) and packaging.

Covers:
1. Strict AST static import boundary test (zero heavy / upward imports in `afterslowly/core/**`).
2. `pyproject.toml` packaging contract (optional `[mlx]` extra, scripts, entry points, packages).
3. `interfaces.py`: 5 `PluginKind`s, `WorkerBackend`, `TaskUpdate`, `TurnDetectorBackend`
   `snapshot_state`/`restore_state`, removal of `rolling_commit` & `filters_spoken_text`.
4. `config.py`: instance-dir resolution, sibling `.env` auto-loading via `setdefault`,
   legacy `~/.config/duplex-voice/config.json` read-only fallback, secret stripping, atomic save,
   and clean v3 defaults.
5. `registry.py`: 5 kinds, programmatic + `afterslowly.<kind>` / `duplex_voice.<kind>` entry points,
   local `pyproject.toml` editable fallback, and user-space `connectors.xxx:Class` loading.
6. `audio_utils.py` (pure numpy) and `spoken_text_filter.py` (pure stdlib).
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import AsyncIterator
import json
from pathlib import Path
import subprocess
import sys
import threading
import tomllib
from typing import Any, get_args

import numpy as np
import pytest

import afterslowly
from afterslowly.core import (
    ASRBackend,
    ASRCapabilities,
    ASRResult,
    AgentCapabilities,
    AgentChunk,
    AppConfig,
    AudioFrame,
    AvailabilityResult,
    BackendsConfig,
    ClauseChunker,
    CoordinatorAgentConfig,
    DialogueAgent,
    DuplexThresholds,
    ENTRY_POINT_GROUPS,
    FrameChunker,
    JevBackend,
    JevDecision,
    LEGACY_ENTRY_POINT_GROUPS,
    PLUGIN_KINDS,
    PluginDescriptor,
    PluginKind,
    PluginRegistry,
    PluginRegistryError,
    PreChunkedTextStream,
    SILENT_REPLY_TOKEN,
    StreamingSilentTokenGuard,
    StreamingSpokenTextCleaner,
    StreamingSpokenTextFilter,
    TTSChunk,
    TaskUpdate,
    TurnDetectorBackend,
    WorkerAgentConfig,
    WorkerBackend,
    clamp_tts_speed,
    clean_for_tts,
    clean_spoken_text,
    compute_dbfs,
    compute_rms,
    float32_to_pcm16_bytes,
    get_default_registry,
    has_speakable_text,
    is_cancelled,
    is_silent_token,
    load_dotenv_if_present,
    load_persisted_config,
    normalize_agent_plugin_id,
    pcm16_bytes_to_float32,
    read_active_instance,
    reset_default_registry,
    resolve_active_instance_file,
    resolve_config_path,
    resolve_instance_dir,
    resolve_logs_dir,
    resolve_sessions_dir,
    save_persisted_config,
    write_active_instance,
)
import afterslowly.core.audio_utils as core_audio_utils
import afterslowly.core.config as core_config


REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Static AST import boundary & pyproject.toml packaging contract
# ---------------------------------------------------------------------------


FORBIDDEN_IMPORT_PREFIXES = (
    "fastapi",
    "uvicorn",
    "websockets",
    "httpx",
    "scipy",
    "soundfile",
    "mlx",
    "mlx_audio",
    "mlx_qwen3_asr",
    "mlx_qwen_audio_jev",
    "afterslowly.speech",
    "afterslowly.runtime",
    "backend",
)


def _extract_imported_modules(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.append(node.module)
    return imported


def _is_forbidden_module(mod_name: str) -> bool:
    for prefix in FORBIDDEN_IMPORT_PREFIXES:
        if mod_name == prefix or mod_name.startswith(prefix + "."):
            return True
    return False


def test_core_has_zero_forbidden_imports_ast() -> None:
    core_dir = REPO_ROOT / "afterslowly" / "core"
    py_files = [REPO_ROOT / "afterslowly" / "__init__.py", *sorted(core_dir.rglob("*.py"))]
    assert len(py_files) >= 6

    violations: list[tuple[str, str]] = []
    for path in py_files:
        for mod in _extract_imported_modules(path):
            if _is_forbidden_module(mod):
                violations.append((str(path.relative_to(REPO_ROOT)), mod))

    assert violations == [], f"Forbidden imports detected in afterslowly.core: {violations}"


def test_spoken_text_filter_is_pure_stdlib_ast() -> None:
    stf_path = REPO_ROOT / "afterslowly" / "core" / "spoken_text_filter.py"
    imported = _extract_imported_modules(stf_path)
    stdlib_names = set(sys.stdlib_module_names) | {"__future__"}
    third_party = [
        mod for mod in imported if mod.split(".", 1)[0] not in stdlib_names
    ]
    assert third_party == [], f"Non-stdlib imports in spoken_text_filter.py: {third_party}"


def test_core_runtime_import_pulls_zero_heavy_modules() -> None:
    script = (
        "import sys, afterslowly, afterslowly.core; "
        f"forbidden = {FORBIDDEN_IMPORT_PREFIXES!r}; "
        "bad = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not bad, f'Forbidden transitive imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_pyproject_v3_packaging_contract() -> None:
    raw = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = raw["project"]
    assert project["name"] == "afterslowly"

    # Core deps must NOT contain MLX stack
    core_deps = [d.lower() for d in project["dependencies"]]
    for forbidden in (
        "mlx",
        "mlx-qwen3-asr",
        "mlx-audio",
        "mlx-qwen-audio-jev",
        "huggingface-hub",
        "safetensors",
        "tokenizers",
        "regex",
    ):
        assert not any(
            d.startswith(forbidden) for d in core_deps
        ), f"{forbidden!r} must be in [project.optional-dependencies].mlx, not core dependencies"

    # Optional [mlx] extra contains the full Apple Silicon MLX stack
    mlx_deps = [d.lower() for d in project["optional-dependencies"]["mlx"]]
    for required_mlx in (
        "mlx>=",
        "mlx-qwen3-asr",
        "mlx-audio",
        "mlx-qwen-audio-jev",
        "huggingface-hub",
        "safetensors",
        "tokenizers",
        "regex",
    ):
        assert any(
            d.startswith(required_mlx) for d in mlx_deps
        ), f"{required_mlx!r} missing from [project.optional-dependencies].mlx"

    # Scripts
    scripts = project["scripts"]
    assert scripts["afterslowly"] == "afterslowly.runtime.cli:main"
    assert scripts["duplex"] == "afterslowly.runtime.cli:main"

    # Entry points for acyclic plugin discovery
    eps = project["entry-points"]
    assert set(eps["afterslowly.asr"].keys()) == {"qwen3-mlx", "remote-http"}
    assert set(eps["afterslowly.turn_detector"].keys()) == {"qwen-jev-mlx", "remote-http"}
    assert set(eps["afterslowly.tts"].keys()) == {"qwen3-mlx", "remote-http"}
    assert set(eps["afterslowly.agent"].keys()) == {"openai-compatible"}
    for slot in ("afterslowly.asr", "afterslowly.turn_detector", "afterslowly.tts"):
        for target in eps[slot].values():
            assert target.startswith("afterslowly.speech.plugins:")
    assert eps["afterslowly.agent"]["openai-compatible"].startswith(
        "afterslowly.runtime.plugins:"
    )

    # Pure v3 wheel packages (legacy backend/ removed in Phase 4)
    packages = raw["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert packages == ["afterslowly"]
    assert afterslowly.__version__ == project["version"]


# ---------------------------------------------------------------------------
# 2. Interfaces tests (PluginKind, WorkerBackend, TurnDetector snapshot, cleanup)
# ---------------------------------------------------------------------------


def test_interfaces_upgrades_and_deprecated_removals() -> None:
    assert get_args(PluginKind) == ("asr", "turn_detector", "tts", "agent", "worker")
    assert PLUGIN_KINDS == ("asr", "turn_detector", "tts", "agent", "worker")

    caps = AgentCapabilities()
    caps_dict = caps.to_dict()
    assert not hasattr(caps, "rolling_commit")
    assert not hasattr(caps, "filters_spoken_text")
    assert "rolling_commit" not in caps_dict
    assert "filters_spoken_text" not in caps_dict
    assert not hasattr(DialogueAgent, "filters_spoken_text")

    assert TurnDetectorBackend is JevBackend
    assert clamp_tts_speed(0.1) == 0.6
    assert clamp_tts_speed(3.5) == 2.0
    assert clamp_tts_speed(float("nan")) == 1.0

    ev_thread = threading.Event()
    assert is_cancelled(None) is False
    assert is_cancelled(ev_thread) is False
    ev_thread.set()
    assert is_cancelled(ev_thread) is True

    frame = AudioFrame(samples=np.array([[0.5, -0.5], [1.0, 1.0]], dtype=np.float32), sample_rate=16000)
    assert frame.num_samples == 2
    assert frame.samples.ndim == 1
    assert frame.duration_ms == pytest.approx(0.125)
    assert frame.rms > 0.0

    chunk = TTSChunk(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)
    assert chunk.duration_ms == pytest.approx(10.0)


def test_asr_capabilities_internal_empty_fallback_contract() -> None:
    default_caps = ASRCapabilities()
    assert default_caps.supports_streaming is True
    assert default_caps.supports_language_hint is True
    assert default_caps.internal_empty_fallback is False
    assert default_caps.to_dict() == {
        "supports_streaming": True,
        "supports_language_hint": True,
        "internal_empty_fallback": False,
    }

    custom_caps = ASRCapabilities(
        supports_streaming=False,
        supports_language_hint=False,
        internal_empty_fallback=True,
    )
    assert custom_caps.to_dict() == {
        "supports_streaming": False,
        "supports_language_hint": False,
        "internal_empty_fallback": True,
    }

    class _StubASR(ASRBackend):
        supports_streaming = False

        def load(self) -> None:
            self._loaded = True

        def transcribe(
            self, pcm_16k: np.ndarray, *, sample_rate: int = 16000, language: str | None = None
        ) -> ASRResult:
            return ASRResult(text="", is_final=True)

        def transcribe_chunk(
            self,
            pcm_16k: np.ndarray,
            *,
            sample_rate: int = 16000,
            is_final: bool = False,
            language: str | None = None,
        ) -> ASRResult:
            return ASRResult(text="", is_final=is_final)

        def reset(self) -> None:
            return None

    stub = _StubASR()
    assert stub.capabilities == ASRCapabilities(
        supports_streaming=False,
        supports_language_hint=True,
        internal_empty_fallback=False,
    )


@pytest.mark.asyncio
async def test_worker_backend_and_task_update_contract() -> None:
    # Cannot instantiate abstract WorkerBackend directly
    with pytest.raises(TypeError):
        WorkerBackend()  # type: ignore[abstract]

    class _StubWorker(WorkerBackend):
        def __init__(self) -> None:
            self.submitted: list[tuple[str, str, str | None]] = []
            self._queue: asyncio.Queue[TaskUpdate | None] = asyncio.Queue()
            self._active: set[str] = set()

        async def submit(
            self,
            task_id: str,
            prompt: str,
            *,
            cwd: str | None = None,
        ) -> None:
            self.submitted.append((task_id, prompt, cwd))
            self._active.add(task_id)
            await self._queue.put(
                TaskUpdate(task_id=task_id, title="Run tests", status="running")
            )
            await self._queue.put(
                TaskUpdate(
                    task_id=task_id,
                    title="Run tests",
                    status="done",
                    summary="All tests passed.",
                )
            )

        async def cancel(self, task_id: str) -> bool:
            if task_id in self._active:
                self._active.remove(task_id)
                await self._queue.put(
                    TaskUpdate(task_id=task_id, title="Run tests", status="cancelled")
                )
                return True
            return False

        async def updates(self) -> AsyncIterator[TaskUpdate]:
            while True:
                item = await self._queue.get()
                if item is None:
                    return
                yield item

        def finish_stream(self) -> None:
            self._queue.put_nowait(None)

    worker = _StubWorker()
    await worker.submit("t-1", "Run pytest", cwd="/tmp/project")
    assert worker.submitted == [("t-1", "Run pytest", "/tmp/project")]
    assert await worker.cancel("t-1") is True
    assert await worker.cancel("t-missing") is False
    worker.finish_stream()

    collected: list[TaskUpdate] = []
    async for upd in worker.updates():
        collected.append(upd)

    assert [u.status for u in collected] == ["running", "done", "cancelled"]
    assert collected[1].summary == "All tests passed."
    # Default async close() no-op succeeds
    await worker.close()


def test_turn_detector_snapshot_and_restore_default_and_stateful() -> None:
    class _StatelessDetector(TurnDetectorBackend):
        def __init__(self) -> None:
            self.reset_calls = 0

        def load(self) -> None:
            self._loaded = True

        def step(
            self, pcm_16k_chunk: np.ndarray, assistant_speaking: bool = False
        ) -> JevDecision:
            return JevDecision(0.1, 0.0, 0.2)

        def reset(self) -> None:
            self.reset_calls += 1

    stateless = _StatelessDetector()
    assert stateless.snapshot_state() is None
    stateless.restore_state(None)
    assert stateless.reset_calls == 1
    stateless.restore_state({"opaque": 1})
    assert stateless.reset_calls == 1

    class _StatefulDetector(TurnDetectorBackend):
        def __init__(self) -> None:
            self.counter = 0

        def load(self) -> None:
            self._loaded = True

        def step(
            self, pcm_16k_chunk: np.ndarray, assistant_speaking: bool = False
        ) -> JevDecision:
            self.counter += 1
            return JevDecision(min(1.0, self.counter * 0.25), 0.0, 0.8)

        def reset(self) -> None:
            self.counter = 0

        def snapshot_state(self) -> dict[str, int]:
            return {"counter": self.counter}

        def restore_state(self, snapshot: Any) -> None:
            if snapshot is None:
                self.reset()
                return
            self.counter = int(snapshot["counter"])

    det = _StatefulDetector()
    chunk = np.zeros(2560, dtype=np.float32)
    det.step(chunk)
    det.step(chunk)
    snap_a = det.snapshot_state()
    assert snap_a == {"counter": 2}

    # Switch to stream B (fresh)
    det.restore_state(None)
    assert det.counter == 0
    det.step(chunk)
    snap_b = det.snapshot_state()
    assert snap_b == {"counter": 1}

    # Switch back to stream A
    det.restore_state(snap_a)
    assert det.counter == 2
    decision = det.step(chunk)
    assert decision.turn_complete_prob == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# 3. Config tests (instance-dir, .env, legacy fallback, secrets, clean defaults)
# ---------------------------------------------------------------------------


def test_app_config_v3_clean_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DUPLEX_CONFIG_FILE", raising=False)
    monkeypatch.delenv("DUPLEX_AGENT_BACKEND", raising=False)
    monkeypatch.delenv("DUPLEX_TTS_SPEED", raising=False)
    monkeypatch.delenv("DUPLEX_COORDINATOR_AGENT__PLUGIN", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty_xdg"))

    cfg = AppConfig()
    assert cfg.config_file == tmp_path / "config.json"
    assert cfg.instance_dir == tmp_path.resolve()
    assert cfg.sessions_dir == tmp_path.resolve() / "sessions"
    assert cfg.logs_dir == tmp_path.resolve() / "logs"

    assert cfg.coordinator_agent.plugin == "openai-compatible"
    assert cfg.worker_agent.enabled is False
    assert cfg.worker_agent.mode == "disabled"
    assert cfg.worker_agent.plugin == "none"
    assert cfg.worker_agent.is_active_delegation is False
    assert cfg.worker_agent.describe_for_prompt() is None
    assert cfg.reconnect_greeting_text is None


def test_instance_dir_helpers_and_resolution_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inst_cwd = tmp_path / "inst_cwd"
    inst_env = tmp_path / "inst_env"
    inst_arg = tmp_path / "inst_arg"
    inst_cwd.mkdir()
    inst_env.mkdir()
    inst_arg.mkdir()

    monkeypatch.chdir(inst_cwd)
    monkeypatch.delenv("DUPLEX_CONFIG_FILE", raising=False)

    # 1. Default CWD instance dir
    assert resolve_config_path() == inst_cwd / "config.json"
    assert resolve_instance_dir() == inst_cwd.resolve()
    assert resolve_sessions_dir() == inst_cwd.resolve() / "sessions"
    assert resolve_logs_dir() == inst_cwd.resolve() / "logs"

    # 2. DUPLEX_CONFIG_FILE overrides CWD
    env_cfg = inst_env / "config.json"
    monkeypatch.setenv("DUPLEX_CONFIG_FILE", str(env_cfg))
    assert resolve_config_path() == env_cfg
    assert resolve_instance_dir() == inst_env.resolve()
    assert resolve_sessions_dir() == inst_env.resolve() / "sessions"
    assert resolve_logs_dir() == inst_env.resolve() / "logs"

    # 3. Explicit path overrides DUPLEX_CONFIG_FILE
    arg_cfg = inst_arg / "custom.json"
    assert resolve_config_path(arg_cfg) == arg_cfg
    assert resolve_instance_dir(arg_cfg) == inst_arg.resolve()
    assert resolve_instance_dir(inst_arg) == inst_arg.resolve()
    assert resolve_sessions_dir(arg_cfg) == inst_arg.resolve() / "sessions"
    assert resolve_logs_dir(arg_cfg) == inst_arg.resolve() / "logs"


def test_dotenv_loading_uses_setdefault_and_integrates_with_app_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DUPLEX_CONFIG_FILE", raising=False)
    monkeypatch.delenv("DUPLEX_TTS_SPEED", raising=False)
    monkeypatch.delenv("TEST_V3_API_KEY", raising=False)
    monkeypatch.delenv("TEST_V3_QUOTED", raising=False)
    monkeypatch.delenv("TEST_V3_EXPORT", raising=False)
    monkeypatch.setenv("TEST_V3_EXPLICIT", "from-explicit-env")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty_xdg"))

    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "# Comment line",
                "TEST_V3_API_KEY=sk-from-dotenv # inline comment",
                'TEST_V3_QUOTED="hello # world"',
                "export TEST_V3_EXPORT='single-quoted'",
                "TEST_V3_EXPLICIT=must-not-overwrite",
                "DUPLEX_TTS_SPEED=1.35",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "version": 2,
                "tts_speed": 1.1,
                "coordinator_agent": {
                    "plugin": "openai-compatible",
                    "model": "gpt-4o-mini",
                    "api_key_env": "TEST_V3_API_KEY",
                },
            }
        ),
        encoding="utf-8",
    )

    try:
        cfg = AppConfig()
        # Sibling .env values were loaded without overwriting explicit env vars
        assert core_config.os.environ["TEST_V3_API_KEY"] == "sk-from-dotenv"
        assert core_config.os.environ["TEST_V3_QUOTED"] == "hello # world"
        assert core_config.os.environ["TEST_V3_EXPORT"] == "single-quoted"
        assert core_config.os.environ["TEST_V3_EXPLICIT"] == "from-explicit-env"
        # .env DUPLEX_TTS_SPEED overrides config.json
        assert cfg.tts_speed == pytest.approx(1.35)
        assert cfg.coordinator_agent.model == "gpt-4o-mini"

        # Subsequent load_dotenv_if_present is idempotent and never overwrites
        newly_loaded = load_dotenv_if_present(tmp_path / ".env")
        assert newly_loaded == {}
    finally:
        for k in (
            "TEST_V3_API_KEY",
            "TEST_V3_QUOTED",
            "TEST_V3_EXPORT",
            "DUPLEX_TTS_SPEED",
        ):
            monkeypatch.delenv(k, raising=False)


def test_legacy_xdg_config_read_only_fallback_and_secret_stripping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inst_dir = tmp_path / "my_instance"
    inst_dir.mkdir()
    xdg_home = tmp_path / "xdg"
    legacy_path = xdg_home / "duplex-voice" / "config.json"

    save_persisted_config(
        legacy_path,
        thresholds=DuplexThresholds(barge_in_threshold=0.59),
        tts_speed=1.25,
        coordinator_agent=CoordinatorAgentConfig(
            plugin="openai",
            model="gpt-4o-mini",
            api_key_env="OPENAI_API_KEY",
            extra={
                "api_key": "sk-MUST-NOT-PERSIST",
                "token": "tok-MUST-NOT-PERSIST",
                "nested": {"password": "pw-MUST-NOT-PERSIST", "keep": "yes"},
                "system_prompt_append": "Be concise.",
            },
        ),
        worker_agent=WorkerAgentConfig(
            enabled=True,
            mode="async_delegate",
            plugin="connectors.demo:DemoWorker",
            extra={"secret_key": "sec-MUST-NOT-PERSIST", "cwd": "/work"},
        ),
    )

    legacy_raw = legacy_path.read_text(encoding="utf-8")
    for secret in (
        "sk-MUST-NOT-PERSIST",
        "tok-MUST-NOT-PERSIST",
        "pw-MUST-NOT-PERSIST",
        "sec-MUST-NOT-PERSIST",
    ):
        assert secret not in legacy_raw
    assert not list(legacy_path.parent.glob("*.tmp"))

    monkeypatch.chdir(inst_dir)
    monkeypatch.delenv("DUPLEX_CONFIG_FILE", raising=False)
    monkeypatch.delenv("DUPLEX_TTS_SPEED", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_home))

    # No ./config.json yet -> falls back read-only to legacy XDG config
    cfg = AppConfig()
    assert cfg.config_file == inst_dir / "config.json"
    assert cfg.tts_speed == pytest.approx(1.25)
    assert cfg.thresholds.barge_in_threshold == pytest.approx(0.59)
    assert cfg.coordinator_agent.plugin == "openai-compatible"
    assert cfg.coordinator_agent.extra == {
        "nested": {"keep": "yes"},
        "system_prompt_append": "Be concise.",
    }
    assert cfg.worker_agent.plugin == "connectors.demo:DemoWorker"
    assert cfg.worker_agent.is_active_delegation is True
    assert cfg.worker_agent.to_plugin_config() == {"cwd": "/work"}

    # Saving writes atomically to ./config.json, never modifying legacy file
    legacy_mtime = legacy_path.stat().st_mtime_ns
    cfg.tts_speed = 1.4
    saved = cfg.save_persisted()
    assert saved == inst_dir / "config.json"
    assert saved.is_file()
    assert legacy_path.stat().st_mtime_ns == legacy_mtime

    # Corrupt JSON falls back cleanly
    saved.write_text("{broken json", encoding="utf-8")
    assert load_persisted_config(saved) == {}


# ---------------------------------------------------------------------------
# 4. PluginRegistry tests (5 kinds, user-space connectors, entry points)
# ---------------------------------------------------------------------------


def test_registry_supports_all_five_kinds_and_aliases() -> None:
    reg = PluginRegistry()
    assert ENTRY_POINT_GROUPS["worker"] == "afterslowly.worker"
    assert LEGACY_ENTRY_POINT_GROUPS["worker"] == "duplex_voice.worker"

    for kind in PLUGIN_KINDS:
        reg.register(
            PluginDescriptor(
                kind=kind,
                plugin_id=f"stub-{kind}",
                display_name=f"Stub {kind}",
                factory=lambda cfg, _k=kind: {"kind": _k, "cfg": cfg},
                aliases=(f"short-{kind}",),
            )
        )

    for kind in PLUGIN_KINDS:
        assert reg.has(kind, f"stub-{kind}")
        assert reg.has(kind, f"short-{kind}")
        created = reg.create(kind, f"short-{kind}", {"x": 1})
        assert created == {"kind": kind, "cfg": {"x": 1}}

    catalog = reg.catalog()
    assert {entry["kind"] for entry in catalog} == set(PLUGIN_KINDS)

    # Duplicate registration fails unless overwrite=True
    with pytest.raises(ValueError):
        reg.register(
            PluginDescriptor(
                kind="worker",
                plugin_id="stub-worker",
                display_name="Dup",
                factory=lambda cfg: None,
            )
        )

    # Platform mismatch probe
    reg.register(
        PluginDescriptor(
            kind="asr",
            plugin_id="alien-asr",
            display_name="Alien ASR",
            factory=lambda cfg: None,
            platforms=("plan9-riscv",),
        )
    )
    avail = reg.check_availability("asr", "alien-asr")
    assert avail.available is False
    assert avail.reason == "unsupported_platform"

    assert reg.unregister("worker", "short-worker") is True
    assert reg.has("worker", "stub-worker") is False
    with pytest.raises(PluginRegistryError):
        reg.get("worker", "stub-worker")


def test_registry_loads_userspace_connectors_from_temp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn_dir = tmp_path / "connectors"
    conn_dir.mkdir()
    # Notice: NO __init__.py required (PEP 420 namespace package)
    (conn_dir / "temp_v3_demo.py").write_text(
        """
from __future__ import annotations
from collections.abc import AsyncIterator
from afterslowly.core.interfaces import (
    AgentChunk,
    CancelEvent,
    DialogueAgent,
    TaskUpdate,
    WorkerBackend,
)

class DemoWorker(WorkerBackend):
    def __init__(self, cwd: str | None = None) -> None:
        self.cwd = cwd

    async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None:
        pass

    async def cancel(self, task_id: str) -> bool:
        return False

    async def updates(self) -> AsyncIterator[TaskUpdate]:
        if False:
            yield TaskUpdate(task_id="", title="", status="done")

class ZeroArgWorker(WorkerBackend):
    async def submit(self, task_id: str, prompt: str, *, cwd: str | None = None) -> None:
        pass

    async def cancel(self, task_id: str) -> bool:
        return False

    async def updates(self) -> AsyncIterator[TaskUpdate]:
        if False:
            yield TaskUpdate(task_id="", title="", status="done")

class DemoCoordinator(DialogueAgent):
    def __init__(self, config: dict) -> None:
        self.cfg = config

    async def start(self) -> None:
        self._loaded = True

    def reset_history(self) -> None:
        pass

    async def chat_stream(
        self, user_text: str, cancel_event: CancelEvent | None = None
    ) -> AsyncIterator[AgentChunk]:
        yield AgentChunk(text=f"echo:{user_text}", is_final=True)
""",
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        reg = PluginRegistry()

        worker = reg.create(
            "worker",
            "connectors.temp_v3_demo:DemoWorker",
            {"cwd": "/tmp/ws", "ignored_extra": 42},
        )
        assert isinstance(worker, WorkerBackend)
        assert worker.cwd == "/tmp/ws"

        zero_worker = reg.create(
            "worker",
            "connectors.temp_v3_demo:ZeroArgWorker",
            {"cwd": "/ignored"},
        )
        assert isinstance(zero_worker, WorkerBackend)

        agent = reg.create(
            "agent",
            "connectors.temp_v3_demo:DemoCoordinator",
            {"model": "local-test"},
        )
        assert isinstance(agent, DialogueAgent)
        assert agent.cfg == {"model": "local-test"}

        # Empty config dict still passes `{}` to `def __init__(self, config: dict)`
        agent_empty = reg.create("agent", "connectors.temp_v3_demo:DemoCoordinator")
        assert agent_empty.cfg == {}
    finally:
        for mod_name in list(sys.modules):
            if mod_name == "connectors" or mod_name.startswith("connectors."):
                sys.modules.pop(mod_name, None)


def test_registry_entry_points_primary_compat_and_pyproject_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Primary afterslowly.<kind> + legacy duplex_voice.<kind> compat fallback
    class _FakeEP:
        def __init__(self, name: str, target: Any) -> None:
            self.name = name
            self._target = target

        def load(self) -> Any:
            return self._target

    def _desc_factory() -> PluginDescriptor:
        return PluginDescriptor(
            kind="agent",
            plugin_id="openai-compatible",
            display_name="Primary OpenAI",
            factory=lambda cfg: ("primary", cfg),
            aliases=("openai", "ollama"),
        )

    def _legacy_override_attempt() -> PluginDescriptor:
        return PluginDescriptor(
            kind="agent",
            plugin_id="openai-compatible",
            display_name="Legacy Should Not Win",
            factory=lambda cfg: ("legacy", cfg),
        )

    def _legacy_worker_factory(cfg: dict[str, Any]) -> Any:
        return ("legacy-worker", cfg)

    def _fake_entry_points(*, group: str) -> list[Any]:
        if group == "afterslowly.agent":
            return [_FakeEP("openai-compatible", _desc_factory)]
        if group == "duplex_voice.agent":
            return [_FakeEP("openai-compatible", _legacy_override_attempt)]
        if group == "duplex_voice.worker":
            return [_FakeEP("compat-worker", _legacy_worker_factory)]
        return []

    monkeypatch.setattr("importlib.metadata.entry_points", _fake_entry_points)
    reg = PluginRegistry()
    count = reg.discover_entry_points(force=True)
    assert count == 2
    assert reg.create("agent", "ollama", {"model": "m"}) == ("primary", {"model": "m"})
    assert reg.create("worker", "compat-worker", {"cwd": "/a"}) == (
        "legacy-worker",
        {"cwd": "/a"},
    )

    # 2. Local pyproject.toml editable fallback with a real temp module
    mod_file = tmp_path / "fake_ep_plugins.py"
    mod_file.write_text(
        """
from afterslowly.core.interfaces import AvailabilityResult, PluginDescriptor

def demo_asr_descriptor() -> PluginDescriptor:
    return PluginDescriptor(
        kind="asr",
        plugin_id="demo-asr",
        display_name="Demo ASR",
        factory=lambda cfg: ("demo-asr-instance", cfg),
        is_available=lambda: AvailabilityResult(available=True),
        aliases=("demo",),
    )
""",
        encoding="utf-8",
    )
    fake_pyproject = tmp_path / "pyproject.toml"
    fake_pyproject.write_text(
        """
[project]
name = "fake-editable"

[project.entry-points."afterslowly.asr"]
demo-asr = "fake_ep_plugins:demo_asr_descriptor"
""",
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        reg2 = PluginRegistry()
        loaded = reg2.discover_entry_points(force=True, pyproject_path=fake_pyproject)
        assert loaded == 1
        assert reg2.has("asr", "demo-asr")
        assert reg2.has("asr", "demo")
        assert reg2.create("asr", "demo", {"language": "en"}) == (
            "demo-asr-instance",
            {"language": "en"},
        )
    finally:
        sys.modules.pop("fake_ep_plugins", None)

    # 3. Default registry resets cleanly and does not import backend/speech/runtime
    reset_default_registry()
    default_reg = get_default_registry(discover_entry_points=False)
    assert isinstance(default_reg, PluginRegistry)
    assert get_default_registry(discover_entry_points=False) is default_reg
    reset_default_registry()


# ---------------------------------------------------------------------------
# 5. Pure-numpy audio_utils & pure-stdlib spoken_text_filter tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pure_numpy_audio_utils() -> None:
    # Heavy scipy/soundfile functions MUST NOT exist in core.audio_utils
    assert not hasattr(core_audio_utils, "resample_pcm")
    assert not hasattr(core_audio_utils, "load_wav_16k_mono")
    assert not hasattr(core_audio_utils, "decode_wav_bytes_16k_mono")

    # PCM16 <-> float32 roundtrip & clipping & odd-byte truncation
    samples = np.array([-1.5, -0.5, 0.0, 0.5, 1.5], dtype=np.float32)
    pcm = float32_to_pcm16_bytes(samples)
    assert len(pcm) == 10
    decoded = pcm16_bytes_to_float32(pcm + b"\xff")  # odd trailing byte ignored safely
    assert decoded.dtype == np.float32
    assert decoded.shape == (5,)
    assert decoded[0] == pytest.approx(-1.0, abs=1e-3)
    assert decoded[2] == pytest.approx(0.0, abs=1e-4)
    assert decoded[4] == pytest.approx(1.0, abs=1e-3)
    assert float32_to_pcm16_bytes(np.empty(0, dtype=np.float32)) == b""
    assert pcm16_bytes_to_float32(b"").size == 0

    # RMS & dBFS
    silence = np.zeros(160, dtype=np.float32)
    assert compute_rms(silence) == 0.0
    assert compute_dbfs(silence) == -80.0
    ones = np.ones(160, dtype=np.float32)
    assert compute_rms(ones) == pytest.approx(1.0)
    assert compute_dbfs(ones) == pytest.approx(0.0)

    # FrameChunker
    fc = FrameChunker(4)
    assert fc.push(np.array([0.1, 0.2], dtype=np.float32)) == []
    frames = fc.push(np.array([0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float32))
    assert len(frames) == 1
    assert np.allclose(frames[0], [0.1, 0.2, 0.3, 0.4])
    rem = fc.flush(pad_zeros=True)
    assert rem is not None and rem.shape == (4,)
    assert np.allclose(rem, [0.5, 0.6, 0.7, 0.0])
    assert fc.flush() is None
    with pytest.raises(ValueError):
        FrameChunker(0)

    # ClauseChunker
    cc = ClauseChunker(first_clause_min_chars=4, clause_min_chars=8, clause_max_chars=40)
    c1 = cc.push("Pi is 3.14 right now. ")
    assert c1 == ["Pi is 3.14 right now."]
    c2 = cc.push("你好世界！第二句在这里")
    assert c2 == ["你好世界！"]
    tail = cc.flush()
    assert tail == ["第二句在这里"]
    cc.reset()
    assert cc.flush() == []

    # PreChunkedTextStream
    closed = False

    async def _gen() -> AsyncIterator[str]:
        nonlocal closed
        try:
            yield "first"
            yield "second"
        finally:
            closed = True

    stream = PreChunkedTextStream(_gen())
    assert stream.pre_chunked is True
    items = [x async for x in stream]
    assert items == ["first", "second"]
    await stream.aclose()
    assert closed is True


def test_pure_stdlib_spoken_text_filter() -> None:
    assert SILENT_REPLY_TOKEN == "[SILENT]"
    assert is_silent_token("  [silent] ") is True
    assert is_silent_token("hello") is False
    assert has_speakable_text("你好") is True
    assert has_speakable_text("... ---") is False

    # Silent guard suppresses split [SILENT] without leaking prefix
    guard = StreamingSilentTokenGuard()
    assert guard.push("[SI") == ""
    assert guard.push("LENT]") == ""
    rem, silent = guard.flush()
    assert rem == ""
    assert silent is True

    # Normal text emits immediately on first chunk
    guard2 = StreamingSilentTokenGuard()
    assert guard2.push("Done!") == "Done!"
    assert guard2.flush() == ("", False)

    # StreamingSpokenTextFilter strips code blocks, paths, commands, URLs, and thinking tags
    chunks = [
        "<thinking>internal ",
        "chain of thought</thinking>\n",
        "### Status ",
        "Update\n",
        "- Built `Node.js` helper in `afterslowly/core/",
        "config.py` using `git status`.\n",
        "See ",
        "https",
        "://example.com/docs",
        " for details.\n",
        "```python\n",
        "print('not spoken')\n",
        "```\n",
        "All **checks** ",
        "passed!",
    ]
    filt = StreamingSpokenTextFilter()
    out_parts = [filt.push(c) for c in chunks]
    flushed, is_silent = filt.flush()
    out_parts.append(flushed)
    spoken = "".join(out_parts)

    assert is_silent is False
    assert "internal chain" not in spoken
    assert "not spoken" not in spoken
    assert "afterslowly/core/config.py" not in spoken
    assert "git status" not in spoken
    assert "https://example.com" not in spoken
    assert "Status Update" in spoken
    assert "Node.js" in spoken
    assert "All checks passed!" in spoken

    # Single-shot cleaners match
    single = clean_spoken_text("Check `afterslowly/core/registry.py` and **ready**!")
    assert "registry.py" not in single
    assert "ready!" in single
    assert clean_for_tts("**Hello** `pytest -q` world.") == "Hello world."

    # StreamingSpokenTextCleaner direct check
    cleaner = StreamingSpokenTextCleaner()
    assert "Done." in (cleaner.push("> [!NOTE] Done.") + cleaner.flush())


def test_active_instance_pointer_and_provider_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. AFTERSLOWLY_ACTIVE_INSTANCE_FILE override takes highest priority
    custom_ptr = tmp_path / "custom" / "active-instance"
    monkeypatch.setenv("AFTERSLOWLY_ACTIVE_INSTANCE_FILE", str(custom_ptr))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert resolve_active_instance_file() == custom_ptr
    assert read_active_instance() is None

    inst_dir = tmp_path / "my-afterslowly"
    inst_dir.mkdir()
    written = write_active_instance(inst_dir)
    assert written == custom_ptr
    assert custom_ptr.read_text(encoding="utf-8") == f"{inst_dir.resolve()}\n"
    assert read_active_instance() == inst_dir.resolve()

    # 2. XDG_CONFIG_HOME fallback when override is unset
    monkeypatch.delenv("AFTERSLOWLY_ACTIVE_INSTANCE_FILE", raising=False)
    expected_xdg = tmp_path / "xdg" / "afterslowly" / "active-instance"
    assert resolve_active_instance_file() == expected_xdg
    assert read_active_instance() is None
    write_active_instance(inst_dir)
    assert read_active_instance() == inst_dir.resolve()

    # 3. Preset provider aliases normalize cleanly to openai-compatible
    for alias in ("openai", "ollama", "lmstudio", "lm-studio", "deepseek", "openrouter", "groq"):
        assert normalize_agent_plugin_id(alias) == "openai-compatible"
    assert normalize_agent_plugin_id("connectors.echo:EchoAgent") == "connectors.echo:EchoAgent"
