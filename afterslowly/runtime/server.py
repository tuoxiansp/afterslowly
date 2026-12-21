"""Pi-minimal FastAPI + WebSocket runtime server for After Slowly.

Pure Wire Contract v1:
- HTTP: ``GET /health`` (sole HTTP endpoint).
- WebSocket ``/ws/duplex`` (accepts optional ``?v=1`` and ``?debug=1`` query params):
  - Binary C->S: raw mono 16 kHz ``pcm_s16le``.
  - Binary S->C: 12-byte ``<III (turn_id, seq, sample_rate)`` + 24 kHz ``pcm_s16le``.
  - JSON C->S (5): ``playback_done``, ``config``, ``reset``, ``text``, ``cancel``.
  - JSON S->C (8): ``session``, ``state``, ``subtitle``, ``transcript``,
    ``tts_done``, ``audio_clear``, ``task``, ``error``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
import contextlib
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from afterslowly.core.audio_utils import float32_to_pcm16_bytes, pcm16_bytes_to_float32
from afterslowly.core.config import (
    AppConfig,
    DuplexThresholds,
    RESTART_REQUEST_FILENAME,
    read_restart_request,
    sanitize_restart_announce,
    validate_config_file,
)
from afterslowly.core.interfaces import (
    ASRBackend, DialogueAgent, JevBackend, TTSBackend, WorkerBackend, clamp_tts_speed,
)
from afterslowly.core.registry import PluginRegistry, get_default_registry
from afterslowly.runtime.duplex_engine import DuplexEngine
from afterslowly.runtime.middleware import VoiceAgentMiddleware
from afterslowly.runtime.probe import ensure_instance_dir_on_sys_path
from afterslowly.runtime.task_hub import TaskHub

logger = logging.getLogger(__name__)

AUDIO_FRAME_HEADER_FMT = "<III"
AUDIO_FRAME_HEADER_SIZE = struct.calcsize(AUDIO_FRAME_HEADER_FMT)
WIRE_PROTOCOL_VERSION = "1"
LOG_FORMAT = "%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
DEFAULT_POST_RESTART_GREETING = "重启好了，我回来了。"
POST_RESTART_GREETING_TTL_S = 180.0


def pack_tts_audio_frame(
    turn_id: int, seq: int, sample_rate: int, samples: np.ndarray
) -> bytes:
    """Pack a TTS chunk into ``<III (turn_id, seq, sample_rate) + pcm_s16le``."""
    header = struct.pack(
        AUDIO_FRAME_HEADER_FMT,
        int(turn_id) & 0xFFFFFFFF,
        int(seq) & 0xFFFFFFFF,
        int(sample_rate) & 0xFFFFFFFF,
    )
    return header + float32_to_pcm16_bytes(samples)


def configure_logging(level: int | str | None = None) -> None:
    raw = level if level is not None else os.environ.get("DUPLEX_LOG_LEVEL", "INFO")
    resolved = getattr(logging, raw.strip().upper(), logging.INFO) if isinstance(raw, str) else int(raw)
    root_has_stream = any(isinstance(h, logging.StreamHandler) for h in logging.getLogger().handlers)
    shared_handler: logging.StreamHandler[Any] | None = None
    for logger_name in ("afterslowly", "connectors"):
        target = logging.getLogger(logger_name)
        target.setLevel(resolved)
        if root_has_stream:
            continue
        existing = [h for h in target.handlers if isinstance(h, logging.StreamHandler)]
        if existing:
            for h in existing:
                h.setLevel(resolved)
            if shared_handler is None:
                shared_handler = existing[0]
        else:
            if shared_handler is None:
                shared_handler = logging.StreamHandler(sys.stdout)
                shared_handler.setLevel(resolved)
                shared_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
            target.addHandler(shared_handler)


def _build_cors_origins(port: int, extra_origins: list[str] | None = None) -> list[str]:
    origins = ["http://127.0.0.1", "http://localhost", "http://[::1]"]
    for p in dict.fromkeys((int(port), 8765)):
        origins.extend((f"http://127.0.0.1:{p}", f"http://localhost:{p}", f"http://[::1]:{p}"))
    for item in extra_origins or ():
        cleaned = item.strip().rstrip("/")
        if cleaned and cleaned not in origins:
            origins.append(cleaned)
    return origins


@dataclass(slots=True)
class BackendStatus:
    name: str
    plugin_id: str = ""
    status: str = "unloaded"  # unloaded | loading | ready | error
    model_id: str = ""
    load_time_ms: float = 0.0
    error: str | None = None


class RuntimeState:
    """Process-wide lifecycle container for ASR, TurnDetector, TTS, Agent, and TaskHub."""

    def __init__(
        self,
        *,
        config: AppConfig,
        plugins: PluginRegistry,
        asr: ASRBackend | None = None,
        turn_detector: JevBackend | None = None,
        tts: TTSBackend | None = None,
        agent: DialogueAgent | None = None,
        worker: WorkerBackend | None = None,
        task_hub: TaskHub | None = None,
    ) -> None:
        self.config, self.plugins = config, plugins
        self.asr, self.turn_detector, self.tts, self.worker = asr, turn_detector, tts, worker
        self.task_hub = task_hub or (
            TaskHub(worker=worker, sessions_dir=config.sessions_dir, default_cwd=config.worker_agent.extra.get("cwd"))
            if worker is not None else None
        )
        self.agent: DialogueAgent | None = self._wrap_agent(agent) if agent is not None else None
        self.statuses: dict[str, BackendStatus] = {
            "asr": BackendStatus("asr", plugin_id=config.backends.asr),
            "turn_detector": BackendStatus("turn_detector", plugin_id=config.backends.turn_detector),
            "tts": BackendStatus("tts", plugin_id=config.backends.tts),
            "agent": BackendStatus("agent", plugin_id=config.coordinator_agent.plugin),
        }
        self._load_lock = asyncio.Lock()
        self.asr_lock, self.jev_lock, self.tts_lock, self.agent_lock = (asyncio.Lock() for _ in range(4))
        self._loading = False
        self._loading_stage: str | None = None

        for slot, inst in (("asr", self.asr), ("turn_detector", self.turn_detector), ("tts", self.tts), ("agent", self.agent)):
            if inst is not None and getattr(inst, "is_loaded", False):
                self.statuses[slot].status = "ready"
                self.statuses[slot].model_id = getattr(inst, "model_id", "") or type(inst).__name__

    def _speech_plugin_config(self, plugin_id: str) -> dict[str, Any]:
        if plugin_id.strip().lower() not in ("remote-http", "remote", "http"):
            return {}
        cfg: dict[str, Any] = {"timeout_s": self.config.backends.remote_timeout_s}
        if self.config.backends.remote_url:
            cfg["base_url"] = self.config.backends.remote_url
        if self.config.backends.remote_token_env:
            cfg["token_env"] = self.config.backends.remote_token_env
        return cfg

    def _wrap_agent(self, raw_agent: DialogueAgent) -> VoiceAgentMiddleware:
        if isinstance(raw_agent, VoiceAgentMiddleware):
            wrapped = raw_agent
        else:
            worker_active = self.task_hub is not None or self.config.worker_agent.is_active_delegation
            prompt_append = self.config.coordinator_agent.extra.get("system_prompt_append")
            has_native_tools = bool(
                getattr(getattr(raw_agent, "capabilities", None), "tool_access", False)
            )
            wrapped = VoiceAgentMiddleware(
                raw_agent,
                system_prompt_append=str(prompt_append) if prompt_append else None,
                worker_enabled=worker_active,
                worker_agent=self.config.worker_agent if worker_active else None,
                config_file=self.config.config_file if has_native_tools else None,
            )
        if self.task_hub is not None:
            self.task_hub.attach_to_agent(wrapped)
        return wrapped

    def _ensure_task_hub(self) -> TaskHub | None:
        if self.task_hub is not None:
            return self.task_hub
        if self.worker is None and self.config.worker_agent.is_active_delegation:
            ensure_instance_dir_on_sys_path(self.config.instance_dir)
            self.worker = self.plugins.create(
                "worker", self.config.worker_agent.plugin, self.config.worker_agent.to_plugin_config()
            )
        if self.worker is not None:
            self.task_hub = TaskHub(
                worker=self.worker,
                sessions_dir=self.config.sessions_dir,
                default_cwd=self.config.worker_agent.extra.get("cwd"),
            )
        return self.task_hub

    @property
    def is_ready(self) -> bool:
        return all(s.status == "ready" for s in self.statuses.values())

    @property
    def phase(self) -> str:
        if self.is_ready:
            return "ready"
        return "error" if (not self._loading and any(s.status == "error" for s in self.statuses.values())) else "loading"

    @property
    def tts_sample_rate(self) -> int:
        return int(getattr(self.tts, "sample_rate", 24000) or 24000)

    def v1_models_summary(self) -> dict[str, str]:
        return {slot: (st.plugin_id or st.model_id or "unloaded") for slot, st in self.statuses.items()}

    @property
    def model_status(self) -> dict[str, str]:
        return {slot: st.status for slot, st in self.statuses.items()}

    @property
    def model_errors(self) -> dict[str, str]:
        return {slot: st.error for slot, st in self.statuses.items() if st.error}

    @property
    def error_summary(self) -> str | None:
        if self.phase != "error":
            return None
        errs = self.model_errors
        if not errs:
            return None
        joined = "; ".join(f"{slot}: {' '.join(msg.split())}" for slot, msg in errs.items())
        return (joined[:237].rstrip() + "...") if len(joined) > 240 else joined

    def active_tasks_count(self, active_engines: Iterable[DuplexEngine] = ()) -> int:
        agent_ids = {tid for eng in active_engines for tid in eng.active_agent_task_ids}
        if self.task_hub is None:
            return len(agent_ids)
        if not agent_ids:
            return self.task_hub.active_count
        hub_ids = {
            str(t["task_id"]) for t in self.task_hub.list_tasks()
            if t.get("status") in ("running", "needs_input") and t.get("task_id")
        }
        return len(hub_ids | agent_ids)

    def v1_health_payload(self, *, active_sessions: int, active_tasks: int | None = None) -> dict[str, Any]:
        phase = self.phase
        tasks = int(active_tasks) if active_tasks is not None else (self.task_hub.active_count if self.task_hub else 0)
        return {
            "ok": phase != "error",
            "ready": self.is_ready,
            "phase": phase,
            "version": WIRE_PROTOCOL_VERSION,
            "audio": {"in_hz": int(self.config.input_sample_rate), "out_hz": self.tts_sample_rate},
            "tts_speed": self.config.tts_speed,
            "active_sessions": int(active_sessions),
            "active_tasks": tasks,
            "models": self.v1_models_summary(),
            "error": self.error_summary,
            "loading_stage": self._loading_stage if phase == "loading" else None,
            "model_status": self.model_status,
            "model_errors": self.model_errors,
        }

    def v1_session_event(self, *, session_id: str | None = None, state: str = "idle") -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "session", "ready": self.is_ready, "phase": self.phase, "state": state,
            "audio": {"in_hz": int(self.config.input_sample_rate), "out_hz": self.tts_sample_rate},
            "tts_speed": self.config.tts_speed, "models": self.v1_models_summary(),
        }
        if session_id is not None:
            payload["session_id"] = session_id
        return payload

    async def _load_speech_slot(self, slot: str, plugin_id: str) -> None:
        st, inst = self.statuses[slot], getattr(self, slot)
        if st.status == "ready" and inst is not None:
            return
        st.status, st.error = "loading", None
        t0 = time.perf_counter()
        try:
            if inst is None:
                ensure_instance_dir_on_sys_path(self.config.instance_dir)
                inst = await asyncio.to_thread(self.plugins.create, slot, plugin_id, self._speech_plugin_config(plugin_id))
                setattr(self, slot, inst)
            if not getattr(inst, "is_loaded", False):
                await (inst.aload() if hasattr(inst, "aload") else asyncio.to_thread(inst.load))
            st.load_time_ms = (time.perf_counter() - t0) * 1000.0
            st.model_id = getattr(inst, "model_id", "") or type(inst).__name__
            st.status = "ready"
            logger.info("Loaded backend '%s' (%s) in %.1f ms", slot, st.model_id, st.load_time_ms)
        except Exception as exc:
            err_text = " ".join(str(exc).split()) or type(exc).__name__
            st.load_time_ms, st.status, st.error = (time.perf_counter() - t0) * 1000.0, "error", err_text
            logger.exception("Failed loading backend '%s'", slot)

    async def _load_agent_slot(self) -> None:
        st = self.statuses["agent"]
        if st.status == "ready" and self.agent is not None:
            if self.task_hub is not None and not self.task_hub.is_running:
                await self.task_hub.start()
            return
        st.status, st.error = "loading", None
        t0 = time.perf_counter()
        try:
            hub = self._ensure_task_hub()
            if hub is not None and not hub.is_running:
                await hub.start()
            if self.agent is None:
                ensure_instance_dir_on_sys_path(self.config.instance_dir)
                raw = self.plugins.create("agent", self.config.coordinator_agent.plugin, self.config.coordinator_agent.to_plugin_config())
                self.agent = self._wrap_agent(raw)
            elif hub is not None:
                hub.attach_to_agent(self.agent)
            if not getattr(self.agent, "is_loaded", False):
                await self.agent.start()
            try:
                health = await asyncio.wait_for(self.agent.health_check(), timeout=5.0)
            except TimeoutError as exc:
                raise RuntimeError("Coordinator agent health check timed out after 5s.") from exc
            if hasattr(health, "available") and not health.available:
                detail = getattr(health, "hint", None) or getattr(health, "reason", None) or "Coordinator agent health check failed."
                raise RuntimeError(str(detail))
            st.load_time_ms = (time.perf_counter() - t0) * 1000.0
            st.model_id = getattr(self.agent, "model_id", "") or type(self.agent).__name__
            st.status = "ready"
            logger.info("Started agent '%s' in %.1f ms", st.model_id, st.load_time_ms)
        except Exception as exc:
            err_text = " ".join(str(exc).split()) or type(exc).__name__
            st.load_time_ms, st.status, st.error = (time.perf_counter() - t0) * 1000.0, "error", err_text
            logger.exception("Failed starting coordinator agent")

    async def ensure_loaded(self) -> None:
        async with self._load_lock:
            if self.is_ready:
                if self.task_hub is not None and not self.task_hub.is_running:
                    await self.task_hub.start()
                return
            self._loading = True
            try:
                # Fast pre-flight: validate & start coordinator agent BEFORE downloading/loading heavy local MLX weights.
                if self.statuses["agent"].status != "ready":
                    self._loading_stage = "agent"
                    await self._load_agent_slot()
                    if self.statuses["agent"].status == "error":
                        return
                for slot, pid in (
                    ("asr", self.config.backends.asr),
                    ("turn_detector", self.config.backends.turn_detector),
                    ("tts", self.config.backends.tts),
                ):
                    if self.statuses[slot].status != "ready":
                        self._loading_stage = slot
                        await self._load_speech_slot(slot, pid)
                        if self.statuses[slot].status == "error":
                            return
            finally:
                self._loading_stage = None
                self._loading = False

    async def shutdown(self) -> None:
        if self.task_hub is not None:
            with contextlib.suppress(Exception):
                await self.task_hub.stop(close_worker=True)
        if self.agent is not None:
            with contextlib.suppress(Exception):
                await self.agent.close()
        for inst in (self.asr, self.turn_detector, self.tts):
            if inst is None:
                continue
            with contextlib.suppress(Exception):
                if hasattr(inst, "aclose"):
                    await inst.aclose()  # type: ignore[attr-defined]
                elif hasattr(inst, "close"):
                    inst.close()  # type: ignore[attr-defined]


def create_app(
    *,
    config: AppConfig | None = None,
    asr: ASRBackend | None = None,
    turn_detector: JevBackend | None = None,
    jev: JevBackend | None = None,
    tts: TTSBackend | None = None,
    agent: DialogueAgent | None = None,
    worker: WorkerBackend | None = None,
    task_hub: TaskHub | None = None,
    plugin_registry: PluginRegistry | None = None,
    enable_restart_watcher: bool = True,
    restart_poll_interval_s: float = 0.15,
    restart_drain_timeout_s: float = 15.0,
    post_restart_pending: bool = False,
    post_restart_announce: str | None = None,
    post_restart_at: float | None = None,
) -> FastAPI:
    """Create the Pi-minimal After Slowly runtime ASGI application."""
    configure_logging()
    cfg = config or AppConfig()
    ensure_instance_dir_on_sys_path(cfg.instance_dir)
    plugins = plugin_registry or get_default_registry()
    if turn_detector is not None and jev is not None and turn_detector is not jev:
        raise ValueError("Pass either 'turn_detector' or 'jev', not both.")

    runtime = RuntimeState(
        config=cfg, plugins=plugins, asr=asr,
        turn_detector=turn_detector if turn_detector is not None else jev,
        tts=tts, agent=agent, worker=worker, task_hub=task_hub,
    )
    active_engines: set[DuplexEngine] = set()
    active_ws_senders: set[Callable[[dict[str, Any]], Awaitable[None]]] = set()
    active_ws_closers: set[Callable[[], Awaitable[None]]] = set()
    preload_task: asyncio.Task[Any] | None = None
    restart_watcher_task: asyncio.Task[Any] | None = None
    restart_draining: bool = False
    pending_post_restart: bool = bool(post_restart_pending)
    pending_post_restart_announce: str | None = sanitize_restart_announce(post_restart_announce)
    pending_post_restart_at: float | None = (
        float(post_restart_at)
        if post_restart_at is not None
        else (time.time() if pending_post_restart else None)
    )

    def _consume_post_restart_greeting() -> str | None:
        nonlocal pending_post_restart, pending_post_restart_announce, pending_post_restart_at
        if not pending_post_restart:
            return None
        pending_post_restart = False
        app.state.post_restart_pending = False
        announce = pending_post_restart_announce
        pending_post_restart_announce = None
        ts = pending_post_restart_at
        pending_post_restart_at = None
        if not cfg.reconnect_greeting:
            return None
        if ts is not None and (time.time() - ts) > POST_RESTART_GREETING_TTL_S:
            return None
        return announce or cfg.reconnect_greeting_text or DEFAULT_POST_RESTART_GREETING

    async def _broadcast_ws(payload: dict[str, Any]) -> None:
        for sender in list(active_ws_senders):
            with contextlib.suppress(Exception):
                await sender(payload)

    async def _close_active_websockets() -> None:
        for closer in list(active_ws_closers):
            with contextlib.suppress(Exception):
                await closer()

    def _apply_config_update(tts_speed: float | None, raw_thresholds: dict[str, Any] | None) -> None:
        changed = False
        if raw_thresholds:
            merged = cfg.thresholds.model_dump()
            patch = {k: v for k, v in raw_thresholds.items() if k in merged and v is not None}
            if patch:
                merged.update(patch)
                cfg.thresholds = DuplexThresholds.model_validate(merged)
                for eng in list(active_engines):
                    eng.update_thresholds(patch)
                changed = True
        if tts_speed is not None:
            if isinstance(tts_speed, bool):
                raise ValueError("tts_speed must be a float, not bool")
            cfg.tts_speed = clamp_tts_speed(float(tts_speed))
            for eng in list(active_engines):
                eng.update_tts_speed(cfg.tts_speed)
            changed = True
        if changed:
            with contextlib.suppress(OSError):
                cfg.save_persisted()

    async def _restart_watcher_loop() -> None:
        nonlocal restart_draining
        watcher_started_at = time.time()
        poll_s = max(0.01, float(restart_poll_interval_s))
        drain_timeout_s = max(0.05, float(restart_drain_timeout_s))
        while True:
            await asyncio.sleep(poll_s)
            trigger_path: Path = app.state.restart_request_file
            if not trigger_path.exists():
                continue

            req = read_restart_request(trigger_path)
            with contextlib.suppress(OSError):
                trigger_path.unlink()

            raw_requested_at = (req or {}).get("requested_at")
            if (
                isinstance(raw_requested_at, (int, float))
                and not isinstance(raw_requested_at, bool)
                and float(raw_requested_at) < (watcher_started_at - 0.05)
            ):
                logger.warning(
                    "Ignoring stale pre-boot restart request (requested_at=%.3f < watcher_started_at=%.3f, trigger=%s)",
                    float(raw_requested_at),
                    watcher_started_at,
                    trigger_path,
                )
                continue

            reason = str((req or {}).get("reason") or "restart_requested")
            source = str((req or {}).get("source") or "unknown")
            announce = sanitize_restart_announce((req or {}).get("announce"))
            logger.info(
                "Received graceful restart request from %s (reason=%s, trigger=%s)",
                source,
                reason,
                trigger_path,
            )

            cfg_ok, cfg_errors = validate_config_file(cfg.config_file)
            if not cfg_ok:
                err_msg = "; ".join(cfg_errors) or f"Invalid config file: {cfg.config_file}"
                logger.error("Aborting planned restart due to invalid config.json: %s", err_msg)
                await _broadcast_ws(
                    {
                        "type": "error",
                        "code": "CONFIG_INVALID",
                        "message": err_msg,
                        "recoverable": True,
                    }
                )
                continue

            restart_draining = True
            app.state.restart_draining = True
            for eng in list(active_engines):
                eng.begin_restart_drain()

            waited_for_turn = False
            drain_deadline = time.monotonic() + drain_timeout_s
            while any(eng.is_turn_active for eng in list(active_engines)):
                waited_for_turn = True
                if time.monotonic() >= drain_deadline:
                    logger.warning(
                        "Restart drain timed out after %.1fs with active turn(s); proceeding with restart",
                        drain_timeout_s,
                    )
                    break
                await asyncio.sleep(0.05)

            await asyncio.sleep(0.25 if waited_for_turn else 0.10)
            await _broadcast_ws({"type": "state", "state": "idle", "reason": "restarting"})
            await asyncio.sleep(0.15)

            with contextlib.suppress(OSError):
                trigger_path.unlink()

            app.state.restart_announce = announce
            app.state.restart_requested = True
            uvicorn_srv = getattr(app.state, "uvicorn_server", None)
            if uvicorn_srv is not None:
                uvicorn_srv.should_exit = True
                await _close_active_websockets()
            return

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal preload_task, restart_watcher_task
        if cfg.preload_models and not runtime.is_ready:
            preload_task = asyncio.create_task(runtime.ensure_loaded(), name="afterslowly-preload")
        elif runtime.task_hub is not None and not runtime.task_hub.is_running:
            await runtime.task_hub.start()
        if enable_restart_watcher:
            restart_watcher_task = asyncio.create_task(
                _restart_watcher_loop(), name="afterslowly-restart-watcher"
            )
        try:
            yield
        finally:
            if restart_watcher_task is not None:
                if not restart_watcher_task.done():
                    restart_watcher_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await restart_watcher_task
                restart_watcher_task = None
            if preload_task is not None and not preload_task.done():
                preload_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await preload_task
            for eng in list(active_engines):
                with contextlib.suppress(Exception):
                    await eng.stop()
            active_engines.clear()
            active_ws_senders.clear()
            active_ws_closers.clear()
            await runtime.shutdown()

    app = FastAPI(title="After Slowly Runtime", version="1.0.0", lifespan=lifespan)
    app.state.config, app.state.runtime, app.state.plugin_registry, app.state.active_engines = cfg, runtime, plugins, active_engines
    app.state.restart_requested = False
    app.state.restart_announce = None
    app.state.restart_draining = False
    app.state.post_restart_pending = pending_post_restart
    app.state.uvicorn_server = None
    app.state.restart_request_file = cfg.logs_dir / RESTART_REQUEST_FILENAME
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_build_cors_origins(cfg.port, cfg.extra_cors_origins()),
        allow_credentials=False, allow_methods=["*"], allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(runtime.v1_health_payload(
            active_sessions=len(active_engines), active_tasks=runtime.active_tasks_count(active_engines),
        ))

    @app.websocket("/ws/duplex")
    async def ws_duplex(websocket: WebSocket) -> None:
        await websocket.accept()
        debug_mode = (websocket.query_params.get("debug") or "").strip().lower() in ("1", "true", "yes")
        send_lock = asyncio.Lock()
        engine: DuplexEngine | None = None
        greeting_task: asyncio.Task[Any] | None = None

        async def send_json(payload: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_text(json.dumps(payload, ensure_ascii=False))

        async def send_error(code: str, message: str, *, recoverable: bool = True) -> None:
            await send_json({"type": "error", "code": code, "message": message, "recoverable": recoverable})

        async def on_audio(turn_id: int, seq: int, sample_rate: int, samples: np.ndarray) -> None:
            async with send_lock:
                await websocket.send_bytes(pack_tts_audio_frame(turn_id, seq, sample_rate, samples))

        async def close_for_restart() -> None:
            async with send_lock:
                await websocket.close(code=1012, reason="restarting")

        active_ws_senders.add(send_json)
        active_ws_closers.add(close_for_restart)
        try:
            await send_json(runtime.v1_session_event())
            if not runtime.is_ready:
                await runtime.ensure_loaded()
            if not runtime.is_ready:
                err_msg = runtime.error_summary or "One or more backends failed to load. Check GET /health."
                await send_error("BACKEND_LOAD_FAILED", err_msg, recoverable=False)
                return

            assert runtime.asr and runtime.turn_detector and runtime.tts and runtime.agent
            engine = DuplexEngine(
                asr=runtime.asr, jev=runtime.turn_detector, tts=runtime.tts, agent=runtime.agent,
                config=cfg, on_event=send_json, on_audio=on_audio, task_hub=runtime.task_hub,
                sessions_dir=cfg.sessions_dir, debug=debug_mode,
                asr_lock=runtime.asr_lock, jev_lock=runtime.jev_lock, tts_lock=runtime.tts_lock, agent_lock=runtime.agent_lock,
            )
            active_engines.add(engine)
            await engine.start()
            if restart_draining:
                engine.begin_restart_drain()
            await send_json(runtime.v1_session_event(session_id=engine.session_id, state=engine.state.value))
            post_restart_text = _consume_post_restart_greeting()
            if post_restart_text:
                greeting_task = engine.schedule_reconnect_greeting(text=post_restart_text)

            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    if msg["bytes"]:
                        await engine.ingest_pcm_float32(pcm16_bytes_to_float32(msg["bytes"]))
                    continue
                text_data = msg.get("text")
                if not text_data:
                    continue
                try:
                    data = json.loads(text_data)
                    if not isinstance(data, dict):
                        raise ValueError("Expected JSON object")
                except (json.JSONDecodeError, ValueError):
                    await send_error("INVALID_JSON", "Invalid JSON message")
                    continue

                action = str(data.get("type") or "").strip()
                if action == "playback_done":
                    raw_tid = data.get("turn_id", -1)
                    try:
                        if isinstance(raw_tid, bool):
                            raise ValueError("bool is not a valid turn_id")
                        turn_id_val = int(raw_tid)
                    except (TypeError, ValueError):
                        await send_error("INVALID_TURN_ID", f"Invalid turn_id: {raw_tid!r}")
                        continue
                    await engine.notify_playback_done(turn_id_val)
                elif action == "config":
                    try:
                        raw_th = data.get("thresholds")
                        _apply_config_update(data.get("tts_speed"), raw_th if isinstance(raw_th, dict) else None)
                    except (ValidationError, TypeError, ValueError) as exc:
                        await send_error("INVALID_CONFIG", f"Invalid config update: {exc}")
                        continue
                    await send_json(runtime.v1_session_event(session_id=engine.session_id, state=engine.state.value))
                elif action == "reset":
                    await engine.reset(reset_history=bool(data.get("reset_history", True)))
                elif action == "cancel":
                    await engine.cancel_speaking()
                elif action == "text":
                    await engine.inject_text(str(data.get("text", "")))
                else:
                    await send_error("UNKNOWN_EVENT", f"Unknown message type: {action}")
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.exception("ws_handler_error")
            with contextlib.suppress(Exception):
                await send_error("WEBSOCKET_ERROR", str(exc), recoverable=False)
        finally:
            active_ws_senders.discard(send_json)
            active_ws_closers.discard(close_for_restart)
            if greeting_task is not None and not greeting_task.done():
                greeting_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await greeting_task
            if engine is not None:
                active_engines.discard(engine)
                await engine.stop()

    return app


__all__ = [
    "AUDIO_FRAME_HEADER_FMT", "AUDIO_FRAME_HEADER_SIZE", "BackendStatus",
    "RuntimeState", "WIRE_PROTOCOL_VERSION", "configure_logging", "create_app", "pack_tts_audio_frame",
]
