"""Minimal 4-endpoint FastAPI LAN speech worker hosting ASR, Turn Detector, and TTS.

Resolves speech backends dynamically through :class:`afterslowly.core.registry.PluginRegistry`
(with zero hardcoded MLX imports) and multiplexes per-stream turn-detector state
exclusively via :meth:`~afterslowly.core.interfaces.TurnDetectorBackend.snapshot_state`
and :meth:`~afterslowly.core.interfaces.TurnDetectorBackend.restore_state`.

Endpoints (unchanged 4-endpoint LAN protocol):
- ``GET  /v1/health``         Readiness, capabilities, and loaded model metadata (200/503).
- ``POST /v1/asr``            Stateless one-shot transcription of raw ``pcm_s16le``.
- ``POST /v1/jev/step``       160 ms streaming turn-detector step with 60s TTL stream store.
- ``POST /v1/tts/stream``     Chunked binary ``<II``-framed ``pcm_s16le`` synthesis with abort.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
import contextlib
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import hmac
import logging
import os
import struct
import sys
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
import numpy as np
from pydantic import BaseModel

from afterslowly.core.audio_utils import (
    float32_to_pcm16_bytes,
    pcm16_bytes_to_float32,
)
from afterslowly.core.interfaces import (
    ASRBackend,
    JevDecision,
    TTSBackend,
    TurnDetectorBackend,
)
from afterslowly.core.registry import PluginRegistry, get_default_registry
from afterslowly.speech.audio_io import resample_pcm

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

TTS_FRAME_HEADER_FMT = "<II"
TTS_FRAME_HEADER_SIZE = struct.calcsize(TTS_FRAME_HEADER_FMT)
TTS_FLAG_IS_LAST = 1

DEFAULT_WORKER_HOST = "0.0.0.0"
DEFAULT_WORKER_PORT = 8766
DEFAULT_WORKER_ASR_PLUGIN = "qwen3-mlx"
DEFAULT_WORKER_TURN_DETECTOR_PLUGIN = "qwen-jev-mlx"
DEFAULT_WORKER_TTS_PLUGIN = "qwen3-mlx"

DEFAULT_JEV_STREAM_TTL_S = 60.0
DEFAULT_JEV_MAX_STREAMS = 4
DEFAULT_MAX_ASR_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB (~5.4 min @ 16kHz pcm_s16le)
DEFAULT_MAX_JEV_BODY_BYTES = 1 * 1024 * 1024   # 1 MiB (>30s @ 16kHz pcm_s16le)

_LOG_LEVELS: dict[str, int] = {
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
}


class _WorkerStreamHandler(logging.StreamHandler):
    """Distinct stream handler class used to avoid duplicate console handlers."""


def _configure_worker_logging(level: int | str | None = None) -> None:
    raw_level = level if level is not None else os.environ.get("DUPLEX_LOG_LEVEL", "INFO")
    if isinstance(raw_level, str):
        resolved_level = _LOG_LEVELS.get(raw_level.strip().upper(), logging.INFO)
    else:
        resolved_level = int(raw_level)

    pkg_logger = logging.getLogger("afterslowly")
    pkg_logger.setLevel(resolved_level)
    root_logger = logging.getLogger()
    has_console = any(
        isinstance(h, _WorkerStreamHandler)
        or (
            isinstance(h, logging.StreamHandler)
            and type(h).__module__.startswith("logging")
        )
        for h in (*pkg_logger.handlers, *root_logger.handlers)
    )
    if not has_console:
        handler = _WorkerStreamHandler(sys.stdout)
        handler.setLevel(resolved_level)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
        pkg_logger.addHandler(handler)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Read request body up to ``max_bytes``, raising HTTP 413 if exceeded."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length.strip()) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Request body exceeds maximum allowed size of {max_bytes} bytes",
                )
        except ValueError:
            pass

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Request body exceeds maximum allowed size of {max_bytes} bytes",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def pack_tts_stream_frame(samples: np.ndarray, *, is_last: bool) -> bytes:
    """Pack one ``POST /v1/tts/stream`` frame: ``<II (flags, num_bytes) + pcm_s16le``."""
    payload = float32_to_pcm16_bytes(samples) if samples.size > 0 else b""
    flags = TTS_FLAG_IS_LAST if is_last else 0
    return struct.pack(TTS_FRAME_HEADER_FMT, flags, len(payload)) + payload


@dataclass
class _JevStreamSlot:
    """Ephemeral per-stream snapshot slot for ``POST /v1/jev/step``."""

    stream_id: str
    last_used: float = field(default_factory=time.monotonic)
    saved_state: Any = None


class _JevStreamManager:
    """Multiplexes per-stream turn-detector states via ``snapshot_state``/``restore_state``.

    Uses a dedicated single-thread executor and internal lock so device-pinned
    turn-detector state is never accessed concurrently and zero private attributes
    on the turn-detector backend are ever inspected.
    """

    def __init__(
        self,
        *,
        ttl_s: float = DEFAULT_JEV_STREAM_TTL_S,
        max_streams: int = DEFAULT_JEV_MAX_STREAMS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.ttl_s = max(1.0, float(ttl_s))
        self.max_streams = max(1, int(max_streams))
        self._clock: Callable[[], float] = clock or time.monotonic
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="speech-worker-jev",
        )
        self._slots: dict[str, _JevStreamSlot] = {}
        self._active_stream_id: str | None = None
        self._ever_activated: bool = False

    def _evict_expired(self, now: float) -> None:
        expired = [
            sid
            for sid, slot in self._slots.items()
            if (now - slot.last_used) > self.ttl_s
        ]
        for sid in expired:
            self._slots.pop(sid, None)
            if self._active_stream_id == sid:
                self._active_stream_id = None

    def _evict_lru(self, *, keep: str | None = None) -> None:
        while len(self._slots) > self.max_streams:
            candidates = [s for sid, s in self._slots.items() if sid != keep]
            if not candidates:
                break
            oldest = min(candidates, key=lambda s: s.last_used)
            self._slots.pop(oldest.stream_id, None)
            if self._active_stream_id == oldest.stream_id:
                self._active_stream_id = None

    def _load_sync(self, jev: TurnDetectorBackend) -> None:
        with self._lock:
            jev.load()

    async def load_async(self, jev: TurnDetectorBackend) -> None:
        """Load the turn-detector backend on the pinned Jev executor thread."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, lambda: self._load_sync(jev))

    def step_sync(
        self,
        jev: TurnDetectorBackend,
        *,
        stream_id: str,
        pcm: np.ndarray,
        sample_rate: int,
        assistant_speaking: bool,
        reset: bool,
    ) -> JevDecision:
        """Execute one turn-detector step or reset using explicit state snapshots."""
        t0 = time.perf_counter()
        now = self._clock()
        sid = (stream_id or "default").strip() or "default"

        with self._lock:
            # 1. Persist outgoing active stream state before switching streams.
            if self._active_stream_id is not None and self._active_stream_id != sid:
                prev_slot = self._slots.get(self._active_stream_id)
                if prev_slot is not None and (now - prev_slot.last_used) <= self.ttl_s:
                    prev_slot.saved_state = jev.snapshot_state()

            # 2. Expire stale streams (including `sid` itself if idle past TTL).
            self._evict_expired(now)

            # 3. Activate requested stream in `jev`.
            slot = self._slots.get(sid)
            is_new_slot = slot is None
            if is_new_slot:
                slot = _JevStreamSlot(stream_id=sid, last_used=now)
                self._slots[sid] = slot
                self._evict_lru(keep=sid)

            if reset:
                jev.reset()
                slot.saved_state = None
            elif self._active_stream_id == sid:
                pass
            elif not is_new_slot and slot.saved_state is not None:
                jev.restore_state(slot.saved_state)
            elif self._ever_activated:
                jev.restore_state(None)

            self._active_stream_id = sid
            self._ever_activated = True
            slot.last_used = now

            if pcm.size == 0:
                return JevDecision(
                    turn_complete_prob=0.0,
                    barge_in_prob=0.0,
                    speech_prob=0.0,
                    is_backchannel=False,
                    raw_scores={
                        "reset": 1.0 if reset else 0.0,
                        "rms": 0.0,
                        "gated": 1.0,
                    },
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            target_sr = int(jev.sample_rate)
            audio = (
                resample_pcm(pcm, sample_rate, target_sr)
                if sample_rate != target_sr
                else pcm
            )
            return jev.step(audio, assistant_speaking=assistant_speaking)

    async def step_async(
        self,
        jev: TurnDetectorBackend,
        *,
        stream_id: str,
        pcm: np.ndarray,
        sample_rate: int,
        assistant_speaking: bool,
        reset: bool,
    ) -> JevDecision:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.step_sync(
                jev,
                stream_id=stream_id,
                pcm=pcm,
                sample_rate=sample_rate,
                assistant_speaking=assistant_speaking,
                reset=reset,
            ),
        )

    def close(self) -> None:
        self._executor.shutdown(wait=False)


class TTSStreamRequest(BaseModel):
    text: str
    voice: str | None = None
    language: str | None = None
    speed: float | None = None
    instruct: str | None = None


class WorkerState:
    """Manages plugin resolution and lifecycle of the three speech backends (ASR, Jev, TTS)."""

    def __init__(
        self,
        *,
        asr: ASRBackend | None = None,
        turn_detector: TurnDetectorBackend | None = None,
        tts: TTSBackend | None = None,
        registry: PluginRegistry | None = None,
        asr_plugin: str | None = None,
        turn_detector_plugin: str | None = None,
        tts_plugin: str | None = None,
        asr_config: dict[str, Any] | None = None,
        turn_detector_config: dict[str, Any] | None = None,
        tts_config: dict[str, Any] | None = None,
        jev_stream_ttl_s: float = DEFAULT_JEV_STREAM_TTL_S,
        jev_max_streams: int = DEFAULT_JEV_MAX_STREAMS,
        jev_clock: Callable[[], float] | None = None,
    ) -> None:
        self.started_at = time.monotonic()
        self.asr: ASRBackend | None = asr
        self.jev: TurnDetectorBackend | None = turn_detector
        self.tts: TTSBackend | None = tts

        self._registry: PluginRegistry | None = registry
        self.asr_plugin: str = (
            (asr_plugin or "").strip()
            or os.environ.get("DUPLEX_WORKER_ASR_PLUGIN", "").strip()
            or DEFAULT_WORKER_ASR_PLUGIN
        )
        self.turn_detector_plugin: str = (
            (turn_detector_plugin or "").strip()
            or os.environ.get("DUPLEX_WORKER_TURN_DETECTOR_PLUGIN", "").strip()
            or DEFAULT_WORKER_TURN_DETECTOR_PLUGIN
        )
        self.tts_plugin: str = (
            (tts_plugin or "").strip()
            or os.environ.get("DUPLEX_WORKER_TTS_PLUGIN", "").strip()
            or DEFAULT_WORKER_TTS_PLUGIN
        )
        self.asr_config: dict[str, Any] = dict(asr_config) if asr_config else {}
        self.turn_detector_config: dict[str, Any] = (
            dict(turn_detector_config) if turn_detector_config else {}
        )
        self.tts_config: dict[str, Any] = dict(tts_config) if tts_config else {}

        self.jev_streams = _JevStreamManager(
            ttl_s=jev_stream_ttl_s,
            max_streams=jev_max_streams,
            clock=jev_clock,
        )

        self._load_lock = asyncio.Lock()
        self.asr_ready = bool(asr is not None and asr.is_loaded)
        self.jev_ready = bool(turn_detector is not None and turn_detector.is_loaded)
        self.tts_ready = bool(tts is not None and tts.is_loaded)
        self.errors: dict[str, str | None] = {
            "asr": None,
            "jev": None,
            "tts": None,
        }

    @property
    def turn_detector(self) -> TurnDetectorBackend | None:
        return self.jev

    @property
    def is_ready(self) -> bool:
        return self.asr_ready and self.jev_ready and self.tts_ready

    def _get_registry(self) -> PluginRegistry:
        if self._registry is None:
            self._registry = get_default_registry()
        return self._registry

    def _create_asr(self) -> ASRBackend:
        backend = self._get_registry().create("asr", self.asr_plugin, self.asr_config)
        if not isinstance(backend, ASRBackend):
            raise TypeError(
                f"ASR plugin {self.asr_plugin!r} returned {type(backend).__name__}, "
                "expected ASRBackend"
            )
        return backend

    def _create_turn_detector(self) -> TurnDetectorBackend:
        backend = self._get_registry().create(
            "turn_detector", self.turn_detector_plugin, self.turn_detector_config
        )
        if not isinstance(backend, TurnDetectorBackend):
            raise TypeError(
                f"Turn detector plugin {self.turn_detector_plugin!r} returned "
                f"{type(backend).__name__}, expected TurnDetectorBackend"
            )
        return backend

    def _create_tts(self) -> TTSBackend:
        backend = self._get_registry().create("tts", self.tts_plugin, self.tts_config)
        if not isinstance(backend, TTSBackend):
            raise TypeError(
                f"TTS plugin {self.tts_plugin!r} returned {type(backend).__name__}, "
                "expected TTSBackend"
            )
        return backend

    async def ensure_loaded(self) -> None:
        """Resolve and load all 3 backends sequentially to avoid GPU/Metal contention."""
        async with self._load_lock:
            # 1. ASR
            if not self.asr_ready:
                t0 = time.perf_counter()
                try:
                    if self.asr is None:
                        self.asr = await asyncio.to_thread(self._create_asr)
                    if not self.asr.is_loaded:
                        await self.asr.aload()
                    self.asr_ready = True
                    self.errors["asr"] = None
                    logger.info(
                        "worker_loaded model=asr plugin=%s id=%s elapsed_s=%.2f",
                        self.asr_plugin,
                        self.asr.model_id,
                        time.perf_counter() - t0,
                    )
                except Exception as exc:
                    self.errors["asr"] = str(exc)
                    logger.exception("worker_load_failed model=asr")

            # 2. Turn Detector (Jev)
            if not self.jev_ready:
                t0 = time.perf_counter()
                try:
                    if self.jev is None:
                        self.jev = await asyncio.to_thread(self._create_turn_detector)
                    if not self.jev.is_loaded:
                        await self.jev_streams.load_async(self.jev)
                    self.jev_ready = True
                    self.errors["jev"] = None
                    logger.info(
                        "worker_loaded model=jev plugin=%s id=%s elapsed_s=%.2f",
                        self.turn_detector_plugin,
                        self.jev.model_id,
                        time.perf_counter() - t0,
                    )
                except Exception as exc:
                    self.errors["jev"] = str(exc)
                    logger.exception("worker_load_failed model=jev")

            # 3. TTS
            if not self.tts_ready:
                t0 = time.perf_counter()
                try:
                    if self.tts is None:
                        self.tts = await asyncio.to_thread(self._create_tts)
                    if not self.tts.is_loaded:
                        await asyncio.to_thread(self.tts.load)
                    self.tts_ready = True
                    self.errors["tts"] = None
                    logger.info(
                        "worker_loaded model=tts plugin=%s id=%s elapsed_s=%.2f",
                        self.tts_plugin,
                        self.tts.model_id,
                        time.perf_counter() - t0,
                    )
                except Exception as exc:
                    self.errors["tts"] = str(exc)
                    logger.exception("worker_load_failed model=tts")

    def health_payload(self) -> dict[str, Any]:
        asr_info: dict[str, Any] = {
            "ready": self.asr_ready,
            "model_id": self.asr.model_id if self.asr is not None else "",
            "sample_rate": int(self.asr.sample_rate) if self.asr is not None else 16000,
        }
        if self.errors["asr"]:
            asr_info["error"] = self.errors["asr"]

        jev_info: dict[str, Any] = {
            "ready": self.jev_ready,
            "model_id": self.jev.model_id if self.jev is not None else "",
            "sample_rate": int(self.jev.sample_rate) if self.jev is not None else 16000,
            "step_ms": int(self.jev.step_ms) if self.jev is not None else 160,
        }
        if self.errors["jev"]:
            jev_info["error"] = self.errors["jev"]

        supported_voices: list[str] = []
        if self.tts is not None:
            caps_voices = self.tts.capabilities.supported_voices
            if caps_voices:
                supported_voices = [str(v) for v in caps_voices]
            elif hasattr(self.tts, "supported_voices"):
                supported_voices = [
                    str(v) for v in self.tts.supported_voices  # type: ignore[attr-defined]
                ]

        tts_info: dict[str, Any] = {
            "ready": self.tts_ready,
            "model_id": self.tts.model_id if self.tts is not None else "",
            "sample_rate": int(self.tts.sample_rate) if self.tts is not None else 24000,
            "supported_voices": supported_voices,
        }
        if self.errors["tts"]:
            tts_info["error"] = self.errors["tts"]

        return {
            "status": "ok" if self.is_ready else "warming_up",
            "ready": self.is_ready,
            "uptime_s": round(time.monotonic() - self.started_at, 2),
            "models": {
                "asr": asr_info,
                "jev": jev_info,
                "tts": tts_info,
            },
        }


def create_worker_app(
    *,
    asr: ASRBackend | None = None,
    turn_detector: TurnDetectorBackend | None = None,
    jev: TurnDetectorBackend | None = None,
    tts: TTSBackend | None = None,
    registry: PluginRegistry | None = None,
    asr_plugin: str | None = None,
    turn_detector_plugin: str | None = None,
    tts_plugin: str | None = None,
    asr_config: dict[str, Any] | None = None,
    turn_detector_config: dict[str, Any] | None = None,
    tts_config: dict[str, Any] | None = None,
    preload_models: bool | None = None,
    token: str | None = None,
    jev_stream_ttl_s: float = DEFAULT_JEV_STREAM_TTL_S,
    jev_max_streams: int = DEFAULT_JEV_MAX_STREAMS,
    jev_clock: Callable[[], float] | None = None,
    max_asr_body_bytes: int | None = None,
    max_jev_body_bytes: int | None = None,
) -> FastAPI:
    """Create the 4-endpoint FastAPI LAN speech worker ASGI application."""
    if turn_detector is not None and jev is not None and turn_detector is not jev:
        raise ValueError("Pass either 'turn_detector' or 'jev', not two different instances.")
    resolved_turn_detector = turn_detector if turn_detector is not None else jev

    should_preload = (
        _env_bool("DUPLEX_WORKER_PRELOAD", True)
        if preload_models is None
        else bool(preload_models)
    )
    resolved_token = (
        token if token is not None else os.environ.get("DUPLEX_WORKER_TOKEN", "")
    ).strip() or None
    resolved_max_asr_bytes = (
        max(1, int(max_asr_body_bytes))
        if max_asr_body_bytes is not None
        else _env_int("DUPLEX_WORKER_MAX_ASR_BYTES", DEFAULT_MAX_ASR_BODY_BYTES)
    )
    resolved_max_jev_bytes = (
        max(1, int(max_jev_body_bytes))
        if max_jev_body_bytes is not None
        else _env_int("DUPLEX_WORKER_MAX_JEV_BYTES", DEFAULT_MAX_JEV_BODY_BYTES)
    )

    state = WorkerState(
        asr=asr,
        turn_detector=resolved_turn_detector,
        tts=tts,
        registry=registry,
        asr_plugin=asr_plugin,
        turn_detector_plugin=turn_detector_plugin,
        tts_plugin=tts_plugin,
        asr_config=asr_config,
        turn_detector_config=turn_detector_config,
        tts_config=tts_config,
        jev_stream_ttl_s=jev_stream_ttl_s,
        jev_max_streams=jev_max_streams,
        jev_clock=jev_clock,
    )
    preload_task_holder: dict[str, asyncio.Task[None] | None] = {"task": None}

    def _require_auth(request: Request) -> None:
        if not resolved_token:
            return
        header = request.headers.get("authorization", "")
        prefix = "Bearer "
        if not header.startswith(prefix):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        provided = header[len(prefix) :].strip()
        if not hmac.compare_digest(provided, resolved_token):
            raise HTTPException(status_code=401, detail="Invalid Bearer token")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _configure_worker_logging()
        logger.info(
            "worker_startup preload=%s auth_enabled=%s max_asr_bytes=%d max_jev_bytes=%d",
            should_preload,
            bool(resolved_token),
            resolved_max_asr_bytes,
            resolved_max_jev_bytes,
        )
        if not resolved_token:
            logger.warning(
                "worker_auth_disabled: DUPLEX_WORKER_TOKEN is not set; /v1/* endpoints are "
                "unauthenticated. Set DUPLEX_WORKER_TOKEN before exposing on a shared network."
            )
        if should_preload and not state.is_ready:
            preload_task_holder["task"] = asyncio.create_task(
                state.ensure_loaded(),
                name="afterslowly-speech-worker-preload",
            )
        try:
            yield
        finally:
            task = preload_task_holder["task"]
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            if state.tts is not None:
                with contextlib.suppress(Exception):
                    state.tts.reset()
            state.jev_streams.close()

    app = FastAPI(
        title="After Slowly Speech Inference Worker",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.worker_state = state

    @app.get("/v1/health")
    async def v1_health(request: Request) -> JSONResponse:
        _require_auth(request)
        payload = state.health_payload()
        status_code = 200 if payload["ready"] else 503
        return JSONResponse(payload, status_code=status_code)

    @app.post("/v1/asr")
    async def v1_asr(
        request: Request,
        sample_rate: int = Query(default=16000, ge=8000, le=96000),
        language: str | None = Query(default=None),
        is_final: bool = Query(default=True),
    ) -> JSONResponse:
        _require_auth(request)
        if not state.asr_ready or state.asr is None:
            raise HTTPException(status_code=503, detail="ASR model is not ready")

        raw = await _read_bounded_body(request, resolved_max_asr_bytes)
        if not raw:
            return JSONResponse(
                {
                    "text": "",
                    "is_final": bool(is_final),
                    "language": None,
                    "latency_ms": 0.0,
                }
            )
        pcm = pcm16_bytes_to_float32(raw)
        if pcm.size == 0:
            return JSONResponse(
                {
                    "text": "",
                    "is_final": bool(is_final),
                    "language": None,
                    "latency_ms": 0.0,
                }
            )

        t0 = time.perf_counter()
        result = await state.asr.atranscribe(
            pcm,
            sample_rate=sample_rate,
            language=language,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latency_ms = result.latency_ms if result.latency_ms > 0 else elapsed_ms
        return JSONResponse(
            {
                "text": result.text,
                "is_final": bool(is_final),
                "language": result.language,
                "latency_ms": round(float(latency_ms), 2),
            }
        )

    @app.post("/v1/jev/step")
    async def v1_jev_step(
        request: Request,
        assistant_speaking: bool = Query(default=False),
        reset: bool = Query(default=False),
        stream_id: str = Query(default="default"),
        sample_rate: int = Query(default=16000, ge=8000, le=96000),
    ) -> JSONResponse:
        _require_auth(request)
        if not state.jev_ready or state.jev is None:
            raise HTTPException(status_code=503, detail="Turn detector model is not ready")

        raw = await _read_bounded_body(request, resolved_max_jev_bytes)
        pcm = pcm16_bytes_to_float32(raw) if raw else np.empty(0, dtype=np.float32)

        t0 = time.perf_counter()
        decision = await state.jev_streams.step_async(
            state.jev,
            stream_id=stream_id,
            pcm=pcm,
            sample_rate=sample_rate,
            assistant_speaking=assistant_speaking,
            reset=reset,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latency_ms = decision.latency_ms if decision.latency_ms > 0 else elapsed_ms
        return JSONResponse(
            {
                "turn_complete_prob": float(decision.turn_complete_prob),
                "barge_in_prob": float(decision.barge_in_prob),
                "speech_prob": float(decision.speech_prob),
                "is_backchannel": bool(decision.is_backchannel),
                "raw_scores": {
                    str(k): float(v) for k, v in (decision.raw_scores or {}).items()
                },
                "latency_ms": round(float(latency_ms), 2),
            }
        )

    @app.post("/v1/tts/stream")
    async def v1_tts_stream(
        request: Request,
        req: TTSStreamRequest,
    ) -> StreamingResponse:
        _require_auth(request)
        if not state.tts_ready or state.tts is None:
            raise HTTPException(status_code=503, detail="TTS model is not ready")

        tts = state.tts
        sample_rate = int(tts.sample_rate)
        model_id = str(tts.model_id or "tts")
        t_req = time.perf_counter()

        async def _audio_frame_generator() -> AsyncIterator[bytes]:
            cancel_event = asyncio.Event()
            logged_ttfa = False
            raw_speed = req.speed
            if raw_speed is None and hasattr(tts, "default_speed"):
                raw_speed = tts.default_speed  # type: ignore[attr-defined]
            logged_speed = float(raw_speed) if raw_speed is not None else 1.0

            async def _watch_disconnect() -> None:
                try:
                    while not cancel_event.is_set():
                        if await request.is_disconnected():
                            cancel_event.set()
                            return
                        await asyncio.sleep(0.02)
                except asyncio.CancelledError:
                    return
                except Exception:
                    return

            monitor_task = asyncio.create_task(_watch_disconnect())
            try:
                kwargs: dict[str, Any] = {
                    "voice": req.voice,
                    "language": req.language,
                    "speed": req.speed,
                }
                if req.instruct is not None:
                    kwargs["instruct"] = req.instruct
                try:
                    stream = tts.synthesize_stream(req.text, cancel_event, **kwargs)
                except TypeError:
                    kwargs.pop("instruct", None)
                    stream = tts.synthesize_stream(req.text, cancel_event, **kwargs)

                async for chunk in stream:
                    if cancel_event.is_set():
                        break
                    is_last = bool(chunk.is_final)
                    if chunk.samples.size == 0 and not is_last:
                        continue
                    if not logged_ttfa and chunk.samples.size > 0:
                        logged_ttfa = True
                        logger.info(
                            "worker_tts_ttfa ttfa_ms=%.1f chars=%d speed=%.2f",
                            (time.perf_counter() - t_req) * 1000.0,
                            len(req.text),
                            logged_speed,
                        )
                    yield pack_tts_stream_frame(chunk.samples, is_last=is_last)
            except asyncio.CancelledError:
                cancel_event.set()
                raise
            finally:
                cancel_event.set()
                if not monitor_task.done():
                    monitor_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await monitor_task

        headers = {
            "X-Sample-Rate": str(sample_rate),
            "X-Model-Id": model_id,
            "Cache-Control": "no-store",
        }
        return StreamingResponse(
            _audio_frame_generator(),
            media_type="application/octet-stream",
            headers=headers,
        )

    return app


def run_worker(
    host: str = DEFAULT_WORKER_HOST,
    port: int = DEFAULT_WORKER_PORT,
    *,
    token: str | None = None,
    preload_models: bool | None = None,
    asr_plugin: str | None = None,
    turn_detector_plugin: str | None = None,
    tts_plugin: str | None = None,
    asr_config: dict[str, Any] | None = None,
    turn_detector_config: dict[str, Any] | None = None,
    tts_config: dict[str, Any] | None = None,
    registry: PluginRegistry | None = None,
    jev_stream_ttl_s: float = DEFAULT_JEV_STREAM_TTL_S,
    jev_max_streams: int = DEFAULT_JEV_MAX_STREAMS,
    max_asr_body_bytes: int | None = None,
    max_jev_body_bytes: int | None = None,
    log_level: str | None = None,
) -> None:
    """Create the LAN speech worker app and serve it with Uvicorn."""
    import uvicorn

    _configure_worker_logging(log_level)
    app = create_worker_app(
        registry=registry,
        asr_plugin=asr_plugin,
        turn_detector_plugin=turn_detector_plugin,
        tts_plugin=tts_plugin,
        asr_config=asr_config,
        turn_detector_config=turn_detector_config,
        tts_config=tts_config,
        preload_models=preload_models,
        token=token,
        jev_stream_ttl_s=jev_stream_ttl_s,
        jev_max_streams=jev_max_streams,
        max_asr_body_bytes=max_asr_body_bytes,
        max_jev_body_bytes=max_jev_body_bytes,
    )
    uvicorn_level = (
        log_level or os.environ.get("DUPLEX_LOG_LEVEL", "info")
    ).strip().lower()
    uvicorn.run(
        app,
        host=host,
        port=int(port),
        log_level=uvicorn_level,
        timeout_keep_alive=65,
    )


__all__ = [
    "DEFAULT_JEV_MAX_STREAMS",
    "DEFAULT_JEV_STREAM_TTL_S",
    "DEFAULT_MAX_ASR_BODY_BYTES",
    "DEFAULT_MAX_JEV_BODY_BYTES",
    "DEFAULT_WORKER_ASR_PLUGIN",
    "DEFAULT_WORKER_HOST",
    "DEFAULT_WORKER_PORT",
    "DEFAULT_WORKER_TTS_PLUGIN",
    "DEFAULT_WORKER_TURN_DETECTOR_PLUGIN",
    "TTSStreamRequest",
    "TTS_FLAG_IS_LAST",
    "TTS_FRAME_HEADER_FMT",
    "TTS_FRAME_HEADER_SIZE",
    "WorkerState",
    "create_worker_app",
    "pack_tts_stream_frame",
    "run_worker",
]


if __name__ == "__main__":
    run_worker(
        host=os.environ.get("DUPLEX_WORKER_HOST", DEFAULT_WORKER_HOST),
        port=int(os.environ.get("DUPLEX_WORKER_PORT", str(DEFAULT_WORKER_PORT))),
    )
