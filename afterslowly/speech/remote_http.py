"""Thin ``remote-http`` adapter plugins for offloading speech models to a LAN worker.

Implements all three remote speech pipeline interfaces with zero ``mlx`` imports:
- :class:`RemoteHttpASRBackend`
- :class:`RemoteHttpTurnDetectorBackend`
- :class:`RemoteHttpTTSBackend`

Speaks the 4-endpoint LAN speech worker protocol (``/v1/health``, ``/v1/asr``,
``/v1/jev/step``, ``/v1/tts/stream``).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
import contextlib
import inspect
import logging
import os
import struct
import threading
import time
from typing import Any
import uuid

import httpx
import numpy as np

from afterslowly.core.audio_utils import (
    ClauseChunker,
    compute_rms,
    float32_to_pcm16_bytes,
    pcm16_bytes_to_float32,
)
from afterslowly.core.interfaces import (
    ASRBackend,
    ASRCapabilities,
    ASRResult,
    CancelEvent,
    JevDecision,
    TTSBackend,
    TTSCapabilities,
    TTSChunk,
    TextStreamInput,
    TurnDetectorBackend,
    clamp_tts_speed,
    is_cancelled,
)
from afterslowly.core.spoken_text_filter import has_speakable_text
from afterslowly.speech.audio_io import resample_pcm

logger = logging.getLogger(__name__)

TTS_FRAME_HEADER_FMT = "<II"
TTS_FRAME_HEADER_SIZE = struct.calcsize(TTS_FRAME_HEADER_FMT)
TTS_FLAG_IS_LAST = 1

DEFAULT_REMOTE_TIMEOUT_S = 15.0


def _has_speakable_text(text: str) -> bool:
    return has_speakable_text(text)


def _resolve_base_url(base_url: str | None) -> str:
    candidate = (
        base_url
        or os.environ.get("DUPLEX_BACKENDS__REMOTE_URL")
        or os.environ.get("DUPLEX_REMOTE_URL")
        or ""
    ).strip().rstrip("/")
    if not candidate:
        raise ValueError(
            "Remote inference worker URL is not configured. "
            "Set backends.remote_url or DUPLEX_BACKENDS__REMOTE_URL "
            "(e.g. 'http://192.168.1.100:8766')."
        )
    return candidate


def _resolve_auth_headers(
    token: str | None = None,
    token_env: str | None = None,
) -> dict[str, str]:
    secret = (token or "").strip()
    if not secret:
        env_name = (
            token_env or os.environ.get("DUPLEX_BACKENDS__REMOTE_TOKEN_ENV") or ""
        ).strip()
        if env_name:
            secret = os.environ.get(env_name, "").strip()
    if not secret:
        return {}
    return {"Authorization": f"Bearer {secret}"}


def _to_float32_mono(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32, copy=False)
    if arr.ndim > 1:
        channel_axis = (
            0
            if (arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1])
            else -1
        )
        arr = arr.mean(axis=channel_axis, dtype=np.float32)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


def _build_limits() -> httpx.Limits:
    return httpx.Limits(
        max_keepalive_connections=8,
        max_connections=16,
        keepalive_expiry=60.0,
    )


class _RemoteHTTPBase:
    """Shared HTTP client lifecycle and auth helpers for remote speech adapters."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout_s: float = DEFAULT_REMOTE_TIMEOUT_S,
        token: str | None = None,
        token_env: str | None = None,
        async_client: httpx.AsyncClient | None = None,
        sync_client: httpx.Client | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._raw_base_url = base_url
        self.timeout_s = max(0.5, float(timeout_s))
        self._token = token
        self._token_env = token_env
        self._injected_async_client = async_client
        self._injected_sync_client = sync_client
        self._async_transport = transport
        self._sync_transport = sync_transport
        self._owned_async_client: httpx.AsyncClient | None = None
        self._owned_sync_client: httpx.Client | None = None
        self._client_lock = threading.Lock()

    @property
    def base_url(self) -> str:
        return _resolve_base_url(self._raw_base_url)

    def _auth_headers(self) -> dict[str, str]:
        return _resolve_auth_headers(self._token, self._token_env)

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._injected_async_client is not None:
            return self._injected_async_client
        if self._owned_async_client is None or self._owned_async_client.is_closed:
            kwargs: dict[str, Any] = {
                "base_url": self.base_url,
                "timeout": httpx.Timeout(
                    self.timeout_s, connect=min(5.0, self.timeout_s)
                ),
                "trust_env": False,
            }
            if self._async_transport is not None:
                kwargs["transport"] = self._async_transport
            else:
                kwargs["limits"] = _build_limits()
            self._owned_async_client = httpx.AsyncClient(**kwargs)
        return self._owned_async_client

    def _get_sync_client(self) -> httpx.Client:
        if self._injected_sync_client is not None:
            return self._injected_sync_client
        with self._client_lock:
            if self._owned_sync_client is None or self._owned_sync_client.is_closed:
                kwargs: dict[str, Any] = {
                    "base_url": self.base_url,
                    "timeout": httpx.Timeout(
                        self.timeout_s, connect=min(5.0, self.timeout_s)
                    ),
                    "trust_env": False,
                }
                if self._sync_transport is not None:
                    kwargs["transport"] = self._sync_transport
                else:
                    kwargs["limits"] = _build_limits()
                self._owned_sync_client = httpx.Client(**kwargs)
            return self._owned_sync_client

    async def aclose(self) -> None:
        if self._owned_async_client is not None and not self._owned_async_client.is_closed:
            await self._owned_async_client.aclose()
            self._owned_async_client = None
        self.close()

    def close(self) -> None:
        with self._client_lock:
            if self._owned_sync_client is not None and not self._owned_sync_client.is_closed:
                self._owned_sync_client.close()
                self._owned_sync_client = None


class RemoteHttpASRBackend(_RemoteHTTPBase, ASRBackend):
    """Stateless remote HTTP ASR adapter backed by ``POST /v1/asr``."""

    model_id: str = "remote-http-asr"
    sample_rate: int = 16000
    supports_streaming: bool = False

    @property
    def capabilities(self) -> ASRCapabilities:
        return ASRCapabilities(
            supports_streaming=self.supports_streaming,
            supports_language_hint=True,
            internal_empty_fallback=False,
        )

    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout_s: float = DEFAULT_REMOTE_TIMEOUT_S,
        token: str | None = None,
        token_env: str | None = None,
        language: str | None = None,
        max_buffer_seconds: float = 30.0,
        silence_rms_floor: float = 1e-6,
        async_client: httpx.AsyncClient | None = None,
        sync_client: httpx.Client | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
    ) -> None:
        _RemoteHTTPBase.__init__(
            self,
            base_url=base_url,
            timeout_s=timeout_s,
            token=token,
            token_env=token_env,
            async_client=async_client,
            sync_client=sync_client,
            transport=transport,
            sync_transport=sync_transport,
        )
        self._default_language = language
        self._max_buffer_seconds = max(5.0, float(max_buffer_seconds))
        self._silence_rms_floor = float(silence_rms_floor)
        self._loaded = False
        self._buffer_lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._buffered_samples = 0

    def _apply_health(self, data: dict[str, Any]) -> None:
        asr_meta = (data.get("models") or {}).get("asr") or {}
        if not asr_meta.get("ready"):
            raise RuntimeError(
                f"Remote worker ASR is not ready at {self.base_url}: "
                f"{asr_meta.get('error') or data}"
            )
        if asr_meta.get("model_id"):
            self.model_id = str(asr_meta["model_id"])
        if asr_meta.get("sample_rate"):
            self.sample_rate = int(asr_meta["sample_rate"])
        self._loaded = True

    def load(self) -> None:
        client = self._get_sync_client()
        resp = client.get("/v1/health", headers=self._auth_headers())
        if resp.status_code != 200:
            raise RuntimeError(
                f"Remote worker health check failed ({resp.status_code}) "
                f"at {self.base_url}: {resp.text}"
            )
        self._apply_health(resp.json())

    async def aload(self) -> None:
        client = self._get_async_client()
        resp = await client.get("/v1/health", headers=self._auth_headers())
        if resp.status_code != 200:
            raise RuntimeError(
                f"Remote worker health check failed ({resp.status_code}) "
                f"at {self.base_url}: {resp.text}"
            )
        self._apply_health(resp.json())

    def reset(self) -> None:
        with self._buffer_lock:
            self._chunks.clear()
            self._buffered_samples = 0

    async def areset(self) -> None:
        self.reset()

    def _prepare_audio(self, pcm_16k: np.ndarray, sample_rate: int) -> np.ndarray:
        arr = _to_float32_mono(pcm_16k)
        if arr.size > 0 and sample_rate != self.sample_rate:
            arr = resample_pcm(arr, sample_rate, self.sample_rate)
        return arr

    def _append_and_snapshot(self, pcm_16k: np.ndarray, sample_rate: int) -> np.ndarray:
        arr = self._prepare_audio(pcm_16k, sample_rate)
        max_samples = int(self._max_buffer_seconds * self.sample_rate)
        with self._buffer_lock:
            if arr.size > 0:
                self._chunks.append(arr)
                self._buffered_samples += int(arr.size)
                while self._buffered_samples > max_samples and len(self._chunks) > 1:
                    dropped = self._chunks.pop(0)
                    self._buffered_samples -= int(dropped.size)
            if not self._chunks:
                return np.empty(0, dtype=np.float32)
            if len(self._chunks) == 1:
                return self._chunks[0]
            return np.concatenate(self._chunks)

    def _build_params(self, *, is_final: bool, language: str | None) -> dict[str, Any]:
        params: dict[str, Any] = {
            "sample_rate": self.sample_rate,
            "is_final": "1" if is_final else "0",
        }
        lang = language if language is not None else self._default_language
        if lang:
            params["language"] = lang
        return params

    def transcribe(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> ASRResult:
        arr = self._prepare_audio(pcm_16k, sample_rate)
        if arr.size == 0 or compute_rms(arr) < self._silence_rms_floor:
            return ASRResult(text="", is_final=True, language=None, latency_ms=0.0)
        return self._post_asr_sync(arr, is_final=True, language=language)

    def transcribe_chunk(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        is_final: bool = False,
        language: str | None = None,
    ) -> ASRResult:
        audio = self._append_and_snapshot(pcm_16k, sample_rate)
        if audio.size == 0 or compute_rms(audio) < self._silence_rms_floor:
            return ASRResult(
                text="", is_final=bool(is_final), language=None, latency_ms=0.0
            )
        return self._post_asr_sync(audio, is_final=is_final, language=language)

    def _post_asr_sync(
        self,
        audio: np.ndarray,
        *,
        is_final: bool,
        language: str | None,
    ) -> ASRResult:
        t0 = time.perf_counter()
        headers = {
            "Content-Type": "application/octet-stream",
            **self._auth_headers(),
        }
        resp = self._get_sync_client().post(
            "/v1/asr",
            params=self._build_params(is_final=is_final, language=language),
            content=float32_to_pcm16_bytes(audio),
            headers=headers,
        )
        resp.raise_for_status()
        data = resp.json()
        return ASRResult(
            text=str(data.get("text") or "").strip(),
            is_final=bool(data.get("is_final", is_final)),
            language=data.get("language"),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def atranscribe(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> ASRResult:
        arr = self._prepare_audio(pcm_16k, sample_rate)
        if arr.size == 0 or compute_rms(arr) < self._silence_rms_floor:
            return ASRResult(text="", is_final=True, language=None, latency_ms=0.0)
        return await self._post_asr_async(arr, is_final=True, language=language)

    async def atranscribe_chunk(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        is_final: bool = False,
        language: str | None = None,
    ) -> ASRResult:
        audio = self._append_and_snapshot(pcm_16k, sample_rate)
        if audio.size == 0 or compute_rms(audio) < self._silence_rms_floor:
            return ASRResult(
                text="", is_final=bool(is_final), language=None, latency_ms=0.0
            )
        return await self._post_asr_async(audio, is_final=is_final, language=language)

    async def _post_asr_async(
        self,
        audio: np.ndarray,
        *,
        is_final: bool,
        language: str | None,
    ) -> ASRResult:
        t0 = time.perf_counter()
        headers = {
            "Content-Type": "application/octet-stream",
            **self._auth_headers(),
        }
        resp = await self._get_async_client().post(
            "/v1/asr",
            params=self._build_params(is_final=is_final, language=language),
            content=float32_to_pcm16_bytes(audio),
            headers=headers,
        )
        resp.raise_for_status()
        data = resp.json()
        return ASRResult(
            text=str(data.get("text") or "").strip(),
            is_final=bool(data.get("is_final", is_final)),
            language=data.get("language"),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class RemoteHttpTurnDetectorBackend(_RemoteHTTPBase, TurnDetectorBackend):
    """Remote HTTP turn-detector adapter backed by ``POST /v1/jev/step``.

    Applies a local idle RMS pre-gate so silence sends zero HTTP requests, and
    piggybacks ``reset=1`` onto the next active step for 0 ms resets.
    """

    model_id: str = "remote-http-jev"
    sample_rate: int = 16000
    step_ms: int = 160

    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout_s: float = DEFAULT_REMOTE_TIMEOUT_S,
        token: str | None = None,
        token_env: str | None = None,
        stream_id: str | None = None,
        rms_gate: float = 0.004,
        vad_speech_threshold: float = 0.45,
        async_client: httpx.AsyncClient | None = None,
        sync_client: httpx.Client | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
    ) -> None:
        _RemoteHTTPBase.__init__(
            self,
            base_url=base_url,
            timeout_s=timeout_s,
            token=token,
            token_env=token_env,
            async_client=async_client,
            sync_client=sync_client,
            transport=transport,
            sync_transport=sync_transport,
        )
        self.stream_id = (stream_id or "").strip() or f"stream-{uuid.uuid4().hex[:8]}"
        self.rms_gate = float(rms_gate)
        self.vad_speech_threshold = float(vad_speech_threshold)
        self._loaded = False
        self._state_lock = threading.Lock()
        self._pending_reset = False
        self._saw_speech_in_mode = False
        self._barge_silent_tail = 0
        self._last_assistant_speaking: bool | None = None

    def _apply_health(self, data: dict[str, Any]) -> None:
        models = data.get("models") or {}
        jev_meta = models.get("jev") or models.get("turn_detector") or {}
        if not jev_meta.get("ready"):
            raise RuntimeError(
                f"Remote worker Jev is not ready at {self.base_url}: "
                f"{jev_meta.get('error') or data}"
            )
        if jev_meta.get("model_id"):
            self.model_id = str(jev_meta["model_id"])
        if jev_meta.get("sample_rate"):
            self.sample_rate = int(jev_meta["sample_rate"])
        if jev_meta.get("step_ms"):
            self.step_ms = int(jev_meta["step_ms"])
        self._loaded = True

    def load(self) -> None:
        resp = self._get_sync_client().get("/v1/health", headers=self._auth_headers())
        if resp.status_code != 200:
            raise RuntimeError(
                f"Remote worker health check failed ({resp.status_code}) "
                f"at {self.base_url}: {resp.text}"
            )
        self._apply_health(resp.json())

    async def aload(self) -> None:
        resp = await self._get_async_client().get(
            "/v1/health", headers=self._auth_headers()
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Remote worker health check failed ({resp.status_code}) "
                f"at {self.base_url}: {resp.text}"
            )
        self._apply_health(resp.json())

    def reset(self) -> None:
        with self._state_lock:
            self._pending_reset = True
            self._saw_speech_in_mode = False
            self._barge_silent_tail = 0
            self._last_assistant_speaking = None

    async def areset(self) -> None:
        self.reset()

    def _prepare_step(
        self,
        pcm_16k_chunk: np.ndarray,
        assistant_speaking: bool,
    ) -> tuple[np.ndarray | None, bool, JevDecision | None]:
        arr = _to_float32_mono(pcm_16k_chunk)
        rms = compute_rms(arr)
        with self._state_lock:
            if (
                self._last_assistant_speaking is not None
                and self._last_assistant_speaking != assistant_speaking
            ):
                self._saw_speech_in_mode = False
                self._barge_silent_tail = 0
            self._last_assistant_speaking = assistant_speaking

            if arr.size == 0 or (not self._saw_speech_in_mode and rms < self.rms_gate):
                return (
                    None,
                    False,
                    JevDecision(
                        turn_complete_prob=0.0,
                        barge_in_prob=0.0,
                        speech_prob=0.0,
                        is_backchannel=False,
                        raw_scores={"rms": rms, "gated": 1.0},
                        latency_ms=0.0,
                    ),
                )
            should_reset = self._pending_reset
            self._pending_reset = False
            return arr, should_reset, None

    def _record_decision(
        self,
        decision: JevDecision,
        *,
        assistant_speaking: bool,
    ) -> None:
        with self._state_lock:
            if decision.speech_prob >= self.vad_speech_threshold:
                self._saw_speech_in_mode = True
                self._barge_silent_tail = 0
            elif assistant_speaking and self._saw_speech_in_mode:
                self._barge_silent_tail += 1
                if self._barge_silent_tail >= 3:
                    self._saw_speech_in_mode = False
                    self._barge_silent_tail = 0

    @staticmethod
    def _parse_decision(data: dict[str, Any], latency_ms: float) -> JevDecision:
        return JevDecision(
            turn_complete_prob=float(data.get("turn_complete_prob", 0.0)),
            barge_in_prob=float(data.get("barge_in_prob", 0.0)),
            speech_prob=float(data.get("speech_prob", 0.0)),
            is_backchannel=bool(data.get("is_backchannel", False)),
            raw_scores={
                str(k): float(v) for k, v in (data.get("raw_scores") or {}).items()
            },
            latency_ms=latency_ms,
        )

    def _build_params(self, *, assistant_speaking: bool, reset: bool) -> dict[str, Any]:
        return {
            "assistant_speaking": "1" if assistant_speaking else "0",
            "reset": "1" if reset else "0",
            "stream_id": self.stream_id,
            "sample_rate": self.sample_rate,
        }

    def step(
        self,
        pcm_16k_chunk: np.ndarray,
        assistant_speaking: bool = False,
    ) -> JevDecision:
        arr, should_reset, gated = self._prepare_step(pcm_16k_chunk, assistant_speaking)
        if gated is not None or arr is None:
            return gated  # type: ignore[return-value]

        t0 = time.perf_counter()
        headers = {
            "Content-Type": "application/octet-stream",
            **self._auth_headers(),
        }
        try:
            resp = self._get_sync_client().post(
                "/v1/jev/step",
                params=self._build_params(
                    assistant_speaking=assistant_speaking, reset=should_reset
                ),
                content=float32_to_pcm16_bytes(arr),
                headers=headers,
            )
            resp.raise_for_status()
        except Exception:
            if should_reset:
                with self._state_lock:
                    self._pending_reset = True
            raise

        decision = self._parse_decision(resp.json(), (time.perf_counter() - t0) * 1000.0)
        self._record_decision(decision, assistant_speaking=assistant_speaking)
        return decision

    async def astep(
        self,
        pcm_16k_chunk: np.ndarray,
        assistant_speaking: bool = False,
    ) -> JevDecision:
        arr, should_reset, gated = self._prepare_step(pcm_16k_chunk, assistant_speaking)
        if gated is not None or arr is None:
            return gated  # type: ignore[return-value]

        t0 = time.perf_counter()
        headers = {
            "Content-Type": "application/octet-stream",
            **self._auth_headers(),
        }
        try:
            resp = await self._get_async_client().post(
                "/v1/jev/step",
                params=self._build_params(
                    assistant_speaking=assistant_speaking, reset=should_reset
                ),
                content=float32_to_pcm16_bytes(arr),
                headers=headers,
            )
            resp.raise_for_status()
        except Exception:
            if should_reset:
                with self._state_lock:
                    self._pending_reset = True
            raise

        decision = self._parse_decision(resp.json(), (time.perf_counter() - t0) * 1000.0)
        self._record_decision(decision, assistant_speaking=assistant_speaking)
        return decision


async def _anext_with_cancel(
    byte_iter: AsyncIterator[bytes],
    cancel_event: CancelEvent | None,
) -> tuple[bool, bytes | None]:
    """Read next bytes chunk from ``byte_iter``, aborting immediately on ``cancel_event``.

    Returns ``(cancelled, chunk_or_none_on_eof)``.
    """
    if is_cancelled(cancel_event):
        return True, None

    if cancel_event is None:
        try:
            return False, await byte_iter.__anext__()
        except StopAsyncIteration:
            return False, None

    next_task: asyncio.Task[bytes] = asyncio.create_task(byte_iter.__anext__())
    if isinstance(cancel_event, asyncio.Event):
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, pending = await asyncio.wait(
                {next_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
                with contextlib.suppress(
                    asyncio.CancelledError, StopAsyncIteration, Exception
                ):
                    await p
            if cancel_event.is_set():
                if next_task in done:
                    with contextlib.suppress(
                        asyncio.CancelledError, StopAsyncIteration, Exception
                    ):
                        next_task.result()
                return True, None
            try:
                return False, next_task.result()
            except StopAsyncIteration:
                return False, None
        except asyncio.CancelledError:
            for t in (next_task, cancel_task):
                if not t.done():
                    t.cancel()
                    with contextlib.suppress(
                        asyncio.CancelledError, StopAsyncIteration, Exception
                    ):
                        await t
            raise
    else:
        # threading.Event: poll with brief timeout so cancellation aborts within <=20ms
        try:
            while not next_task.done():
                if cancel_event.is_set():
                    next_task.cancel()
                    with contextlib.suppress(
                        asyncio.CancelledError, StopAsyncIteration, Exception
                    ):
                        await next_task
                    return True, None
                await asyncio.wait({next_task}, timeout=0.02)
            if cancel_event.is_set():
                with contextlib.suppress(
                    asyncio.CancelledError, StopAsyncIteration, Exception
                ):
                    next_task.result()
                return True, None
            try:
                return False, next_task.result()
            except StopAsyncIteration:
                return False, None
        except asyncio.CancelledError:
            if not next_task.done():
                next_task.cancel()
                with contextlib.suppress(
                    asyncio.CancelledError, StopAsyncIteration, Exception
                ):
                    await next_task
            raise


class RemoteHttpTTSBackend(_RemoteHTTPBase, TTSBackend):
    """Streaming remote HTTP TTS adapter backed by chunked binary ``POST /v1/tts/stream``."""

    model_id: str = "remote-http-tts"
    sample_rate: int = 24000

    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout_s: float = DEFAULT_REMOTE_TIMEOUT_S,
        token: str | None = None,
        token_env: str | None = None,
        voice: str | None = None,
        language: str | None = None,
        speed: float | None = None,
        async_client: httpx.AsyncClient | None = None,
        sync_client: httpx.Client | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
    ) -> None:
        _RemoteHTTPBase.__init__(
            self,
            base_url=base_url,
            timeout_s=timeout_s,
            token=token,
            token_env=token_env,
            async_client=async_client,
            sync_client=sync_client,
            transport=transport,
            sync_transport=sync_transport,
        )
        self.default_voice = voice or os.environ.get("DUPLEX_TTS_VOICE")
        self.default_language = language or os.environ.get("DUPLEX_TTS_LANGUAGE")
        self._default_speed = clamp_tts_speed(speed) if speed is not None else 1.0
        self._supported_voices: list[str] = []
        self._loaded = False

    @property
    def supported_voices(self) -> list[str]:
        return list(self._supported_voices)

    @property
    def default_speed(self) -> float:
        return self._default_speed

    @default_speed.setter
    def default_speed(self, value: float) -> None:
        self._default_speed = clamp_tts_speed(value)

    def set_default_speed(self, speed: float) -> float:
        self._default_speed = clamp_tts_speed(speed)
        return self._default_speed

    @property
    def capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(
            supports_streaming_input=True,
            supports_speed=True,
            supported_voices=tuple(self._supported_voices),
            sample_rate=self.sample_rate,
        )

    def _apply_health(self, data: dict[str, Any]) -> None:
        tts_meta = (data.get("models") or {}).get("tts") or {}
        if not tts_meta.get("ready"):
            raise RuntimeError(
                f"Remote worker TTS is not ready at {self.base_url}: "
                f"{tts_meta.get('error') or data}"
            )
        if tts_meta.get("model_id"):
            self.model_id = str(tts_meta["model_id"])
        if tts_meta.get("sample_rate"):
            self.sample_rate = int(tts_meta["sample_rate"])
        voices = tts_meta.get("supported_voices") or []
        self._supported_voices = [str(v) for v in voices]
        self._loaded = True

    def load(self) -> None:
        resp = self._get_sync_client().get("/v1/health", headers=self._auth_headers())
        if resp.status_code != 200:
            raise RuntimeError(
                f"Remote worker health check failed ({resp.status_code}) "
                f"at {self.base_url}: {resp.text}"
            )
        self._apply_health(resp.json())

    async def aload(self) -> None:
        resp = await self._get_async_client().get(
            "/v1/health", headers=self._auth_headers()
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Remote worker health check failed ({resp.status_code}) "
                f"at {self.base_url}: {resp.text}"
            )
        self._apply_health(resp.json())

    def reset(self) -> None:
        return None

    async def synthesize_stream(
        self,
        text_input: TextStreamInput,
        cancel_event: CancelEvent | None = None,
        *,
        voice: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        speed: float | Callable[[], float] | None = None,
    ) -> AsyncIterator[TTSChunk]:
        if not self._loaded:
            raise RuntimeError(
                "RemoteHttpTTSBackend is not loaded. Call load()/aload() before synthesize_stream()."
            )
        if is_cancelled(cancel_event):
            return

        def resolve_current_speed() -> float:
            if callable(speed):
                return clamp_tts_speed(speed())
            if speed is not None:
                return clamp_tts_speed(speed)
            return self._default_speed

        clause_queue: asyncio.Queue[tuple[str, float] | BaseException | None] = (
            asyncio.Queue()
        )
        input_done = asyncio.Event()
        clauses_enqueued = 0
        clauses_started = 0

        async def _feed_clauses() -> None:
            nonlocal clauses_enqueued
            chunker = ClauseChunker(
                first_clause_min_chars=6,
                clause_min_chars=12,
                clause_max_chars=75,
                clean_markdown=False,
            )

            def _emit_clause(clause: str) -> None:
                nonlocal clauses_enqueued
                cleaned = clause.strip()
                if _has_speakable_text(cleaned):
                    clauses_enqueued += 1
                    clause_queue.put_nowait((cleaned, time.perf_counter()))

            pre_chunked = bool(getattr(text_input, "pre_chunked", False))

            def _push_stream_delta(delta: str) -> None:
                if pre_chunked:
                    cleaned = delta.strip()
                    if not cleaned:
                        return
                    if len(cleaned) <= 90:
                        _emit_clause(cleaned)
                    else:
                        for c in chunker.push(cleaned):
                            _emit_clause(c)
                        for c in chunker.flush():
                            _emit_clause(c)
                    return

                if (
                    chunker._buffer
                    and chunker._buffer[-1].isascii()
                    and chunker._buffer[-1].isalnum()
                    and delta[0].isascii()
                    and delta[0].isalnum()
                    and " " in delta.strip()
                ):
                    delta = " " + delta

                emitted = chunker.push(delta)
                if emitted:
                    for c in emitted:
                        _emit_clause(c)
                elif len(delta.strip()) >= 36:
                    for c in chunker.flush():
                        _emit_clause(c)

            try:
                if isinstance(text_input, str):
                    if not is_cancelled(cancel_event):
                        for c in chunker.push(text_input):
                            _emit_clause(c)
                        for c in chunker.flush():
                            _emit_clause(c)
                elif inspect.isasyncgen(text_input) or hasattr(text_input, "__aiter__"):
                    async for delta in text_input:  # type: ignore[union-attr]
                        if is_cancelled(cancel_event):
                            break
                        if not delta:
                            continue
                        _push_stream_delta(delta)
                    if not is_cancelled(cancel_event):
                        for c in chunker.flush():
                            _emit_clause(c)
                else:
                    for delta in text_input:  # type: ignore[union-attr]
                        if is_cancelled(cancel_event):
                            break
                        if not delta:
                            continue
                        _push_stream_delta(delta)
                    if not is_cancelled(cancel_event):
                        for c in chunker.flush():
                            _emit_clause(c)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                clause_queue.put_nowait(exc)
            finally:
                input_done.set()
                clause_queue.put_nowait(None)

        feeder_task = asyncio.create_task(_feed_clauses())
        client = self._get_async_client()
        yielded_any = False
        yielded_final = False

        async def _next_clause() -> tuple[str, float] | BaseException | None:
            if is_cancelled(cancel_event):
                return None
            if cancel_event is None:
                return await clause_queue.get()
            get_task: asyncio.Task[Any] = asyncio.create_task(clause_queue.get())
            cancel_task: asyncio.Task[bool] | None = None
            try:
                if isinstance(cancel_event, asyncio.Event):
                    cancel_task = asyncio.create_task(cancel_event.wait())
                    done, _pending = await asyncio.wait(
                        {get_task, cancel_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if cancel_task in done or cancel_event.is_set():
                        if get_task in done:
                            with contextlib.suppress(asyncio.CancelledError, Exception):
                                get_task.result()
                        return None
                    return get_task.result()
                while not get_task.done():
                    if cancel_event.is_set():
                        return None
                    await asyncio.wait({get_task}, timeout=0.02)
                if cancel_event.is_set():
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        get_task.result()
                    return None
                return get_task.result()
            finally:
                pending_tasks = [
                    task
                    for task in (get_task, cancel_task)
                    if task is not None and not task.done()
                ]
                for task in pending_tasks:
                    task.cancel()
                for task in pending_tasks:
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task

        try:
            while not is_cancelled(cancel_event):
                item = await _next_clause()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item

                clause_text, clause_ts = item
                clauses_started += 1
                current_clause_idx = clauses_started

                payload: dict[str, Any] = {
                    "text": clause_text,
                    "voice": voice if voice is not None else self.default_voice,
                    "language": (
                        language if language is not None else self.default_language
                    ),
                    "speed": resolve_current_speed(),
                }
                if instruct is not None:
                    payload["instruct"] = instruct
                headers = {
                    "Content-Type": "application/json",
                    **self._auth_headers(),
                }

                first_chunk_of_clause = True
                chunk_ts = clause_ts
                buf = bytearray()

                async with client.stream(
                    "POST",
                    "/v1/tts/stream",
                    json=payload,
                    headers=headers,
                ) as response:
                    if response.status_code != 200:
                        body_text = (await response.aread()).decode(
                            "utf-8", errors="replace"
                        )
                        raise RuntimeError(
                            f"Remote TTS stream failed ({response.status_code}): {body_text}"
                        )
                    resp_sr = int(
                        response.headers.get("x-sample-rate", self.sample_rate)
                    )
                    self.sample_rate = resp_sr
                    byte_iter = response.aiter_bytes()

                    while not is_cancelled(cancel_event):
                        cancelled, raw_bytes = await _anext_with_cancel(
                            byte_iter, cancel_event
                        )
                        if cancelled or raw_bytes is None:
                            break
                        if not raw_bytes:
                            continue
                        buf.extend(raw_bytes)

                        while len(buf) >= TTS_FRAME_HEADER_SIZE:
                            flags, num_bytes = struct.unpack_from(
                                TTS_FRAME_HEADER_FMT, buf, 0
                            )
                            frame_len = TTS_FRAME_HEADER_SIZE + num_bytes
                            if len(buf) < frame_len:
                                break
                            pcm_bytes = bytes(buf[TTS_FRAME_HEADER_SIZE:frame_len])
                            del buf[:frame_len]

                            if is_cancelled(cancel_event):
                                break

                            is_clause_last = bool(flags & TTS_FLAG_IS_LAST)
                            samples = pcm16_bytes_to_float32(pcm_bytes)
                            no_more_clauses = input_done.is_set() and (
                                clauses_started == clauses_enqueued
                            )
                            is_stream_final = bool(is_clause_last and no_more_clauses)
                            if samples.size == 0 and not is_stream_final:
                                continue

                            now = time.perf_counter()
                            was_first = first_chunk_of_clause
                            latency_ms = (
                                (now - clause_ts) * 1000.0
                                if was_first
                                else (now - chunk_ts) * 1000.0
                            )
                            first_chunk_of_clause = False
                            chunk_ts = now
                            yielded_any = True
                            if is_stream_final:
                                yielded_final = True

                            yield TTSChunk(
                                samples=samples,
                                sample_rate=resp_sr,
                                is_final=is_stream_final,
                                latency_ms=latency_ms,
                                text_segment=clause_text,
                                clause_index=current_clause_idx,
                                is_clause_start=was_first,
                                is_clause_end=is_clause_last,
                            )

                    if is_cancelled(cancel_event):
                        break

            if not is_cancelled(cancel_event) and yielded_any and not yielded_final:
                yield TTSChunk(
                    samples=np.empty(0, dtype=np.float32),
                    sample_rate=self.sample_rate,
                    is_final=True,
                    latency_ms=0.0,
                )
        finally:
            if not feeder_task.done():
                feeder_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await feeder_task


# Backward-compatible casing aliases
RemoteHTTPASRBackend = RemoteHttpASRBackend
RemoteHTTPJevBackend = RemoteHttpTurnDetectorBackend
RemoteHTTPTTSBackend = RemoteHttpTTSBackend

__all__ = [
    "DEFAULT_REMOTE_TIMEOUT_S",
    "RemoteHTTPASRBackend",
    "RemoteHTTPJevBackend",
    "RemoteHTTPTTSBackend",
    "RemoteHttpASRBackend",
    "RemoteHttpTTSBackend",
    "RemoteHttpTurnDetectorBackend",
    "TTS_FLAG_IS_LAST",
    "TTS_FRAME_HEADER_FMT",
    "TTS_FRAME_HEADER_SIZE",
]
