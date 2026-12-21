"""Full-duplex 160ms voice state machine orchestrating Jev, ASR, DialogueAgent, and TTS.

States::

    IDLE -> LISTENING -> THINKING -> SPEAKING -> IDLE
                             |           |
                             +-----+-----+
                                   v
                              INTERRUPTED -> LISTENING

Domain-layer boundaries:
- Pure async Python + ``numpy`` + ``afterslowly.core`` (zero HTTP/WS/wire packing).
- Emits structured v1-aligned dict events via ``on_event`` and structured PCM
  tuples ``(turn_id, seq, sample_rate, samples)`` via ``on_audio``.
- Always assumes the dialogue agent is wrapped in :class:`VoiceAgentMiddleware`
  (single-pass spoken-text filtering and ``[SILENT]`` handling).
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
import contextlib
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, TypeAlias
import uuid

import numpy as np

from afterslowly.core.audio_utils import (
    ClauseChunker,
    FrameChunker,
    PreChunkedTextStream,
    compute_dbfs,
    compute_rms,
)
from afterslowly.core.config import AppConfig, DuplexThresholds
from afterslowly.core.interfaces import (
    ASRBackend,
    ASRResult,
    AgentChunk,
    DialogueAgent,
    DuplexState,
    JevBackend,
    JevDecision,
    ProactiveReport,
    TTSBackend,
    TaskUpdate,
    clamp_tts_speed,
)
from afterslowly.core.spoken_text_filter import clean_spoken_text, is_silent_token

if TYPE_CHECKING:
    from afterslowly.runtime.task_hub import TaskHub

logger = logging.getLogger(__name__)

EventCallback: TypeAlias = Callable[[dict[str, Any]], Awaitable[None]]
AudioCallback: TypeAlias = Callable[[int, int, int, np.ndarray], Awaitable[None]]


@dataclass(slots=True)
class LatencyMetrics:
    """Rolling snapshot of per-stage latencies in milliseconds."""

    jev_ms: float = 0.0
    asr_partial_ms: float = 0.0
    asr_final_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    tts_ttfa_ms: float = 0.0
    e2e_turn_to_audio_ms: float = 0.0
    barge_in_stop_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "jev_ms": round(self.jev_ms, 1),
            "asr_partial_ms": round(self.asr_partial_ms, 1),
            "asr_final_ms": round(self.asr_final_ms, 1),
            "llm_ttft_ms": round(self.llm_ttft_ms, 1),
            "tts_ttfa_ms": round(self.tts_ttfa_ms, 1),
            "e2e_turn_to_audio_ms": round(self.e2e_turn_to_audio_ms, 1),
            "barge_in_stop_ms": round(self.barge_in_stop_ms, 1),
        }


@dataclass(slots=True)
class SessionTurnSnapshot:
    """Tracks spoken/generated text for the active assistant turn."""

    turn_id: int
    user_text: str = ""
    generated_text: str = ""
    spoken_segments: list[str] = field(default_factory=list)
    spoken_audio_segments: list[list[Any]] = field(default_factory=list)
    tts_started_at: float | None = None
    total_audio_ms: float = 0.0
    is_proactive: bool = False
    report_id: str | None = None

    def record_audio_chunk(
        self,
        clause_id: int,
        text_segment: str | None,
        duration_ms: float,
    ) -> None:
        """Record actual emitted TTS audio duration for ``clause_id`` in playback order."""
        if duration_ms <= 0.0:
            return
        seg_text = (text_segment or "").strip()
        if not seg_text and 1 <= clause_id <= len(self.spoken_segments):
            seg_text = (self.spoken_segments[clause_id - 1] or "").strip()
        if self.spoken_audio_segments and self.spoken_audio_segments[-1][0] == clause_id:
            if seg_text and not self.spoken_audio_segments[-1][1]:
                self.spoken_audio_segments[-1][1] = seg_text
            self.spoken_audio_segments[-1][2] += duration_ms
        else:
            self.spoken_audio_segments.append([clause_id, seg_text, duration_ms])

    @property
    def spoken_text(self) -> str:
        """Estimate only the portion of assistant text actually played aloud so far."""
        if self.tts_started_at is None or self.total_audio_ms <= 0.0:
            return ""
        elapsed_ms = max(0.0, (time.perf_counter() - self.tts_started_at) * 1000.0)
        if self.spoken_audio_segments:
            played: list[str] = []
            cursor_ms = 0.0
            for idx, (_cid, text, dur_ms) in enumerate(self.spoken_audio_segments):
                if idx == 0 or cursor_ms <= elapsed_ms:
                    if text:
                        played.append(text)
                else:
                    break
                cursor_ms += dur_ms
            return " ".join(played).strip()
        if self.spoken_segments:
            return (self.spoken_segments[0] or "").strip()
        return ""


class DuplexEngine:
    """Session-scoped full-duplex 160ms voice engine."""

    def __init__(
        self,
        *,
        asr: ASRBackend,
        jev: JevBackend,
        tts: TTSBackend,
        agent: DialogueAgent,
        config: AppConfig,
        on_event: EventCallback,
        on_audio: AudioCallback,
        session_id: str | None = None,
        task_hub: TaskHub | None = None,
        sessions_dir: Path | str | None = None,
        debug: bool = False,
        asr_lock: asyncio.Lock | None = None,
        jev_lock: asyncio.Lock | None = None,
        tts_lock: asyncio.Lock | None = None,
        agent_lock: asyncio.Lock | None = None,
    ) -> None:
        self.asr = asr
        self.jev = jev
        self.tts = tts
        self.agent = agent
        self.config = config
        self.thresholds: DuplexThresholds = config.thresholds.model_copy(deep=True)
        self.tts_speed: float = clamp_tts_speed(config.tts_speed)
        self.on_event = on_event
        self.on_audio = on_audio
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.task_hub = task_hub
        self.debug: bool = bool(debug)

        self._sessions_dir: Path | None = Path(sessions_dir) if sessions_dir is not None else None
        self._dialogue_file: Path | None = (
            self._sessions_dir / "dialogue.jsonl" if self._sessions_dir is not None else None
        )

        step_ms = getattr(jev, "step_ms", None) or config.jev_step_ms
        self.step_ms: int = int(step_ms)
        self.sample_rate: int = int(config.input_sample_rate)
        self.step_samples: int = int(self.sample_rate * self.step_ms / 1000)

        self._state: DuplexState = DuplexState.IDLE
        self._turn_id: int = 0
        self._running: bool = False
        self._restart_draining: bool = False

        # Audio framing & ingestion queue
        self._chunker = FrameChunker(self.step_samples)
        self._frame_queue: asyncio.Queue[np.ndarray | None] = asyncio.Queue(maxsize=256)
        self._audio_loop_task: asyncio.Task[None] | None = None

        # Pre-speech / pre-barge-in ring buffer
        pre_frames = max(1, int(round(config.pre_speech_buffer_ms / self.step_ms)))
        self._pre_buffer: deque[np.ndarray] = deque(maxlen=pre_frames)

        # Listening-turn buffers & counters (durations tracked in audio-stream ms)
        self._utterance_chunks: list[np.ndarray] = []
        self._utterance_samples: int = 0
        self._utterance_speech_ms: float = 0.0
        self._silence_ms_since_speech: float = 0.0
        self._consecutive_turn_complete_steps: int = 0
        self._listening_epoch: int = 0
        self._asr_partial_accum_ms: float = 0.0
        self._asr_partial_task: asyncio.Task[None] | None = None

        # Streaming ASR cursor state (STRICTLY protected by self._asr_lock)
        self._asr_stream_epoch: int = -1
        self._asr_fed_samples: int = 0

        # Speaking / barge-in counters & interrupting-speech capture buffer
        self._speaking_audio_ms: float = 0.0
        self._consecutive_barge_in_steps: int = 0
        self._barge_candidate_chunks: list[np.ndarray] = []
        self._barge_candidate_silence_ms: float = 0.0

        # Active response pipeline & backend locks
        self._active_cancel_event: asyncio.Event | None = None
        self._response_task: asyncio.Task[None] | None = None
        self._dying_tasks: set[asyncio.Task[Any]] = set()
        self._playback_wait_task: asyncio.Task[None] | None = None
        self._active_turn: SessionTurnSnapshot | None = None
        self._asr_lock = asr_lock or asyncio.Lock()
        self._jev_lock = jev_lock or asyncio.Lock()
        self._tts_lock = tts_lock or asyncio.Lock()
        self._agent_lock = agent_lock or asyncio.Lock()

        # Unsent-utterance coalescing queue (bounded latest-N + TTL, never rejects)
        self._pending_unsent_texts: list[str] = []
        self._pending_unsent_ids: list[int] = []
        self._pending_unsent_timestamps: list[float] = []
        self._pending_unsent_seq: int = 0
        self._pending_unsent_max_items: int = 3
        self._pending_unsent_ttl_s: float = 30.0
        self._last_cancel_reason: str | None = None

        # Proactive report & agent task-update scheduling
        self._proactive_queue: asyncio.Queue[ProactiveReport] = asyncio.Queue()
        self._proactive_ttl_s: float = float(config.proactive_buffer_ttl_seconds)
        self._proactive_seen_ids: set[str] = set()
        self._proactive_generation: int = 0
        self._proactive_dispatcher_task: asyncio.Task[None] | None = None
        self._proactive_source_tasks: list[asyncio.Task[None]] = []
        self._agent_task_updates_task: asyncio.Task[None] | None = None
        self._active_agent_task_ids: set[str] = set()
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._non_idle_event = asyncio.Event()

        now_mono = time.monotonic()
        self.connected_at: float = now_mono
        self.last_activity_ts: float = now_mono
        self.last_audio_ingest_ts: float = 0.0
        self.metrics = LatencyMetrics()

        # Audio-loop error throttling (prevent 6/sec toast floods when LAN worker drops)
        self._audio_error_throttle_s: float = 5.0
        self._last_audio_error_key: str | None = None
        self._last_audio_error_ts: float = 0.0

    @property
    def state(self) -> DuplexState:
        return self._state

    @property
    def turn_id(self) -> int:
        return self._turn_id

    @property
    def pending_unsent_texts(self) -> list[str]:
        self._prune_unsent_texts()
        return list(self._pending_unsent_texts)

    @property
    def active_agent_task_ids(self) -> frozenset[str]:
        return frozenset(self._active_agent_task_ids)

    @property
    def is_turn_active(self) -> bool:
        """Return True while a response, tool call, or TTS playback tail is still in progress."""
        if self._state in (
            DuplexState.THINKING,
            DuplexState.SPEAKING,
            DuplexState.INTERRUPTED,
        ):
            return True
        if self._response_task is not None and not self._response_task.done():
            return True
        if self._playback_wait_task is not None and not self._playback_wait_task.done():
            return True
        return False

    @property
    def restart_draining(self) -> bool:
        return self._restart_draining

    def begin_restart_drain(self) -> None:
        """Stop accepting new turns while letting any in-flight response & TTS playback finish."""
        self._restart_draining = True
        self._drain_proactive_queue()

    # ------------------------------------------------------------------
    # Lifecycle & control API
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start background audio, proactive, and task-hub loops."""
        if self._running:
            return
        self._running = True
        self._restart_draining = False
        self._active_agent_task_ids.clear()
        self._reset_local_buffers()

        try:
            async with self._jev_lock:
                await self.jev.areset()
        except Exception:
            logger.exception("Error resetting TurnDetectorBackend on session start")
        try:
            async with self._asr_lock:
                try:
                    await self.asr.areset()
                finally:
                    self._asr_stream_epoch = -1
                    self._asr_fed_samples = 0
        except Exception:
            logger.exception("Error resetting ASRBackend on session start")

        self._audio_loop_task = asyncio.create_task(
            self._audio_loop(), name=f"duplex-audio-{self.session_id}"
        )
        self._proactive_dispatcher_task = asyncio.create_task(
            self._proactive_dispatcher_loop(), name=f"duplex-proactive-{self.session_id}"
        )

        if self.task_hub is not None:
            self.task_hub.add_listener(self._on_task_update)
            self._proactive_source_tasks.append(
                asyncio.create_task(
                    self._consume_proactive_source(self.task_hub.proactive_reports()),
                    name=f"duplex-taskhub-proactive-{self.session_id}",
                )
            )

        agent_proactive = self.agent.proactive_reports()
        if agent_proactive is not None:
            self._proactive_source_tasks.append(
                asyncio.create_task(
                    self._consume_proactive_source(agent_proactive),
                    name=f"duplex-agent-proactive-{self.session_id}",
                )
            )

        agent_task_updates = self.agent.task_updates()
        if agent_task_updates is not None:
            self._agent_task_updates_task = asyncio.create_task(
                self._consume_agent_task_updates(agent_task_updates),
                name=f"duplex-agent-tasks-{self.session_id}",
            )

    async def stop(self) -> None:
        """Stop all background loops and cancel any in-flight generation."""
        if not self._running:
            return
        self._running = False
        self._idle_event.set()
        self._non_idle_event.set()

        if self.task_hub is not None:
            self.task_hub.remove_listener(self._on_task_update)

        if self._agent_task_updates_task is not None:
            if not self._agent_task_updates_task.done():
                self._agent_task_updates_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._agent_task_updates_task
            self._agent_task_updates_task = None
        self._active_agent_task_ids.clear()

        for src_task in list(self._proactive_source_tasks):
            if not src_task.done():
                src_task.cancel()
        if self._proactive_source_tasks:
            await asyncio.gather(*self._proactive_source_tasks, return_exceptions=True)
            self._proactive_source_tasks.clear()

        if self._proactive_dispatcher_task and not self._proactive_dispatcher_task.done():
            self._proactive_dispatcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._proactive_dispatcher_task
        self._proactive_dispatcher_task = None

        await self._cancel_active_response(
            reason="session_stop", emit_clear=False, wait_for_cleanup=True
        )
        if self._dying_tasks:
            for t in list(self._dying_tasks):
                t.cancel()
            await asyncio.gather(*list(self._dying_tasks), return_exceptions=True)
            self._dying_tasks.clear()

        if self._asr_partial_task and not self._asr_partial_task.done():
            self._asr_partial_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._asr_partial_task
        self._asr_partial_task = None

        if self._audio_loop_task and not self._audio_loop_task.done():
            await self._frame_queue.put(None)
            with contextlib.suppress(asyncio.CancelledError):
                await self._audio_loop_task
        self._audio_loop_task = None
        self._clear_unsent_texts(reason="session_stop")

    async def reset(self, *, reset_history: bool = True) -> None:
        """Reset engine state, audio buffers, and optionally dialogue history."""
        await self._cancel_active_response(
            reason="reset", emit_clear=True, wait_for_cleanup=True
        )
        self._drain_frame_queue()
        self._drain_proactive_queue()
        self._reset_local_buffers()
        async with self._jev_lock:
            await self.jev.areset()
        async with self._asr_lock:
            try:
                await self.asr.areset()
            finally:
                self._asr_stream_epoch = -1
                self._asr_fed_samples = 0
        async with self._tts_lock:
            self.tts.reset()
        if reset_history:
            self._clear_unsent_texts(reason="reset")
            self._proactive_seen_ids.clear()
            async with self._agent_lock:
                await self.agent.areset_history()
        await self._set_state(DuplexState.IDLE, reason="reset")

    def update_thresholds(self, patch: dict[str, Any]) -> DuplexThresholds:
        merged = self.thresholds.model_dump()
        for key, value in patch.items():
            if key in merged and value is not None:
                merged[key] = value
        self.thresholds = DuplexThresholds.model_validate(merged)
        return self.thresholds

    def update_tts_speed(self, speed: float) -> float:
        self.tts_speed = clamp_tts_speed(speed)
        return self.tts_speed

    async def emit_task_update(
        self,
        update: TaskUpdate,
        *,
        turn_id: int | None = None,
    ) -> None:
        """Emit a structured v1 ``task`` event."""
        payload: dict[str, Any] = {
            "type": "task",
            "task_id": update.task_id,
            "title": update.title,
            "status": update.status,
        }
        if update.summary is not None:
            payload["summary"] = update.summary
        if turn_id is not None:
            payload["turn_id"] = turn_id
        await self._emit(payload)

    async def _on_task_update(self, update: TaskUpdate) -> None:
        await self.emit_task_update(update)

    async def _consume_agent_task_updates(
        self,
        stream: AsyncIterator[TaskUpdate],
    ) -> None:
        try:
            async for update in stream:
                if not self._running:
                    break
                if update.status in ("running", "needs_input"):
                    if update.task_id:
                        self._active_agent_task_ids.add(update.task_id)
                else:
                    self._active_agent_task_ids.discard(update.task_id)
                await self.emit_task_update(update)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Agent task updates source loop failed")
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await aclose()

    async def _consume_proactive_source(
        self,
        stream: AsyncIterator[ProactiveReport],
    ) -> None:
        try:
            async for report in stream:
                if not self._running:
                    break
                self.enqueue_proactive_report(report)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Proactive report source loop failed")

    # ------------------------------------------------------------------
    # Audio / text ingestion & external hooks
    # ------------------------------------------------------------------

    async def ingest_pcm_float32(self, samples: np.ndarray) -> None:
        """Push arbitrary-sized 16kHz mono float32 PCM samples into the pipeline."""
        if not self._running:
            await self.start()
        now_mono = time.monotonic()
        self.last_activity_ts = now_mono
        self.last_audio_ingest_ts = now_mono
        for frame in self._chunker.push(samples):
            if self._frame_queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    self._frame_queue.get_nowait()
                    self._frame_queue.task_done()
            await self._frame_queue.put(frame)

    async def drain_audio_queue(self) -> None:
        await self._frame_queue.join()

    async def inject_audio(
        self,
        pcm_16k: np.ndarray,
        *,
        realtime: bool = False,
        pad_silence_ms: int = 0,
    ) -> None:
        """Feed a pre-recorded 16kHz float32 PCM clip through the full live pipeline."""
        if not self._running:
            await self.start()
        arr = np.asarray(pcm_16k, dtype=np.float32)
        if pad_silence_ms > 0:
            pad_samples = int(self.sample_rate * pad_silence_ms / 1000)
            arr = np.concatenate([arr, np.zeros(pad_samples, dtype=np.float32)])

        offset = 0
        total = arr.shape[0]
        while offset < total:
            chunk = arr[offset : offset + self.step_samples]
            if chunk.shape[0] < self.step_samples:
                padded = np.zeros(self.step_samples, dtype=np.float32)
                padded[: chunk.shape[0]] = chunk
                chunk = padded
            await self.ingest_pcm_float32(chunk)
            if realtime:
                await asyncio.sleep(self.step_ms / 1000.0)
            else:
                await self._frame_queue.join()
            offset += self.step_samples

    async def inject_text(self, user_text: str) -> int:
        """Bypass mic/ASR and immediately trigger a dialogue + TTS turn."""
        if self._restart_draining:
            return self._turn_id
        if not self._running:
            await self.start()
        text = (user_text or "").strip()
        if not text:
            return self._turn_id

        if self._state in (DuplexState.THINKING, DuplexState.SPEAKING):
            t0 = time.perf_counter()
            prev_turn = self._active_turn
            spoken = prev_turn.spoken_text if prev_turn else ""
            await self._cancel_active_response(reason="text_barge_in", emit_clear=True)
            self._drain_proactive_queue()
            if spoken:
                self._notify_agent_interruption(prev_turn, spoken)
            self.metrics.barge_in_stop_ms = (time.perf_counter() - t0) * 1000.0
            await self._set_state(DuplexState.INTERRUPTED, reason="text_barge_in")

        self.last_activity_ts = time.monotonic()
        self._reset_listening_buffers()
        self._turn_id += 1
        turn_id = self._turn_id
        cancel_event = asyncio.Event()
        self._active_cancel_event = cancel_event
        self._active_turn = SessionTurnSnapshot(turn_id=turn_id, user_text=text)
        self._enqueue_unsent_text(text, turn_id=turn_id)
        self._speaking_audio_ms = 0.0
        self._consecutive_barge_in_steps = 0
        async with self._jev_lock:
            await self.jev.areset()

        await self._emit(
            {
                "type": "transcript",
                "turn_id": turn_id,
                "role": "user",
                "text": text,
                "final": True,
            }
        )
        await self._set_state(DuplexState.THINKING, reason="inject_text")
        self._response_task = asyncio.create_task(
            self._run_dialogue_and_tts(
                turn_id=turn_id,
                user_text=text,
                cancel_event=cancel_event,
                turn_trigger_ts=time.perf_counter(),
            ),
            name=f"duplex-turn-{self.session_id}-{turn_id}",
        )
        return turn_id

    async def force_end_turn(self) -> None:
        if self._state == DuplexState.LISTENING and self._utterance_samples > 0:
            await self._finalize_listening_turn(reason="manual_end_turn")

    async def force_barge_in(self) -> None:
        if self._state in (DuplexState.THINKING, DuplexState.SPEAKING):
            synthetic = JevDecision(
                turn_complete_prob=0.0,
                barge_in_prob=1.0,
                speech_prob=1.0,
                is_backchannel=False,
            )
            await self._trigger_barge_in(synthetic, trigger_chunk=None, reason="manual_barge_in")

    async def cancel_speaking(self) -> None:
        """Cancel active thinking/speaking/listening turn without clearing dialogue history."""
        prev_turn = self._active_turn
        spoken = prev_turn.spoken_text if prev_turn else ""

        if self._asr_partial_task and not self._asr_partial_task.done():
            self._asr_partial_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._asr_partial_task
        self._asr_partial_task = None

        await self._cancel_active_response(
            reason="cancel", emit_clear=True, wait_for_cleanup=False
        )
        self._drain_proactive_queue()
        if spoken:
            self._notify_agent_interruption(prev_turn, spoken)

        self._reset_listening_buffers()
        self._barge_candidate_chunks.clear()
        self._barge_candidate_silence_ms = 0.0
        self._speaking_audio_ms = 0.0
        self._consecutive_barge_in_steps = 0
        with contextlib.suppress(Exception):
            async with self._jev_lock:
                await self.jev.areset()

        if self._state != DuplexState.IDLE:
            await self._set_state(DuplexState.IDLE, reason="cancel")
        else:
            await self._emit(
                {
                    "type": "state",
                    "state": DuplexState.IDLE.value,
                    "turn_id": self._turn_id,
                    "reason": "cancel",
                }
            )

    async def notify_playback_done(self, turn_id: int) -> None:
        """Called when the client audio queue finishes playing ``turn_id``."""
        if turn_id != self._turn_id:
            return
        response_done = self._response_task is None or self._response_task.done()
        if self._playback_wait_task and not self._playback_wait_task.done():
            self._playback_wait_task.cancel()
        if self._state == DuplexState.SPEAKING and response_done:
            async with self._jev_lock:
                await self.jev.areset()
            self._consecutive_barge_in_steps = 0
            await self._set_state(DuplexState.IDLE, reason="playback_done")

    def enqueue_proactive_report(self, report: ProactiveReport) -> None:
        """Queue an unsolicited report for non-interrupting playback when IDLE."""
        if report.stream_factory is None and not (report.text and report.text.strip()):
            return
        age_s = time.monotonic() - report.created_at
        if self._proactive_ttl_s > 0 and age_s > self._proactive_ttl_s:
            return
        rid = (report.report_id or "").strip()
        if rid and report.source != "system":
            if rid in self._proactive_seen_ids:
                return
            self._proactive_seen_ids.add(rid)
        self._proactive_queue.put_nowait(report)

    def schedule_reconnect_greeting(
        self,
        *,
        text: str | None = None,
        delay_ms: int | None = None,
    ) -> asyncio.Task[None] | None:
        """Speak an optional user-configured TTS greeting if still IDLE after a pause."""
        if not self._running or self._restart_draining or not self.config.reconnect_greeting:
            return None
        raw = text if text is not None else self.config.reconnect_greeting_text
        greeting_text = (raw or "").strip()
        if not greeting_text:
            return None
        delay_s = max(
            0.0,
            (
                delay_ms if delay_ms is not None else self.config.reconnect_greeting_delay_ms
            )
            / 1000.0,
        )

        async def _run_greeting() -> None:
            if delay_s > 0:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._non_idle_event.wait(), timeout=delay_s)
                    return
            if not self._running or self._state != DuplexState.IDLE:
                return
            if self._response_task is not None and not self._response_task.done():
                return
            self.enqueue_proactive_report(
                ProactiveReport(
                    report_id=f"reconnect-{self.session_id}",
                    source="system",
                    title="reconnect_greeting",
                    text=greeting_text,
                )
            )

        return asyncio.create_task(
            _run_greeting(),
            name=f"duplex-greeting-{self.session_id}",
        )

    # ------------------------------------------------------------------
    # Proactive dispatcher
    # ------------------------------------------------------------------

    async def _proactive_dispatcher_loop(self) -> None:
        """Speak queued proactive reports only when IDLE + grace, never over the user."""
        while self._running:
            report = await self._proactive_queue.get()
            dispatch_gen = self._proactive_generation
            try:
                while self._running:
                    if self._proactive_generation != dispatch_gen:
                        break
                    if self._proactive_ttl_s > 0 and (
                        time.monotonic() - report.created_at > self._proactive_ttl_s
                    ):
                        break

                    was_busy = self._state != DuplexState.IDLE or (
                        self._response_task is not None and not self._response_task.done()
                    )
                    if was_busy:
                        await self._idle_event.wait()
                        if not self._running:
                            return
                        if self._proactive_generation != dispatch_gen:
                            break
                        grace_s = self.thresholds.proactive_idle_grace_ms / 1000.0
                    else:
                        grace_s = self.config.proactive_idle_settle_ms / 1000.0

                    if grace_s > 0:
                        try:
                            await asyncio.wait_for(self._non_idle_event.wait(), timeout=grace_s)
                            continue
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(0)

                    if not self._running:
                        return
                    if self._restart_draining or self._proactive_generation != dispatch_gen:
                        break
                    if self._state != DuplexState.IDLE:
                        continue
                    if self._response_task is not None and not self._response_task.done():
                        await asyncio.sleep(0.02)
                        continue
                    if self._proactive_ttl_s > 0 and (
                        time.monotonic() - report.created_at > self._proactive_ttl_s
                    ):
                        break

                    await self._start_proactive_turn(report)
                    task = self._response_task
                    if task is not None:
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await asyncio.shield(task)
                    break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Error dispatching proactive report %s", report.report_id)
                await self._emit_error("PROACTIVE_DISPATCH_ERROR", str(exc))
            finally:
                self._proactive_queue.task_done()

    async def _start_proactive_turn(self, report: ProactiveReport) -> int:
        self._reset_listening_buffers()
        self._speaking_audio_ms = 0.0
        self._consecutive_barge_in_steps = 0
        async with self._jev_lock:
            await self.jev.areset()

        self._turn_id += 1
        turn_id = self._turn_id
        cancel_event = asyncio.Event()
        self._active_cancel_event = cancel_event
        self._active_turn = SessionTurnSnapshot(
            turn_id=turn_id,
            is_proactive=True,
            report_id=report.report_id,
        )
        self.last_activity_ts = time.monotonic()

        await self._set_state(DuplexState.THINKING, reason="proactive_report")
        self._response_task = asyncio.create_task(
            self._run_dialogue_and_tts(
                turn_id=turn_id,
                user_text="",
                cancel_event=cancel_event,
                turn_trigger_ts=time.perf_counter(),
                proactive_report=report,
            ),
            name=f"duplex-proactive-{self.session_id}-{turn_id}",
        )
        return turn_id

    # ------------------------------------------------------------------
    # Audio ingestion & Jev full-duplex decision loop
    # ------------------------------------------------------------------

    def _format_audio_loop_error(self, exc: Exception) -> str:
        raw = " ".join((str(exc) or type(exc).__name__).split())
        remote_url = getattr(self.jev, "base_url", None) or self.config.backends.remote_url
        if remote_url and str(remote_url) not in raw:
            raw = f"{raw} (remote_url={remote_url})"
        if len(raw) > 240:
            raw = raw[:237].rstrip() + "..."
        return raw

    async def _audio_loop(self) -> None:
        while self._running:
            frame = await self._frame_queue.get()
            try:
                if frame is None:
                    return
                await self._process_audio_frame(frame)
                self._last_audio_error_key = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                msg = self._format_audio_loop_error(exc)
                now_mono = time.monotonic()
                if (
                    msg == self._last_audio_error_key
                    and (now_mono - self._last_audio_error_ts) < self._audio_error_throttle_s
                ):
                    logger.debug("Throttled duplicate AUDIO_LOOP_ERROR: %s", msg)
                else:
                    self._last_audio_error_key = msg
                    self._last_audio_error_ts = now_mono
                    logger.exception("Error processing audio frame in DuplexEngine: %s", msg)
                    await self._emit_error("AUDIO_LOOP_ERROR", msg)
            finally:
                self._frame_queue.task_done()

    async def _process_audio_frame(self, chunk: np.ndarray) -> None:
        chunk_ms = (chunk.shape[0] / self.sample_rate) * 1000.0
        rms = compute_rms(chunk)
        assistant_speaking = self._state in (DuplexState.SPEAKING, DuplexState.THINKING)

        t0 = time.perf_counter()
        async with self._jev_lock:
            decision = await self.jev.astep(chunk, assistant_speaking=assistant_speaking)
        jev_ms = decision.latency_ms if decision.latency_ms > 0 else (time.perf_counter() - t0) * 1000.0
        self.metrics.jev_ms = jev_ms

        if self.debug:
            await self._emit(
                {
                    "type": "jev",
                    "turn_id": self._turn_id,
                    "state": self._state.value,
                    "assistant_speaking": assistant_speaking,
                    "turn_complete_prob": round(float(decision.turn_complete_prob), 4),
                    "barge_in_prob": round(float(decision.barge_in_prob), 4),
                    "speech_prob": round(float(decision.speech_prob), 4),
                    "is_backchannel": bool(decision.is_backchannel),
                    "latency_ms": round(jev_ms, 1),
                    "rms": round(rms, 5),
                    "dbfs": round(compute_dbfs(chunk), 1),
                }
            )

        self._pre_buffer.append(chunk)

        if self._state == DuplexState.IDLE:
            await self._handle_idle_frame(chunk, rms, decision, chunk_ms)
        elif self._state == DuplexState.LISTENING:
            await self._handle_listening_frame(chunk, rms, decision, chunk_ms)
        elif self._state in (DuplexState.THINKING, DuplexState.SPEAKING):
            await self._handle_assistant_active_frame(chunk, rms, decision, chunk_ms)

    async def _handle_idle_frame(
        self,
        chunk: np.ndarray,
        rms: float,
        decision: JevDecision,
        chunk_ms: float,
    ) -> None:
        if self._restart_draining:
            return
        th = self.thresholds
        speech_detected = (
            decision.speech_prob >= max(0.75, th.speech_start_threshold)
            or (decision.speech_prob >= th.speech_start_threshold and rms >= th.rms_energy_floor * 0.4)
            or (rms >= th.rms_energy_floor * 2.5 and decision.speech_prob >= th.speech_start_threshold * 0.7)
        )
        if not speech_detected:
            return

        self._reset_listening_buffers()
        for sf_chunk in list(self._pre_buffer):
            self._append_utterance_chunk(sf_chunk)
        self._utterance_speech_ms = chunk_ms
        self._silence_ms_since_speech = 0.0
        await self._set_state(DuplexState.LISTENING, reason="speech_detected")

    async def _handle_listening_frame(
        self,
        chunk: np.ndarray,
        rms: float,
        decision: JevDecision,
        chunk_ms: float,
    ) -> None:
        if self._restart_draining:
            self._reset_listening_buffers()
            async with self._jev_lock:
                await self.jev.areset()
            await self._set_state(DuplexState.IDLE, reason="restart_drain")
            return
        th = self.thresholds
        self._append_utterance_chunk(chunk)

        is_speech = decision.speech_prob >= th.speech_start_threshold
        if is_speech:
            self._utterance_speech_ms += chunk_ms
            self._silence_ms_since_speech = 0.0
        else:
            self._silence_ms_since_speech += chunk_ms

        max_samples = int(self.config.max_utterance_seconds * self.sample_rate)
        if self._utterance_speech_ms >= th.min_speech_ms:
            if (
                decision.turn_complete_prob >= th.turn_complete_high_threshold
                and self._silence_ms_since_speech >= self.step_ms * 2
            ):
                self._consecutive_turn_complete_steps = th.turn_complete_confirm_steps
            elif decision.turn_complete_prob >= th.turn_complete_threshold:
                self._consecutive_turn_complete_steps += 1
            else:
                self._consecutive_turn_complete_steps = 0

            if self._consecutive_turn_complete_steps >= th.turn_complete_confirm_steps:
                await self._finalize_listening_turn(reason="jev_turn_complete")
                return
            if self._silence_ms_since_speech >= th.silence_fallback_ms:
                await self._finalize_listening_turn(reason="silence_fallback")
                return
            if self._utterance_samples >= max_samples:
                await self._finalize_listening_turn(reason="max_utterance_cap")
                return
        else:
            if (
                self._silence_ms_since_speech >= th.silence_fallback_ms
                or self._utterance_samples >= max_samples
            ):
                self._reset_listening_buffers()
                async with self._jev_lock:
                    await self.jev.areset()
                await self._set_state(DuplexState.IDLE, reason="short_speech_timeout")
                return

        self._asr_partial_accum_ms += chunk_ms
        if self._asr_partial_accum_ms >= th.asr_partial_interval_ms:
            self._asr_partial_accum_ms = 0.0
            self._schedule_partial_asr()

    async def _handle_assistant_active_frame(
        self,
        chunk: np.ndarray,
        rms: float,
        decision: JevDecision,
        chunk_ms: float,
    ) -> None:
        if self._restart_draining:
            self._consecutive_barge_in_steps = 0
            self._barge_candidate_chunks.clear()
            self._barge_candidate_silence_ms = 0.0
            return
        th = self.thresholds
        is_candidate_speech = (
            decision.speech_prob >= th.speech_start_threshold
            and rms >= th.rms_energy_floor
        )
        if is_candidate_speech:
            if not self._barge_candidate_chunks:
                self._barge_candidate_chunks.extend(self._pre_buffer)
            else:
                self._barge_candidate_chunks.append(chunk)
            max_cand_frames = max(6, int(round(3200.0 / self.step_ms)))
            if len(self._barge_candidate_chunks) > max_cand_frames:
                self._barge_candidate_chunks = self._barge_candidate_chunks[-max_cand_frames:]
            self._barge_candidate_silence_ms = 0.0
        elif self._barge_candidate_chunks:
            self._barge_candidate_chunks.append(chunk)
            self._barge_candidate_silence_ms += chunk_ms
            if self._barge_candidate_silence_ms >= self.step_ms * 3:
                self._barge_candidate_chunks.clear()
                self._barge_candidate_silence_ms = 0.0

        if self._state == DuplexState.SPEAKING:
            in_grace = self._speaking_audio_ms < th.barge_in_grace_ms
            self._speaking_audio_ms += chunk_ms
            if in_grace:
                self._consecutive_barge_in_steps = 0
                return

        if decision.is_backchannel:
            self._consecutive_barge_in_steps = 0
            self._barge_candidate_chunks.clear()
            self._barge_candidate_silence_ms = 0.0
            return

        has_valid_barge_speech = (
            decision.speech_prob >= th.speech_start_threshold
            and rms >= th.rms_energy_floor
        )
        if not has_valid_barge_speech:
            self._consecutive_barge_in_steps = 0
            return

        if self._state == DuplexState.THINKING:
            required_steps = max(3, th.barge_in_confirm_steps)
            if decision.barge_in_prob >= th.barge_in_threshold:
                self._consecutive_barge_in_steps += 1
            else:
                self._consecutive_barge_in_steps = 0
        else:
            required_steps = th.barge_in_confirm_steps
            if decision.barge_in_prob >= th.barge_in_high_threshold:
                self._consecutive_barge_in_steps = required_steps
            elif decision.barge_in_prob >= th.barge_in_threshold:
                self._consecutive_barge_in_steps += 1
            else:
                self._consecutive_barge_in_steps = 0

        if self._consecutive_barge_in_steps >= required_steps:
            await self._trigger_barge_in(decision, trigger_chunk=chunk, reason="jev_barge_in")

    async def _trigger_barge_in(
        self,
        decision: JevDecision,
        *,
        trigger_chunk: np.ndarray | None,
        reason: str,
    ) -> None:
        t0 = time.perf_counter()
        prev_turn = self._active_turn
        spoken = prev_turn.spoken_text if prev_turn else ""

        await self._cancel_active_response(reason=reason, emit_clear=True)
        self._drain_proactive_queue()
        if spoken:
            self._notify_agent_interruption(prev_turn, spoken)

        self.metrics.barge_in_stop_ms = (time.perf_counter() - t0) * 1000.0
        await self._emit_debug_metrics()
        await self._set_state(DuplexState.INTERRUPTED, reason=reason)

        async with self._jev_lock:
            await self.jev.areset()
        self._consecutive_barge_in_steps = 0
        self._speaking_audio_ms = 0.0
        captured_barge = list(self._barge_candidate_chunks)
        self._barge_candidate_chunks.clear()
        self._barge_candidate_silence_ms = 0.0
        self._reset_listening_buffers()

        if trigger_chunk is not None:
            seed_frames = captured_barge or list(self._pre_buffer) or [trigger_chunk]
            await self._seed_listening_from_frames(seed_frames, reason="barge_in_listening")
        else:
            await self._set_state(DuplexState.IDLE, reason="manual_barge_in_idle")

    async def _seed_listening_from_frames(
        self,
        seed_frames: list[np.ndarray],
        *,
        reason: str,
    ) -> None:
        self._reset_listening_buffers()
        for sf_chunk in seed_frames:
            self._append_utterance_chunk(sf_chunk)
        self._utterance_speech_ms = sum(
            (c.shape[0] / self.sample_rate) * 1000.0 for c in seed_frames
        )
        self._silence_ms_since_speech = 0.0
        await self._set_state(DuplexState.LISTENING, reason=reason)
        self._schedule_partial_asr()
        for sf_chunk in seed_frames[-6:]:
            with contextlib.suppress(Exception):
                async with self._jev_lock:
                    await self.jev.astep(sf_chunk, assistant_speaking=False)

    # ------------------------------------------------------------------
    # ASR, DialogueAgent & TTS streaming pipeline
    # ------------------------------------------------------------------

    def _append_utterance_chunk(self, chunk: np.ndarray) -> None:
        self._utterance_chunks.append(chunk)
        self._utterance_samples += int(chunk.shape[0])

    def _schedule_partial_asr(self) -> None:
        if not self.asr.capabilities.supports_streaming:
            return
        if not self._utterance_chunks:
            return
        if self._asr_partial_task is not None and not self._asr_partial_task.done():
            return
        epoch = self._listening_epoch
        chunks_snapshot = tuple(self._utterance_chunks)
        self._asr_partial_task = asyncio.create_task(
            self._run_partial_asr(epoch, chunks_snapshot),
            name=f"duplex-asr-partial-{self.session_id}",
        )

    async def _run_partial_asr(
        self,
        epoch: int,
        chunks_snapshot: tuple[np.ndarray, ...],
    ) -> None:
        turn_id = self._turn_id
        try:
            async with self._asr_lock:
                if self._state != DuplexState.LISTENING or epoch != self._listening_epoch:
                    return
                turn_id = self._turn_id
                if self._asr_stream_epoch != epoch:
                    self._asr_stream_epoch = -1
                    self._asr_fed_samples = 0
                    await self.asr.areset()
                    self._asr_stream_epoch = epoch
                    self._asr_fed_samples = 0
                if not chunks_snapshot:
                    return
                full = (
                    np.concatenate(chunks_snapshot)
                    if len(chunks_snapshot) > 1
                    else chunks_snapshot[0]
                )
                if self._asr_fed_samples >= full.size:
                    return
                delta = full[self._asr_fed_samples :]
                if delta.size == 0:
                    return
                t0 = time.perf_counter()
                try:
                    res: ASRResult = await self.asr.atranscribe_chunk(
                        delta,
                        sample_rate=self.sample_rate,
                        is_final=False,
                        language=self.config.asr_language,
                    )
                except BaseException:
                    self._asr_stream_epoch = -1
                    self._asr_fed_samples = 0
                    raise
                self._asr_fed_samples += int(delta.size)
                self.metrics.asr_partial_ms = (
                    res.latency_ms if res.latency_ms > 0 else (time.perf_counter() - t0) * 1000.0
                )
            text = res.text.strip()
            if self._state == DuplexState.LISTENING and epoch == self._listening_epoch and text:
                await self._emit(
                    {
                        "type": "transcript",
                        "turn_id": turn_id,
                        "role": "user",
                        "text": text,
                        "final": False,
                    }
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Partial ASR failed")
            await self._emit_error("ASR_PARTIAL_ERROR", str(exc), turn_id=turn_id)

    async def _finalize_listening_turn(self, *, reason: str) -> None:
        turn_trigger_ts = time.perf_counter()
        listening_epoch = self._listening_epoch
        full_chunks = self._utterance_chunks
        self._reset_listening_buffers()

        full_audio = (
            np.concatenate(full_chunks)
            if len(full_chunks) > 1
            else (full_chunks[0] if full_chunks else np.empty(0, dtype=np.float32))
        )

        async with self._jev_lock:
            await self.jev.areset()
        self._consecutive_barge_in_steps = 0
        self._speaking_audio_ms = 0.0

        self._turn_id += 1
        turn_id = self._turn_id
        cancel_event = asyncio.Event()
        self._active_cancel_event = cancel_event
        self._active_turn = SessionTurnSnapshot(turn_id=turn_id)

        await self._set_state(DuplexState.THINKING, reason=reason)
        self._response_task = asyncio.create_task(
            self._run_asr_then_response(
                turn_id=turn_id,
                listening_epoch=listening_epoch,
                full_audio=full_audio,
                cancel_event=cancel_event,
                turn_trigger_ts=turn_trigger_ts,
            ),
            name=f"duplex-turn-{self.session_id}-{turn_id}",
        )

    async def _run_asr_then_response(
        self,
        *,
        turn_id: int,
        listening_epoch: int,
        full_audio: np.ndarray,
        cancel_event: asyncio.Event,
        turn_trigger_ts: float,
    ) -> None:
        utterance_ms = (
            (full_audio.size / self.sample_rate) * 1000.0 if self.sample_rate > 0 else 0.0
        )
        asr_lock_wait_ms = 0.0
        asr_rpc_ms = 0.0
        asr_fallback = False
        handed_off_to_dialogue = False
        outcome = "completed"
        has_audio = full_audio.size > 0
        try:
            user_text = ""
            if has_audio:
                asr_caps = self.asr.capabilities
                supports_streaming = bool(asr_caps.supports_streaming)
                internal_empty_fallback = bool(asr_caps.internal_empty_fallback)

                lock_wait_t0 = time.perf_counter()
                async with self._asr_lock:
                    asr_lock_wait_ms = (time.perf_counter() - lock_wait_t0) * 1000.0

                    if cancel_event.is_set() or turn_id != self._turn_id:
                        if self._asr_stream_epoch == listening_epoch:
                            try:
                                with contextlib.suppress(asyncio.CancelledError, Exception):
                                    await self.asr.areset()
                            finally:
                                self._asr_stream_epoch = -1
                                self._asr_fed_samples = 0
                        outcome = "cancelled"
                        return

                    asr_task: asyncio.Task[ASRResult] | None = None
                    try:
                        t0 = time.perf_counter()
                        if not supports_streaming:
                            asr_task = asyncio.create_task(
                                self.asr.atranscribe(
                                    full_audio,
                                    sample_rate=self.sample_rate,
                                    language=self.config.asr_language,
                                )
                            )
                            res = await asyncio.shield(asr_task)
                            asr_task = None
                        else:
                            if self._asr_stream_epoch != listening_epoch:
                                self._asr_stream_epoch = -1
                                self._asr_fed_samples = 0
                                await self.asr.areset()
                                self._asr_stream_epoch = listening_epoch
                                self._asr_fed_samples = 0
                            fed = min(self._asr_fed_samples, int(full_audio.size))
                            remaining_audio = full_audio[fed:]
                            asr_task = asyncio.create_task(
                                self.asr.atranscribe_chunk(
                                    remaining_audio,
                                    sample_rate=self.sample_rate,
                                    is_final=True,
                                    language=self.config.asr_language,
                                )
                            )
                            res = await asyncio.shield(asr_task)
                            asr_task = None
                            self._asr_fed_samples = fed + int(remaining_audio.size)

                            if (
                                not res.text.strip()
                                and not internal_empty_fallback
                                and full_audio.size > 0
                                and not cancel_event.is_set()
                            ):
                                asr_fallback = True
                                asr_task = asyncio.create_task(
                                    self.asr.atranscribe(
                                        full_audio,
                                        sample_rate=self.sample_rate,
                                        language=self.config.asr_language,
                                    )
                                )
                                res = await asyncio.shield(asr_task)
                                asr_task = None

                        asr_rpc_ms = (time.perf_counter() - t0) * 1000.0
                        self.metrics.asr_final_ms = (
                            res.latency_ms if res.latency_ms > 0 else asr_rpc_ms
                        )
                    except asyncio.CancelledError:
                        outcome = "cancelled"
                        should_salvage = (
                            self._running
                            and self._last_cancel_reason not in ("reset", "session_stop", "cancel")
                        )
                        if asr_task is not None:
                            if should_salvage:
                                try:
                                    salvaged = await asyncio.wait_for(asr_task, timeout=1.5)
                                    salvaged_text = (salvaged.text or "").strip()
                                    if (
                                        salvaged_text
                                        and self._running
                                        and self._last_cancel_reason not in ("reset", "session_stop", "cancel")
                                    ):
                                        self._enqueue_unsent_text(salvaged_text, turn_id=turn_id)
                                except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                                    if not asr_task.done():
                                        asr_task.cancel()
                                        with contextlib.suppress(asyncio.CancelledError, Exception):
                                            await asr_task
                            else:
                                if not asr_task.done():
                                    asr_task.cancel()
                                    with contextlib.suppress(asyncio.CancelledError, Exception):
                                        await asr_task
                        raise
                    finally:
                        if supports_streaming and self._asr_stream_epoch == listening_epoch:
                            try:
                                with contextlib.suppress(asyncio.CancelledError, Exception):
                                    await self.asr.areset()
                            finally:
                                self._asr_stream_epoch = -1
                                self._asr_fed_samples = 0

                user_text = res.text.strip()
                if cancel_event.is_set() or turn_id != self._turn_id:
                    outcome = "cancelled"
                    if (
                        user_text
                        and self._running
                        and self._last_cancel_reason not in ("reset", "session_stop", "cancel")
                    ):
                        self._enqueue_unsent_text(user_text, turn_id=turn_id)
                    return

                await self._emit(
                    {
                        "type": "transcript",
                        "turn_id": turn_id,
                        "role": "user",
                        "text": user_text,
                        "final": True,
                    }
                )
                await self._emit_debug_metrics()

            if not user_text:
                outcome = "empty_transcript"
                if turn_id == self._turn_id and self._state == DuplexState.THINKING:
                    await self._set_state(DuplexState.IDLE, reason="empty_transcript")
                return

            self._enqueue_unsent_text(user_text, turn_id=turn_id)
            if cancel_event.is_set() or turn_id != self._turn_id:
                outcome = "cancelled"
                return
            if self._active_turn and self._active_turn.turn_id == turn_id:
                self._active_turn.user_text = user_text

            handed_off_to_dialogue = True
            await self._run_dialogue_and_tts(
                turn_id=turn_id,
                user_text=user_text,
                cancel_event=cancel_event,
                turn_trigger_ts=turn_trigger_ts,
                utterance_ms=utterance_ms,
                asr_lock_wait_ms=asr_lock_wait_ms,
                asr_rpc_ms=asr_rpc_ms,
                asr_fallback=asr_fallback,
            )
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except Exception as exc:
            outcome = "error"
            logger.exception("Turn pipeline failed (turn_id=%s)", turn_id)
            await self._emit_error("TURN_PIPELINE_ERROR", str(exc), turn_id=turn_id)
            if turn_id == self._turn_id and self._state in (
                DuplexState.THINKING,
                DuplexState.SPEAKING,
            ):
                await self._set_state(DuplexState.IDLE, reason="turn_error")
        finally:
            if not handed_off_to_dialogue:
                self._log_turn_metrics(
                    turn_id=turn_id,
                    outcome=outcome,
                    utterance_ms=utterance_ms,
                    asr_lock_wait_ms=asr_lock_wait_ms,
                    asr_rpc_ms=asr_rpc_ms,
                    asr_fallback=asr_fallback,
                    e2e_ms=(time.perf_counter() - turn_trigger_ts) * 1000.0,
                )

    async def _run_dialogue_and_tts(
        self,
        *,
        turn_id: int,
        user_text: str,
        cancel_event: asyncio.Event,
        turn_trigger_ts: float,
        proactive_report: ProactiveReport | None = None,
        utterance_ms: float = 0.0,
        asr_lock_wait_ms: float = 0.0,
        asr_rpc_ms: float = 0.0,
        asr_fallback: bool = False,
    ) -> None:
        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        chunker = ClauseChunker(
            first_clause_min_chars=self.config.first_clause_min_chars,
            clause_min_chars=self.config.clause_min_chars,
            clause_max_chars=self.config.clause_max_chars,
            clean_markdown=False,
        )

        llm_start_ts = time.perf_counter()
        first_token_ts: float | None = None
        llm_ttft_ms: float | None = None
        first_clause_ts: float | None = None
        tts_ttfa_ms: float | None = None
        generated_parts: list[str] = []
        tts_seq = 0
        total_audio_ms = 0.0
        tts_started_at: float | None = None
        playhead_end: float = 0.0
        llm_silent = False
        pipeline_error = False
        effective_user_text = user_text

        async def _static_proactive_stream(text: str) -> AsyncIterator[AgentChunk]:
            nonlocal llm_silent
            if is_silent_token(text):
                llm_silent = True
                return
            cleaned = clean_spoken_text(text)
            if cleaned:
                yield AgentChunk(text=cleaned, is_final=True, latency_ms=0.0)

        async def _push_delta(delta: str, latency_ms: float) -> None:
            nonlocal first_token_ts, llm_ttft_ms, first_clause_ts
            now = time.perf_counter()
            if llm_ttft_ms is None:
                first_token_ts = now
                llm_ttft_ms = latency_ms if latency_ms > 0 else (now - llm_start_ts) * 1000.0
                self.metrics.llm_ttft_ms = llm_ttft_ms
            generated_parts.append(delta)
            if self._active_turn and self._active_turn.turn_id == turn_id:
                self._active_turn.generated_text = "".join(generated_parts)
            for clause in chunker.push(delta):
                if first_clause_ts is None:
                    first_clause_ts = time.perf_counter()
                await clause_queue.put(clause)

        async def _llm_producer() -> None:
            nonlocal first_clause_ts, llm_silent, pipeline_error, effective_user_text
            try:
                async with self._agent_lock:
                    if cancel_event.is_set() or turn_id != self._turn_id:
                        return
                    sent_marked = False
                    batch_end_seq = 0

                    def _mark_dispatched() -> None:
                        nonlocal sent_marked
                        if sent_marked or proactive_report is not None:
                            return
                        sent_marked = True
                        if batch_end_seq > 0:
                            self._mark_unsent_sent(batch_end_seq)

                    if proactive_report is not None:
                        if proactive_report.stream_factory is not None:
                            chunk_iter = proactive_report.stream_factory(cancel_event)
                        else:
                            chunk_iter = _static_proactive_stream(proactive_report.text or "")
                    else:
                        effective_user_text, batch_end_seq = self._coalesce_unsent_batch(user_text)
                        if not effective_user_text:
                            return
                        if self._active_turn and self._active_turn.turn_id == turn_id:
                            self._active_turn.user_text = effective_user_text
                        self.agent.set_next_turn_source("turn_complete")
                        self.agent.set_next_turn_sent_callback(_mark_dispatched)
                        chunk_iter = self.agent.chat_stream(effective_user_text, cancel_event)

                    try:
                        async for chunk in chunk_iter:
                            _mark_dispatched()
                            if cancel_event.is_set() or turn_id != self._turn_id:
                                break
                            delta = chunk.text or ""
                            if delta:
                                await _push_delta(delta, float(chunk.latency_ms or 0.0))
                            if chunk.is_final:
                                break
                        if not cancel_event.is_set() and turn_id == self._turn_id:
                            _mark_dispatched()
                    finally:
                        aclose = getattr(chunk_iter, "aclose", None)
                        if callable(aclose):
                            with contextlib.suppress(Exception):
                                await aclose()
                        if proactive_report is None:
                            self.agent.set_next_turn_sent_callback(None)

                if not cancel_event.is_set() and turn_id == self._turn_id:
                    for clause in chunker.flush():
                        if first_clause_ts is None:
                            first_clause_ts = time.perf_counter()
                        await clause_queue.put(clause)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                pipeline_error = True
                logger.exception("[session=%s turn=%d] DialogueAgent streaming failed", self.session_id, turn_id)
                await self._emit_error("AGENT_STREAM_ERROR", str(exc), turn_id=turn_id)
            finally:
                await clause_queue.put(None)
                full_text = "".join(generated_parts).strip()
                agent_stop_reason = getattr(self.agent, "last_stop_reason", None)
                llm_silent = not cancel_event.is_set() and (
                    llm_silent
                    or agent_stop_reason == "silent"
                    or not full_text
                    or is_silent_token(full_text)
                )
                if not llm_silent and (turn_id == self._turn_id or cancel_event.is_set()):
                    transcript_payload: dict[str, Any] = {
                        "type": "transcript",
                        "turn_id": turn_id,
                        "role": "assistant",
                        "text": full_text,
                        "final": True,
                    }
                    if cancel_event.is_set():
                        transcript_payload["cancelled"] = True
                    await self._emit(transcript_payload)

        async def _next_clause_or_cancel(
            cancel_wait: asyncio.Task[bool],
        ) -> str | None:
            if cancel_event.is_set() or turn_id != self._turn_id:
                return None
            get_task: asyncio.Task[str | None] = asyncio.create_task(clause_queue.get())
            closing = False
            try:
                done, _ = await asyncio.wait(
                    {get_task, cancel_wait},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if cancel_wait in done:
                    return None
                return get_task.result()
            except GeneratorExit:
                closing = True
                if not get_task.done():
                    get_task.cancel()
                raise
            finally:
                if not get_task.done():
                    get_task.cancel()
                    if not closing:
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await get_task

        async def _tts_consumer() -> None:
            nonlocal tts_ttfa_ms, tts_seq, total_audio_ms, tts_started_at, playhead_end, pipeline_error
            cancel_wait: asyncio.Task[bool] = asyncio.create_task(cancel_event.wait())
            try:
                first_clause = await _next_clause_or_cancel(cancel_wait)
                if first_clause is None:
                    return

                async def _clause_iter() -> AsyncIterator[str]:
                    current: str | None = first_clause
                    while current is not None:
                        if self._active_turn and self._active_turn.turn_id == turn_id:
                            self._active_turn.spoken_segments.append(current)
                        yield current
                        current = await _next_clause_or_cancel(cancel_wait)

                derived_clause_id = 0
                last_clause_id: int | None = None
                last_text_segment: str | None = None
                emitted_subtitle_clauses: set[int] = set()

                async with self._tts_lock:
                    if cancel_event.is_set() or turn_id != self._turn_id:
                        return
                    tts_stream = self.tts.synthesize_stream(
                        PreChunkedTextStream(_clause_iter()),
                        cancel_event,
                        voice=self.config.tts_voice,
                        language=self.config.tts_language,
                        speed=self.tts_speed,
                    )
                    try:
                        async for tts_chunk in tts_stream:
                            if cancel_event.is_set() or turn_id != self._turn_id:
                                break
                            if tts_chunk.samples.size == 0:
                                continue

                            now = time.perf_counter()
                            if tts_ttfa_ms is None:
                                ref_ts = first_clause_ts or llm_start_ts
                                tts_ttfa_ms = (
                                    tts_chunk.latency_ms
                                    if tts_chunk.latency_ms > 0
                                    else (now - ref_ts) * 1000.0
                                )
                                self.metrics.tts_ttfa_ms = tts_ttfa_ms
                                self.metrics.e2e_turn_to_audio_ms = (now - turn_trigger_ts) * 1000.0
                                tts_started_at = now
                                self._speaking_audio_ms = 0.0
                                self._consecutive_barge_in_steps = 0
                                if self._active_turn and self._active_turn.turn_id == turn_id:
                                    self._active_turn.tts_started_at = now
                                await self._set_state(DuplexState.SPEAKING, reason="tts_first_audio")
                                await self._emit_debug_metrics()

                            tts_seq += 1
                            dur_ms = tts_chunk.duration_ms
                            total_audio_ms += dur_ms
                            playhead_end = max(playhead_end, now) + (dur_ms / 1000.0)
                            if self._active_turn and self._active_turn.turn_id == turn_id:
                                self._active_turn.total_audio_ms = total_audio_ms

                            if tts_chunk.clause_index is not None:
                                clause_id = int(tts_chunk.clause_index)
                                is_clause_start = (
                                    bool(tts_chunk.is_clause_start)
                                    if tts_chunk.is_clause_start is not None
                                    else (clause_id != last_clause_id)
                                )
                            else:
                                if derived_clause_id == 0 or (
                                    tts_chunk.text_segment is not None
                                    and tts_chunk.text_segment != last_text_segment
                                ):
                                    derived_clause_id += 1
                                    is_clause_start = True
                                else:
                                    is_clause_start = False
                                clause_id = derived_clause_id

                            last_clause_id = clause_id
                            last_text_segment = tts_chunk.text_segment

                            seg_text = (tts_chunk.text_segment or "").strip()
                            if (
                                not seg_text
                                and self._active_turn
                                and 1 <= clause_id <= len(self._active_turn.spoken_segments)
                            ):
                                seg_text = (self._active_turn.spoken_segments[clause_id - 1] or "").strip()

                            if self._active_turn and self._active_turn.turn_id == turn_id:
                                self._active_turn.record_audio_chunk(clause_id, seg_text, dur_ms)

                            if is_clause_start and clause_id not in emitted_subtitle_clauses and seg_text:
                                emitted_subtitle_clauses.add(clause_id)
                                await self._emit(
                                    {
                                        "type": "subtitle",
                                        "turn_id": turn_id,
                                        "seq": tts_seq,
                                        "clause_id": clause_id,
                                        "text": seg_text,
                                    }
                                )

                            await self.on_audio(
                                turn_id,
                                tts_seq,
                                int(tts_chunk.sample_rate),
                                tts_chunk.samples,
                            )
                    finally:
                        aclose = getattr(tts_stream, "aclose", None)
                        if callable(aclose):
                            with contextlib.suppress(Exception):
                                await aclose()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                pipeline_error = True
                logger.exception("[session=%s turn=%d] TTSBackend streaming failed", self.session_id, turn_id)
                await self._emit_error("TTS_STREAM_ERROR", str(exc), turn_id=turn_id)
            finally:
                if not cancel_wait.done():
                    cancel_wait.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await cancel_wait

        llm_task = asyncio.create_task(_llm_producer(), name=f"duplex-llm-{turn_id}")
        tts_task = asyncio.create_task(_tts_consumer(), name=f"duplex-tts-{turn_id}")
        try:
            try:
                await asyncio.gather(llm_task, tts_task)
            except asyncio.CancelledError:
                cancel_event.set()
                for t in (llm_task, tts_task):
                    if not t.done():
                        t.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.gather(llm_task, tts_task, return_exceptions=True)
                raise

            full_text = "".join(generated_parts).strip()
            if not llm_silent:
                self._append_dialogue_jsonl(
                    turn_id=turn_id,
                    user_text="" if proactive_report is not None else effective_user_text,
                    assistant_text=full_text,
                    cancelled=cancel_event.is_set(),
                    proactive=proactive_report is not None,
                )
                await self._emit(
                    {
                        "type": "tts_done",
                        "turn_id": turn_id,
                        "cancelled": cancel_event.is_set(),
                    }
                )
                await self._emit_debug_metrics()

            if cancel_event.is_set() or turn_id != self._turn_id:
                return

            if self._state == DuplexState.SPEAKING and tts_started_at is not None:
                remaining_ms = max(0.0, (playhead_end - time.perf_counter()) * 1000.0)
                if remaining_ms > 50.0:
                    self._playback_wait_task = asyncio.create_task(
                        self._wait_for_playback_tail(turn_id, (remaining_ms + 200.0) / 1000.0),
                        name=f"duplex-playback-tail-{turn_id}",
                    )
                    return

            if turn_id == self._turn_id and self._state in (
                DuplexState.THINKING,
                DuplexState.SPEAKING,
            ):
                async with self._jev_lock:
                    await self.jev.areset()
                self._consecutive_barge_in_steps = 0
                self._speaking_audio_ms = 0.0
                if self._barge_candidate_chunks and not self._restart_draining:
                    captured = list(self._barge_candidate_chunks)
                    self._barge_candidate_chunks.clear()
                    self._barge_candidate_silence_ms = 0.0
                    await self._seed_listening_from_frames(captured, reason="post_turn_continuation")
                else:
                    self._barge_candidate_chunks.clear()
                    self._barge_candidate_silence_ms = 0.0
                    reason = "silent" if llm_silent else "response_complete"
                    await self._set_state(DuplexState.IDLE, reason=reason)
        finally:
            if cancel_event.is_set() or turn_id != self._turn_id:
                outcome = "cancelled"
            elif pipeline_error and tts_started_at is None:
                outcome = "error"
            elif llm_silent:
                outcome = "silent"
            else:
                outcome = "completed"
            clause_wait_ms = (
                max(0.0, (first_clause_ts - first_token_ts) * 1000.0)
                if first_clause_ts is not None and first_token_ts is not None
                else 0.0
            )
            e2e_ms = (
                (tts_started_at - turn_trigger_ts) * 1000.0
                if tts_started_at is not None
                else (time.perf_counter() - turn_trigger_ts) * 1000.0
            )
            self._log_turn_metrics(
                turn_id=turn_id,
                outcome=outcome,
                utterance_ms=utterance_ms,
                asr_lock_wait_ms=asr_lock_wait_ms,
                asr_rpc_ms=asr_rpc_ms,
                asr_fallback=asr_fallback,
                llm_ttft_ms=llm_ttft_ms or 0.0,
                clause_wait_ms=clause_wait_ms,
                tts_ttfa_ms=tts_ttfa_ms or 0.0,
                e2e_ms=e2e_ms,
            )

    async def _wait_for_playback_tail(self, turn_id: int, delay_s: float) -> None:
        try:
            await asyncio.sleep(delay_s)
            if turn_id == self._turn_id and self._state == DuplexState.SPEAKING:
                async with self._jev_lock:
                    await self.jev.areset()
                self._consecutive_barge_in_steps = 0
                await self._set_state(DuplexState.IDLE, reason="playback_timer_complete")
        except asyncio.CancelledError:
            pass

    # ------------------------------------------------------------------
    # Cancellation, unsent queue, logging & state helpers
    # ------------------------------------------------------------------

    def _prune_unsent_texts(self, now: float | None = None) -> None:
        if not self._pending_unsent_texts:
            return
        now_ts = time.monotonic() if now is None else now
        if self._pending_unsent_ttl_s > 0:
            keep_ids: list[int] = []
            keep_texts: list[str] = []
            keep_ts: list[float] = []
            for sid, txt, ts in zip(
                self._pending_unsent_ids,
                self._pending_unsent_texts,
                self._pending_unsent_timestamps,
            ):
                if (now_ts - ts) <= self._pending_unsent_ttl_s:
                    keep_ids.append(sid)
                    keep_texts.append(txt)
                    keep_ts.append(ts)
            if len(keep_ids) != len(self._pending_unsent_ids):
                self._pending_unsent_ids = keep_ids
                self._pending_unsent_texts = keep_texts
                self._pending_unsent_timestamps = keep_ts
        if self._pending_unsent_max_items > 0 and len(self._pending_unsent_texts) > self._pending_unsent_max_items:
            keep_n = self._pending_unsent_max_items
            self._pending_unsent_ids = self._pending_unsent_ids[-keep_n:]
            self._pending_unsent_texts = self._pending_unsent_texts[-keep_n:]
            self._pending_unsent_timestamps = self._pending_unsent_timestamps[-keep_n:]

    def _enqueue_unsent_text(self, text: str, *, turn_id: int) -> int:
        cleaned = (text or "").strip()
        if not cleaned:
            return self._pending_unsent_seq
        now_ts = time.monotonic()
        self._pending_unsent_seq += 1
        seq_id = self._pending_unsent_seq
        self._pending_unsent_ids.append(seq_id)
        self._pending_unsent_texts.append(cleaned)
        self._pending_unsent_timestamps.append(now_ts)
        self._prune_unsent_texts(now_ts)
        return seq_id

    def _coalesce_unsent_batch(self, fallback_text: str) -> tuple[str, int]:
        self._prune_unsent_texts()
        if self._pending_unsent_texts:
            return "\n".join(self._pending_unsent_texts), self._pending_unsent_ids[-1]
        return (fallback_text or "").strip(), 0

    def _mark_unsent_sent(self, up_to_seq: int) -> int:
        if up_to_seq <= 0 or not self._pending_unsent_ids:
            return 0
        keep_ids: list[int] = []
        keep_texts: list[str] = []
        keep_ts: list[float] = []
        removed = 0
        for sid, txt, ts in zip(
            self._pending_unsent_ids,
            self._pending_unsent_texts,
            self._pending_unsent_timestamps,
        ):
            if sid <= up_to_seq:
                removed += 1
            else:
                keep_ids.append(sid)
                keep_texts.append(txt)
                keep_ts.append(ts)
        if removed:
            self._pending_unsent_ids = keep_ids
            self._pending_unsent_texts = keep_texts
            self._pending_unsent_timestamps = keep_ts
        return removed

    def _clear_unsent_texts(self, *, reason: str) -> None:
        self._pending_unsent_ids.clear()
        self._pending_unsent_texts.clear()
        self._pending_unsent_timestamps.clear()

    def _log_turn_metrics(
        self,
        *,
        turn_id: int,
        outcome: str,
        utterance_ms: float = 0.0,
        asr_lock_wait_ms: float = 0.0,
        asr_rpc_ms: float = 0.0,
        asr_fallback: bool = False,
        llm_ttft_ms: float = 0.0,
        clause_wait_ms: float = 0.0,
        tts_ttfa_ms: float = 0.0,
        e2e_ms: float = 0.0,
    ) -> None:
        logger.info(
            "[session=%s turn=%d] turn_metrics outcome=%s utterance_ms=%.0f "
            "asr_lock_wait_ms=%.1f asr_rpc_ms=%.1f asr_fallback=%s "
            "llm_ttft_ms=%.1f clause_wait_ms=%.1f tts_ttfa_ms=%.1f e2e_ms=%.1f",
            self.session_id,
            turn_id,
            outcome,
            utterance_ms,
            asr_lock_wait_ms,
            asr_rpc_ms,
            asr_fallback,
            llm_ttft_ms,
            clause_wait_ms,
            tts_ttfa_ms,
            e2e_ms,
        )

    def _notify_agent_interruption(
        self,
        prev_turn: SessionTurnSnapshot | None,
        spoken_text: str,
    ) -> None:
        if not spoken_text:
            return
        try:
            if prev_turn and prev_turn.is_proactive and prev_turn.report_id:
                self.agent.record_proactive_interruption(prev_turn.report_id, spoken_text)
            else:
                self.agent.record_interruption(spoken_text)
        except Exception:
            logger.exception("Error recording interruption in DialogueAgent")

    async def _cancel_active_response(
        self,
        *,
        reason: str,
        emit_clear: bool,
        wait_for_cleanup: bool = False,
    ) -> None:
        self._last_cancel_reason = reason
        old_turn_id = self._turn_id
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
        self._turn_id += 1

        if emit_clear:
            await self._emit(
                {
                    "type": "audio_clear",
                    "turn_id": old_turn_id,
                    "new_turn_id": self._turn_id,
                    "reason": reason,
                }
            )

        if self._playback_wait_task and not self._playback_wait_task.done():
            self._playback_wait_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._playback_wait_task
        self._playback_wait_task = None

        old_task = self._response_task
        self._response_task = None
        self._active_turn = None

        if old_task and not old_task.done():
            old_task.cancel()
            if wait_for_cleanup:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.wait_for(asyncio.shield(old_task), timeout=2.0)
            else:
                self._dying_tasks.add(old_task)
                old_task.add_done_callback(self._dying_tasks.discard)

    async def _set_state(self, new_state: DuplexState, *, reason: str) -> None:
        if new_state == self._state:
            return
        prev = self._state
        self._state = new_state
        logger.info(
            "[session=%s turn=%d] state %s->%s reason=%s",
            self.session_id,
            self._turn_id,
            prev.value,
            new_state.value,
            reason,
        )
        if new_state == DuplexState.IDLE:
            self._non_idle_event.clear()
            self._idle_event.set()
        else:
            self._idle_event.clear()
            self._non_idle_event.set()
        await self._emit(
            {
                "type": "state",
                "state": new_state.value,
                "turn_id": self._turn_id,
                "reason": reason,
            }
        )

    async def _emit(self, payload: dict[str, Any]) -> None:
        try:
            await self.on_event(payload)
        except Exception:
            logger.debug("Event callback failed (client may have disconnected)", exc_info=True)

    async def _emit_error(
        self,
        code: str,
        message: str,
        *,
        recoverable: bool = True,
        turn_id: int | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "type": "error",
            "code": code,
            "message": message,
            "recoverable": recoverable,
        }
        if turn_id is not None:
            payload["turn_id"] = turn_id
        await self._emit(payload)

    async def _emit_debug_metrics(self) -> None:
        if self.debug:
            await self._emit({"type": "metrics", "metrics": self.metrics.to_dict()})

    def _append_dialogue_jsonl(
        self,
        *,
        turn_id: int,
        user_text: str,
        assistant_text: str,
        cancelled: bool,
        proactive: bool,
    ) -> None:
        if self._dialogue_file is None:
            return
        if not user_text and not assistant_text:
            return
        entry: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "session_id": self.session_id,
            "turn_id": turn_id,
            "user": user_text,
            "assistant": assistant_text,
            "cancelled": cancelled,
            "proactive": proactive,
        }
        try:
            self._dialogue_file.parent.mkdir(parents=True, exist_ok=True)
            with self._dialogue_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("Failed appending to %s", self._dialogue_file, exc_info=True)

    def _reset_listening_buffers(self) -> None:
        self._listening_epoch += 1
        self._utterance_chunks = []
        self._utterance_samples = 0
        self._utterance_speech_ms = 0.0
        self._silence_ms_since_speech = 0.0
        self._consecutive_turn_complete_steps = 0
        self._asr_partial_accum_ms = 0.0

    def _reset_local_buffers(self) -> None:
        self._chunker.reset()
        self._pre_buffer.clear()
        self._barge_candidate_chunks.clear()
        self._barge_candidate_silence_ms = 0.0
        self._reset_listening_buffers()
        self._speaking_audio_ms = 0.0
        self._consecutive_barge_in_steps = 0

    def _drain_frame_queue(self) -> None:
        while True:
            try:
                self._frame_queue.get_nowait()
                self._frame_queue.task_done()
            except asyncio.QueueEmpty:
                break

    def _drain_proactive_queue(self) -> None:
        self._proactive_generation += 1
        while True:
            try:
                self._proactive_queue.get_nowait()
                self._proactive_queue.task_done()
            except asyncio.QueueEmpty:
                break


__all__ = [
    "AudioCallback",
    "DuplexEngine",
    "EventCallback",
    "LatencyMetrics",
    "SessionTurnSnapshot",
]
