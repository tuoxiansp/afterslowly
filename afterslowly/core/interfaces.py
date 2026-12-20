"""Shared data types and abstract interfaces for all After Slowly modules.

All audio exchanged across modules uses mono 1D ``numpy.ndarray`` with
``dtype=np.float32`` normalized to ``[-1.0, 1.0]``.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Any, Literal, TypeAlias

import numpy as np

CancelEvent: TypeAlias = asyncio.Event | threading.Event
TextStreamInput: TypeAlias = str | AsyncIterator[str] | Iterator[str]
PluginKind: TypeAlias = Literal["asr", "turn_detector", "tts", "agent", "worker"]
SystemPromptInjectionMode: TypeAlias = Literal["native", "preamble", "none"]
TaskStatus: TypeAlias = Literal["running", "needs_input", "done", "failed", "cancelled"]

TTS_SPEED_MIN: float = 0.6
TTS_SPEED_MAX: float = 2.0


def clamp_tts_speed(speed: float) -> float:
    """Clamp spoken playback speed multiplier to the supported ``[0.6, 2.0]`` range."""
    val = float(speed)
    if not np.isfinite(val):
        return 1.0
    return round(max(TTS_SPEED_MIN, min(TTS_SPEED_MAX, val)), 3)


def is_cancelled(cancel_event: CancelEvent | None) -> bool:
    """Thread-safe cancellation check for ``asyncio.Event`` or ``threading.Event``."""
    return cancel_event is not None and cancel_event.is_set()


class DuplexState(str, Enum):
    """High-level states of the full-duplex voice state machine."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


@dataclass(slots=True)
class AudioFrame:
    """Mono float32 PCM audio frame normalized to [-1.0, 1.0]."""

    samples: np.ndarray
    sample_rate: int = 16000
    timestamp_ms: float = field(default_factory=lambda: time.monotonic() * 1000.0)

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1, dtype=np.float32)
        self.samples = np.ascontiguousarray(arr, dtype=np.float32)

    @property
    def num_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration_ms(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return (self.samples.shape[0] / self.sample_rate) * 1000.0

    @property
    def rms(self) -> float:
        if self.samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(self.samples, dtype=np.float32))))


@dataclass(slots=True)
class ASRResult:
    """Transcript output produced by an :class:`ASRBackend`."""

    text: str
    is_final: bool
    language: str | None = None
    latency_ms: float = 0.0


@dataclass(slots=True)
class JevDecision:
    """Real-time turn-taking & barge-in decision produced by a :class:`TurnDetectorBackend`."""

    turn_complete_prob: float
    barge_in_prob: float
    speech_prob: float
    is_backchannel: bool = False
    raw_scores: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0


TurnDecision: TypeAlias = JevDecision


@dataclass(frozen=True, slots=True)
class AvailabilityResult:
    """Outcome of probing whether a plugin can run in the current environment."""

    available: bool
    reason: str | None = None
    hint: str | None = None


@dataclass(frozen=True, slots=True)
class PluginDescriptor:
    """Declarative registration contract for a pluggable pipeline backend."""

    kind: PluginKind
    plugin_id: str
    display_name: str
    factory: Callable[[dict[str, Any]], Any]
    platforms: tuple[str, ...] = ("any",)
    config_schema: type[Any] | None = None
    is_available: Callable[[], AvailabilityResult] | None = None
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ASRCapabilities:
    """Capability flags for an :class:`ASRBackend` implementation."""

    supports_streaming: bool = True
    supports_language_hint: bool = True
    internal_empty_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "supports_streaming": self.supports_streaming,
            "supports_language_hint": self.supports_language_hint,
            "internal_empty_fallback": self.internal_empty_fallback,
        }


@dataclass(frozen=True, slots=True)
class TurnDetectorCapabilities:
    """Capability flags for a :class:`TurnDetectorBackend` (:class:`JevBackend`)."""

    supports_turn_completion: bool = True
    supports_backchannel_filter: bool = True
    supports_barge_in: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "supports_turn_completion": self.supports_turn_completion,
            "supports_backchannel_filter": self.supports_backchannel_filter,
            "supports_barge_in": self.supports_barge_in,
        }


@dataclass(frozen=True, slots=True)
class TTSCapabilities:
    """Capability flags for a :class:`TTSBackend` implementation."""

    supports_streaming_input: bool = True
    supports_speed: bool = True
    supported_voices: tuple[str, ...] = ()
    sample_rate: int = 24000

    def to_dict(self) -> dict[str, Any]:
        return {
            "supports_streaming_input": self.supports_streaming_input,
            "supports_speed": self.supports_speed,
            "supported_voices": list(self.supported_voices),
            "sample_rate": self.sample_rate,
        }


@dataclass(frozen=True, slots=True)
class AgentCapabilities:
    """Explicit required vs optional capability contract for a :class:`DialogueAgent`.

    Core (required / soft-degradable) capabilities:
    - ``incremental_streaming``: emits incremental chunks before final for low TTFA.
    - ``cooperative_cancel``: stops promptly when ``cancel_event`` is set.
    - ``multi_turn_state``: preserves context across turns and resets cleanly.

    Optional capabilities (runtime degrades cleanly when False / ``"none"``):
    - ``system_prompt_injection``: ``"native"``, ``"preamble"``, or ``"none"``.
    - ``interruption_context``: accepts :meth:`DialogueAgent.record_interruption`.
    - ``silent_skip``: suppresses audio via ``[SILENT]`` / ``last_stop_reason == "silent"``.
    - ``proactive_reports``: yields unsolicited :class:`ProactiveReport` items.
    - ``session_persistence``: persists and resumes conversation threads across restarts.
    - ``tool_access``: executes local/web/MCP tools during turns.
    - ``async_delegation``: dispatches non-blocking background subagents.
    """

    # Required / core full-duplex contract
    incremental_streaming: bool = True
    cooperative_cancel: bool = True
    multi_turn_state: bool = True

    # Optional enhancements
    system_prompt_injection: SystemPromptInjectionMode = "native"
    interruption_context: bool = False
    silent_skip: bool = False
    proactive_reports: bool = False
    session_persistence: bool = False
    tool_access: bool = False
    async_delegation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "incremental_streaming": self.incremental_streaming,
            "cooperative_cancel": self.cooperative_cancel,
            "multi_turn_state": self.multi_turn_state,
            "system_prompt_injection": self.system_prompt_injection,
            "interruption_context": self.interruption_context,
            "silent_skip": self.silent_skip,
            "proactive_reports": self.proactive_reports,
            "session_persistence": self.session_persistence,
            "tool_access": self.tool_access,
            "async_delegation": self.async_delegation,
        }


@dataclass(slots=True)
class TTSChunk:
    """Synthesized PCM audio chunk yielded by a :class:`TTSBackend`."""

    samples: np.ndarray
    sample_rate: int
    is_final: bool = False
    latency_ms: float = 0.0
    text_segment: str | None = None
    clause_index: int | None = None
    is_clause_start: bool | None = None
    is_clause_end: bool | None = None

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1, dtype=np.float32)
        self.samples = np.ascontiguousarray(arr, dtype=np.float32)

    @property
    def duration_ms(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return (self.samples.shape[0] / self.sample_rate) * 1000.0


@dataclass(slots=True)
class AgentChunk:
    """Incremental text chunk yielded by a :class:`DialogueAgent`."""

    text: str
    is_final: bool = False
    latency_ms: float = 0.0


ProactiveStreamFactory: TypeAlias = Callable[
    [CancelEvent | None], AsyncIterator[AgentChunk]
]


@dataclass(slots=True)
class ProactiveReport:
    """Unsolicited report pushed by a background subagent or coordinator wake-up.

    Provide either ``text`` (complete spoken summary) or ``stream_factory``
    (callable taking ``cancel_event: CancelEvent | None`` and returning an
    ``AsyncIterator[AgentChunk]``). When both are set, ``stream_factory`` is used.
    """

    report_id: str
    source: str = "subagent"
    title: str | None = None
    text: str | None = None
    stream_factory: ProactiveStreamFactory | None = None
    priority: int = 0
    created_at: float = field(default_factory=time.monotonic)


@dataclass(slots=True)
class TaskUpdate:
    """Lifecycle update emitted by a :class:`WorkerBackend` or :class:`DialogueAgent`."""

    task_id: str
    title: str
    status: TaskStatus
    summary: str | None = None


class ASRBackend(ABC):
    """Abstract interface for streaming/utterance ASR backends."""

    model_id: str = ""
    sample_rate: int = 16000
    supports_streaming: bool = True

    @property
    def capabilities(self) -> ASRCapabilities:
        return ASRCapabilities(supports_streaming=self.supports_streaming)

    def _get_worker_executor(self) -> ThreadPoolExecutor:
        """Return a dedicated single-thread executor pinning device inference streams."""
        ex = getattr(self, "_worker_executor", None)
        if ex is None:
            ex = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"asr-{id(self) & 0xFFFF:x}",
            )
            self._worker_executor = ex
        return ex

    @property
    def is_loaded(self) -> bool:
        return bool(getattr(self, "_loaded", False))

    @abstractmethod
    def load(self) -> None:
        """Load ASR model weights and warm up inference resources."""

    async def aload(self) -> None:
        """Load ASR model on its pinned worker thread."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._get_worker_executor(), self.load)

    @abstractmethod
    def transcribe(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> ASRResult:
        """Stateless one-shot transcription of a full utterance buffer (is_final=True)."""

    @abstractmethod
    def transcribe_chunk(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        is_final: bool = False,
        language: str | None = None,
    ) -> ASRResult:
        """Incremental streaming transcription.

        Appends ``pcm_16k`` to the backend's internal utterance buffer and returns
        the latest transcript hypothesis (``is_final`` echoes whether the utterance
        is finalized). Call :meth:`reset` before starting a new utterance.
        """

    @abstractmethod
    def reset(self) -> None:
        """Clear internal streaming audio buffer and hypothesis state."""

    async def areset(self) -> None:
        """Reset ASR streaming state on its pinned worker thread."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._get_worker_executor(), self.reset)

    async def atranscribe(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> ASRResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._get_worker_executor(),
            lambda: self.transcribe(pcm_16k, sample_rate=sample_rate, language=language),
        )

    async def atranscribe_chunk(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        is_final: bool = False,
        language: str | None = None,
    ) -> ASRResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._get_worker_executor(),
            lambda: self.transcribe_chunk(
                pcm_16k, sample_rate=sample_rate, is_final=is_final, language=language
            ),
        )


class JevBackend(ABC):
    """Abstract interface for streaming audio turn-taking & barge-in backends."""

    model_id: str = ""
    sample_rate: int = 16000
    step_ms: int = 160

    @property
    def capabilities(self) -> TurnDetectorCapabilities:
        return TurnDetectorCapabilities()

    def _get_worker_executor(self) -> ThreadPoolExecutor:
        """Return a dedicated single-thread executor pinning device inference streams."""
        ex = getattr(self, "_worker_executor", None)
        if ex is None:
            ex = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"jev-{id(self) & 0xFFFF:x}",
            )
            self._worker_executor = ex
        return ex

    @property
    def is_loaded(self) -> bool:
        return bool(getattr(self, "_loaded", False))

    @abstractmethod
    def load(self) -> None:
        """Load turn-detector weights and initialize streaming inference state."""

    async def aload(self) -> None:
        """Load turn-detector model on its pinned worker thread."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._get_worker_executor(), self.load)

    @abstractmethod
    def step(
        self,
        pcm_16k_chunk: np.ndarray,
        assistant_speaking: bool = False,
    ) -> JevDecision:
        """Ingest one streaming 16kHz float32 mono chunk (nominally ``step_ms`` ms)
        and return calibrated turn-completion / barge-in / speech probabilities.

        When ``assistant_speaking=True``, evaluate whether incoming speech is a
        genuine user interruption (``barge_in_prob``) vs. passive backchannel
        (``is_backchannel=True``) or noise.
        When ``assistant_speaking=False``, evaluate ``speech_prob`` and
        ``turn_complete_prob`` to detect when the user has finished their turn.
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset streaming KV cache / rolling audio history for a fresh turn or session."""

    def snapshot_state(self) -> Any:
        """Capture an opaque per-stream state snapshot for multi-stream multiplexing.

        Stateless turn detectors may inherit this default returning ``None``.
        Stateful streaming models should override this together with
        :meth:`restore_state` so workers never need private attribute reflection.
        """
        return None

    def restore_state(self, snapshot: Any) -> None:
        """Restore per-stream state previously returned by :meth:`snapshot_state`.

        When ``snapshot`` is ``None``, resets the detector to a clean initial state.
        """
        if snapshot is None:
            self.reset()

    async def areset(self) -> None:
        """Reset turn-detector streaming state on its pinned worker thread."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._get_worker_executor(), self.reset)

    async def astep(
        self,
        pcm_16k_chunk: np.ndarray,
        assistant_speaking: bool = False,
    ) -> JevDecision:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._get_worker_executor(),
            lambda: self.step(pcm_16k_chunk, assistant_speaking),
        )


TurnDetectorBackend: TypeAlias = JevBackend


class TTSBackend(ABC):
    """Abstract interface for low-latency streaming TTS backends."""

    model_id: str = ""
    sample_rate: int = 24000

    @property
    def capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(sample_rate=self.sample_rate)

    @property
    def is_loaded(self) -> bool:
        return bool(getattr(self, "_loaded", False))

    @abstractmethod
    def load(self) -> None:
        """Load TTS model weights and warm up synthesis."""

    @abstractmethod
    def synthesize_stream(
        self,
        text_input: TextStreamInput,
        cancel_event: CancelEvent | None = None,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[TTSChunk]:
        """Stream synthesized ``TTSChunk`` audio for a string or text iterator.

        Implement as an async generator (``async def synthesize_stream(...)``
        yielding ``TTSChunk``). Must check ``is_cancelled(cancel_event)``
        frequently and abort immediately without corrupting internal state.
        ``speed`` is an optional pitch-preserving speaking-rate multiplier in
        ``[0.6, 2.0]`` (``1.0`` = normal speed; ``None`` uses backend default).
        """

    def reset(self) -> None:
        """Optional hook to clear any per-turn synthesis state."""


class DialogueAgent(ABC):
    """Abstract interface for pluggable streaming dialogue agents."""

    model_id: str = ""
    last_stop_reason: str | None = None

    @property
    def capabilities(self) -> AgentCapabilities:
        """Declare required and optional runtime capabilities supported by this agent."""
        return AgentCapabilities()

    @property
    def is_loaded(self) -> bool:
        return bool(getattr(self, "_loaded", False))

    @abstractmethod
    async def start(self) -> None:
        """Initialize agent client / verify CLI or SDK readiness."""

    async def load(self) -> None:
        """Alias for :meth:`start` so all backends share a uniform lifecycle."""
        await self.start()

    async def health_check(self) -> AvailabilityResult:
        """Verify agent readiness (override for active connectivity/auth probes)."""
        if self.is_loaded:
            return AvailabilityResult(available=True)
        return AvailabilityResult(available=False, reason="agent_not_loaded")

    async def close(self) -> None:
        """Optional cleanup hook called on server shutdown."""

    @abstractmethod
    def chat_stream(
        self,
        user_text: str,
        cancel_event: CancelEvent | None = None,
    ) -> AsyncIterator[AgentChunk]:
        """Stream incremental reply chunks for ``user_text``.

        Implement as an async generator (``async def chat_stream(...)``
        yielding ``AgentChunk``). Must abort promptly when
        ``is_cancelled(cancel_event)`` becomes True.
        """

    def set_next_turn_source(self, source: str) -> None:
        """Optional hook tagging the trigger source for the next turn (e.g. ``turn_complete``)."""

    def set_next_turn_sent_callback(self, callback: Callable[[], None] | None) -> None:
        """Optional hook invoked before ``chat_stream`` so an agent can signal
        the exact moment the outgoing user turn has been dispatched upstream.
        """

    def record_interruption(self, spoken_text: str) -> None:
        """Optional hook called when the assistant is interrupted mid-reply so
        conversation history records only what the user actually heard.
        """

    def proactive_reports(self) -> AsyncIterator[ProactiveReport] | None:
        """Optional async iterator yielding unsolicited :class:`ProactiveReport`
        items when background subagents finish or need user input.

        Backends that do not emit unsolicited reports return ``None``.
        """
        return None

    def task_updates(self) -> AsyncIterator[TaskUpdate] | None:
        """Optional async iterator yielding :class:`TaskUpdate` lifecycle events
        for agent-managed background tasks.

        Backends that do not emit task updates return ``None``.
        """
        return None

    def record_proactive_interruption(self, report_id: str, spoken_text: str) -> None:
        """Optional hook called when the user barges into a proactive report."""
        self.record_interruption(spoken_text)

    @abstractmethod
    def reset_history(self) -> None:
        """Clear multi-turn conversation history for a fresh session."""

    async def areset_history(self) -> None:
        """Async hook to clear/rotate multi-turn conversation history."""
        self.reset_history()


class WorkerBackend(ABC):
    """Abstract interface for asynchronous background execution workers."""

    @abstractmethod
    async def submit(
        self,
        task_id: str,
        prompt: str,
        *,
        cwd: str | None = None,
    ) -> None:
        """Submit a new task, or append follow-up input if ``task_id`` is ``needs_input``."""

    @abstractmethod
    async def cancel(self, task_id: str) -> bool:
        """Cancel ``task_id``. Return ``True`` if an active task was cancelled."""

    @abstractmethod
    def updates(self) -> AsyncIterator[TaskUpdate]:
        """Return an async iterator yielding :class:`TaskUpdate` lifecycle events."""

    async def close(self) -> None:
        """Optional cleanup hook called on runtime shutdown."""


__all__ = [
    "ASRBackend",
    "ASRCapabilities",
    "ASRResult",
    "AgentCapabilities",
    "AgentChunk",
    "AudioFrame",
    "AvailabilityResult",
    "CancelEvent",
    "DialogueAgent",
    "DuplexState",
    "JevBackend",
    "JevDecision",
    "PluginDescriptor",
    "PluginKind",
    "ProactiveReport",
    "ProactiveStreamFactory",
    "SystemPromptInjectionMode",
    "TTSBackend",
    "TTSCapabilities",
    "TTSChunk",
    "TTS_SPEED_MAX",
    "TTS_SPEED_MIN",
    "TaskStatus",
    "TaskUpdate",
    "TextStreamInput",
    "TurnDecision",
    "TurnDetectorBackend",
    "TurnDetectorCapabilities",
    "WorkerBackend",
    "clamp_tts_speed",
    "is_cancelled",
]
