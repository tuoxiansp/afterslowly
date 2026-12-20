"""Pure-numpy PCM conversion, framing, loudness, and bilingual clause-chunking helpers.

Heavy audio I/O and resampling (``scipy``, ``soundfile``) intentionally live in
``afterslowly.speech.audio_io`` so ``afterslowly.core`` stays minimal.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
import math
import re

import numpy as np

from afterslowly.core.spoken_text_filter import (
    StreamingSpokenTextCleaner,
    clean_spoken_text,
    has_speakable_text,
)


def pcm16_bytes_to_float32(data: bytes) -> np.ndarray:
    """Convert little-endian signed 16-bit PCM bytes to float32 in [-1.0, 1.0]."""
    if not data:
        return np.empty(0, dtype=np.float32)
    usable_len = len(data) - (len(data) % 2)
    if usable_len <= 0:
        return np.empty(0, dtype=np.float32)
    pcm_i16 = np.frombuffer(data[:usable_len], dtype="<i2")
    return np.ascontiguousarray(pcm_i16.astype(np.float32) / 32768.0, dtype=np.float32)


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    """Convert float32 PCM samples in [-1.0, 1.0] to little-endian signed 16-bit bytes."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return b""
    clipped = np.clip(arr, -1.0, 1.0)
    pcm_i16 = (clipped * 32767.0).astype("<i2")
    return pcm_i16.tobytes()


def compute_rms(samples: np.ndarray) -> float:
    """Return root-mean-square amplitude of a 1D PCM array."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr, dtype=np.float32))))


def compute_dbfs(samples: np.ndarray, floor_db: float = -80.0) -> float:
    """Return loudness in dBFS clamped to ``[floor_db, 0.0]``."""
    rms = compute_rms(samples)
    if rms <= 1e-9:
        return floor_db
    return max(floor_db, min(0.0, 20.0 * math.log10(rms)))


class FrameChunker:
    """Accumulates arbitrary-sized PCM chunks and yields fixed-size frames."""

    def __init__(self, frame_samples: int) -> None:
        if frame_samples <= 0:
            raise ValueError("frame_samples must be positive")
        self.frame_samples = frame_samples
        self._buf = np.empty(0, dtype=np.float32)

    def push(self, samples: np.ndarray) -> list[np.ndarray]:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1, dtype=np.float32)
        if arr.size == 0:
            return []
        if self._buf.size > 0:
            self._buf = np.concatenate([self._buf, arr])
        else:
            self._buf = arr.copy()

        frames: list[np.ndarray] = []
        offset = 0
        total = self._buf.shape[0]
        while total - offset >= self.frame_samples:
            frames.append(
                np.ascontiguousarray(self._buf[offset : offset + self.frame_samples])
            )
            offset += self.frame_samples
        self._buf = (
            self._buf[offset:].copy()
            if offset < total
            else np.empty(0, dtype=np.float32)
        )
        return frames

    def flush(self, pad_zeros: bool = False) -> np.ndarray | None:
        if self._buf.size == 0:
            return None
        rem = self._buf
        self._buf = np.empty(0, dtype=np.float32)
        if pad_zeros and rem.shape[0] < self.frame_samples:
            padded = np.zeros(self.frame_samples, dtype=np.float32)
            padded[: rem.shape[0]] = rem
            return padded
        return np.ascontiguousarray(rem)

    def reset(self) -> None:
        self._buf = np.empty(0, dtype=np.float32)


_STRONG_BREAK_RE = re.compile(r"[。！？!?\n]+")
# Match English sentence period only when followed by whitespace or end (not decimals like 3.14)
_EN_PERIOD_RE = re.compile(r"\.(?=\s|$)")
# Fallback clause/pause boundaries used ONLY when an unpunctuated run-on utterance hits clause_max_chars
_HARD_CEILING_BREAK_RE = re.compile(r"[，、；;：:—…]+|(?<!\d),+|,+(?!\d)")


def clean_for_tts(text: str) -> str:
    """Normalize LLM output to clean plain spoken text for TTS."""
    return clean_spoken_text(text)


class ClauseChunker:
    """Incremental bilingual sentence splitter for low-latency TTS streaming.

    Splits on complete sentence boundaries (``。``, ``！``, ``？``, ``.``, ``!``,
    ``?``, and explicit line breaks ``\\n``) rather than splitting mid-sentence at
    commas (``，``, ``,``). Only falls back to commas, soft pauses, or whitespace
    when an unpunctuated run-on utterance reaches ``clause_max_chars``.
    When ``clean_markdown=True``, runs :class:`StreamingSpokenTextCleaner` once on
    incoming deltas; when upstream has already filtered the text, pass
    ``clean_markdown=False`` to avoid redundant filtering.
    """

    def __init__(
        self,
        *,
        first_clause_min_chars: int = 6,
        clause_min_chars: int = 12,
        clause_max_chars: int = 80,
        clean_markdown: bool = True,
    ) -> None:
        self.first_clause_min_chars = first_clause_min_chars
        self.clause_min_chars = clause_min_chars
        self.clause_max_chars = clause_max_chars
        self._clean_markdown = clean_markdown
        self._cleaner = (
            StreamingSpokenTextCleaner(enabled=clean_markdown)
            if clean_markdown
            else None
        )
        self._buffer = ""
        self._emitted_count = 0

    @staticmethod
    def _normalize_clause(raw: str) -> str:
        return re.sub(r"\s+", " ", raw).strip()

    def push(self, delta: str) -> list[str]:
        if not delta:
            return []
        cleaned_delta = self._cleaner.push(delta) if self._cleaner is not None else delta
        if not cleaned_delta:
            return []
        if not self._buffer:
            cleaned_delta = cleaned_delta.lstrip()
            if not cleaned_delta:
                return []
        self._buffer += cleaned_delta
        clauses: list[str] = []

        while True:
            split_idx = self._find_split_index()
            if split_idx is None:
                break
            raw = self._buffer[:split_idx]
            self._buffer = self._buffer[split_idx:].lstrip()
            cleaned = self._normalize_clause(raw)
            if cleaned and has_speakable_text(cleaned):
                clauses.append(cleaned)
                self._emitted_count += 1

        return clauses

    def flush(self) -> list[str]:
        if self._cleaner is not None:
            tail = self._cleaner.flush()
            if tail:
                if not self._buffer:
                    tail = tail.lstrip()
                self._buffer += tail
        clauses: list[str] = []
        while True:
            split_idx = self._find_split_index()
            if split_idx is None:
                break
            raw = self._buffer[:split_idx]
            self._buffer = self._buffer[split_idx:].lstrip()
            cleaned = self._normalize_clause(raw)
            if cleaned and has_speakable_text(cleaned):
                clauses.append(cleaned)
                self._emitted_count += 1

        raw = self._buffer
        self._buffer = ""
        cleaned = self._normalize_clause(raw)
        if cleaned and has_speakable_text(cleaned):
            clauses.append(cleaned)
            self._emitted_count += 1
        return clauses

    def reset(self) -> None:
        self._cleaner = (
            StreamingSpokenTextCleaner(enabled=self._clean_markdown)
            if self._clean_markdown
            else None
        )
        self._buffer = ""
        self._emitted_count = 0

    def _find_split_index(self) -> int | None:
        buf = self._buffer
        if not buf:
            return None
        min_chars = (
            self.first_clause_min_chars
            if self._emitted_count == 0
            else self.clause_min_chars
        )

        # 1. Complete sentence-ending punctuation and explicit line breaks (flush even if short)
        earliest: int | None = None
        for pattern, min_end in (
            (_STRONG_BREAK_RE, 2),
            (_EN_PERIOD_RE, 3),
        ):
            for m in pattern.finditer(buf):
                if m.end() >= min_end:
                    if earliest is None or m.end() < earliest:
                        earliest = m.end()
                    break
        if earliest is not None:
            return earliest

        # 2. Hard ceiling so very long unpunctuated output doesn't stall TTS
        if len(buf) >= self.clause_max_chars:
            window = buf[: self.clause_max_chars]
            last_pause: int | None = None
            for m in _HARD_CEILING_BREAK_RE.finditer(window):
                if m.end() >= min_chars:
                    last_pause = m.end()
            if last_pause is not None:
                return last_pause
            # Prefer splitting on the last whitespace if English, else hard cut
            ws = buf.rfind(" ", min_chars, self.clause_max_chars)
            if ws != -1:
                return ws + 1
            return self.clause_max_chars

        return None


class PreChunkedTextStream:
    """``AsyncIterator[str]`` wrapper marking an already-chunked TTS clause stream.

    TTS backends check ``getattr(text_input, "pre_chunked", False)`` so upstream
    clauses (e.g. from ``DuplexEngine``'s ``ClauseChunker``) are synthesized
    immediately without a second buffering pass or unpunctuated-line gluing.
    """

    pre_chunked: bool = True

    def __init__(self, inner: AsyncIterator[str]) -> None:
        self._inner = inner

    def __aiter__(self) -> PreChunkedTextStream:
        return self

    async def __anext__(self) -> str:
        return await self._inner.__anext__()

    async def aclose(self) -> None:
        close_fn = getattr(self._inner, "aclose", None)
        if close_fn is not None:
            await close_fn()


__all__ = [
    "ClauseChunker",
    "FrameChunker",
    "PreChunkedTextStream",
    "clean_for_tts",
    "compute_dbfs",
    "compute_rms",
    "float32_to_pcm16_bytes",
    "pcm16_bytes_to_float32",
]
