"""Stateful, pitch-preserving streaming WSOLA time-stretcher for 24 kHz TTS PCM.

Implements Waveform Similarity Overlap-Add (Verhelst & Roelands, 1993) in pure
NumPy/SciPy for real-time streaming speech rate control:
- Continuous speed ratio in ``[0.6, 2.0]`` (``> 1.0`` faster, ``< 1.0`` slower).
- Preserves fundamental pitch (F0) and vocal-tract formants (no chipmunk shift).
- Exact zero-overhead passthrough when ``abs(speed - 1.0) < 1e-3`` and no active
  overlap buffer is pending.
- Stateful across streamed chunks of a clause with bounded ~37 ms lookahead,
  smooth ``flush()`` on clause end, and instant ``reset()`` on barge-in cancel.
- Supports live ``set_speed()`` updates mid-clause without boundary clicks.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import correlate

from afterslowly.core.interfaces import TTS_SPEED_MAX, TTS_SPEED_MIN

MIN_SPEED: float = TTS_SPEED_MIN
MAX_SPEED: float = TTS_SPEED_MAX
UNITY_SPEED_TOL: float = 1e-3


def clamp_speed(speed: float) -> float:
    """Clamp a speaking-rate multiplier to ``[MIN_SPEED, MAX_SPEED]``."""
    val = float(speed)
    if not np.isfinite(val):
        return 1.0
    return max(MIN_SPEED, min(MAX_SPEED, val))


def is_unity_speed(speed: float) -> bool:
    """Return True when ``speed`` is effectively 1.0x (exact passthrough)."""
    return abs(float(speed) - 1.0) < UNITY_SPEED_TOL


class StreamingWSOLA:
    """Stateful streaming WSOLA time-stretcher for mono float32 PCM audio."""

    def __init__(
        self,
        sample_rate: int = 24000,
        speed: float = 1.0,
        *,
        window_ms: float = 26.67,
        search_ms: float = 10.0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.sample_rate = int(sample_rate)
        self._speed = clamp_speed(speed)

        # 50% overlap periodic Hann window satisfies exact COLA: w[n] + w[n + H_s] == 1.0
        half_win = max(32, int(round(self.sample_rate * (window_ms / 2000.0))))
        self._hop_s = half_win
        self._window_size = 2 * half_win
        self._search_radius = max(16, int(round(self.sample_rate * (search_ms / 1000.0))))

        idx = np.arange(self._window_size, dtype=np.float32)
        window = (0.5 * (1.0 - np.cos((2.0 * np.pi / self._window_size) * idx))).astype(
            np.float32
        )
        self._win_first = np.ascontiguousarray(window[: self._hop_s])
        self._win_second = np.ascontiguousarray(window[self._hop_s :])

        self._buf: np.ndarray = np.empty(0, dtype=np.float32)
        self._ola_tail: np.ndarray | None = None
        self._ref_template: np.ndarray | None = None
        self._nominal_pos: float = 0.0

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def has_buffered_audio(self) -> bool:
        return self._ola_tail is not None or self._buf.size > 0

    def set_speed(self, speed: float) -> float:
        """Update target speed ratio (safe to call between chunks or clauses)."""
        self._speed = clamp_speed(speed)
        return self._speed

    def reset(self) -> None:
        """Discard all buffered audio and overlap-add state (instant on barge-in)."""
        self._buf = np.empty(0, dtype=np.float32)
        self._ola_tail = None
        self._ref_template = None
        self._nominal_pos = 0.0

    def _find_best_offset(
        self,
        buf: np.ndarray,
        search_lo: int,
        search_hi: int,
        center: int,
    ) -> int:
        """Find grain start index in ``[search_lo, search_hi]`` maximizing NCC with ref."""
        if search_hi <= search_lo or self._ref_template is None:
            return max(search_lo, min(center, search_hi))

        ref = self._ref_template
        ref_energy = float(np.dot(ref, ref))
        if ref_energy < 1e-10:
            # Silence / near-silence: skip cross-correlation and follow nominal hop
            return max(search_lo, min(center, search_hi))

        hop = self._hop_s
        cand = buf[search_lo : search_hi + hop]
        if cand.shape[0] < hop:
            return search_lo

        # Normalized cross-correlation via SciPy correlate + O(N) prefix-sum energy
        num = correlate(cand, ref, mode="valid", method="auto")
        cand_sq = np.empty(cand.shape[0] + 1, dtype=np.float64)
        cand_sq[0] = 0.0
        np.cumsum(np.square(cand, dtype=np.float64), out=cand_sq[1:])
        cand_energy = cand_sq[hop:] - cand_sq[:-hop]

        denom = np.sqrt(np.maximum(cand_energy, 1e-12) * ref_energy) + 1e-6
        ncc = num / denom
        best_lag = int(np.argmax(ncc))
        return search_lo + best_lag

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Ingest a streamed float32 mono PCM chunk and return stretched PCM immediately."""
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.empty(0, dtype=np.float32)

        # Exact zero-overhead passthrough when at 1.0x and no WSOLA state is active
        if is_unity_speed(self._speed) and self._ola_tail is None and self._buf.size == 0:
            return np.ascontiguousarray(arr, dtype=np.float32)

        if self._buf.size == 0:
            self._buf = arr.copy()
        else:
            self._buf = np.concatenate((self._buf, arr))

        out_frames: list[np.ndarray] = []
        hop = self._hop_s
        win_len = self._window_size
        radius = self._search_radius

        # Seed grain 0 untouched for zero initial latency distortion and C1 continuity
        if self._ola_tail is None:
            if self._buf.shape[0] < win_len:
                return np.empty(0, dtype=np.float32)
            g0 = self._buf[:win_len]
            out_frames.append(g0[:hop].copy())
            self._ola_tail = (g0[hop:] * self._win_second).astype(np.float32, copy=False)
            self._ref_template = g0[hop:].copy()
            self._nominal_pos = float(hop) * self._speed

        buf = self._buf
        buf_len = buf.shape[0]

        while True:
            center = int(round(self._nominal_pos))
            search_lo = max(0, center - radius)
            search_hi = center + radius
            if search_hi + win_len > buf_len:
                break

            p = self._find_best_offset(buf, search_lo, search_hi, center)
            grain = buf[p : p + win_len]

            mixed = self._ola_tail + grain[:hop] * self._win_first
            out_frames.append(mixed)

            self._ola_tail = (grain[hop:] * self._win_second).astype(
                np.float32, copy=False
            )
            self._ref_template = grain[hop:].copy()
            self._nominal_pos += float(hop) * self._speed

        # Discard already-consumed input prefix while keeping full search lookback
        drop = max(0, int(round(self._nominal_pos)) - radius)
        if drop > 0:
            if drop >= buf_len:
                self._buf = np.empty(0, dtype=np.float32)
                self._nominal_pos -= float(buf_len)
            else:
                self._buf = buf[drop:].copy()
                self._nominal_pos -= float(drop)

        if not out_frames:
            return np.empty(0, dtype=np.float32)

        out = np.concatenate(out_frames) if len(out_frames) > 1 else out_frames[0]
        np.clip(out, -1.0, 1.0, out=out)
        return np.ascontiguousarray(out, dtype=np.float32)

    def flush(self) -> np.ndarray:
        """Flush buffered tail smoothly at the end of a clause and reset internal state."""
        if self._ola_tail is None:
            if self._buf.size == 0:
                return np.empty(0, dtype=np.float32)
            rem = np.ascontiguousarray(self._buf, dtype=np.float32)
            self.reset()
            return rem

        hop = self._hop_s
        win_len = self._window_size
        radius = self._search_radius
        orig_len = self._buf.shape[0]
        out_frames: list[np.ndarray] = []

        if orig_len > 0 and self._nominal_pos < orig_len:
            padded = np.concatenate(
                (self._buf, np.zeros(win_len + radius + 1, dtype=np.float32))
            )
            while self._nominal_pos < orig_len:
                center = int(round(self._nominal_pos))
                search_lo = max(0, center - radius)
                search_hi = min(center + radius, orig_len)
                p = self._find_best_offset(padded, search_lo, search_hi, center)
                grain = padded[p : p + win_len]

                mixed = self._ola_tail + grain[:hop] * self._win_first
                out_frames.append(mixed)

                self._ola_tail = (grain[hop:] * self._win_second).astype(
                    np.float32, copy=False
                )
                self._ref_template = grain[hop:].copy()
                self._nominal_pos += float(hop) * self._speed

        # Append final Hann-tapered tail (reaches 0 cleanly -> click-free ending)
        if self._ola_tail is not None and np.any(np.abs(self._ola_tail) > 1e-6):
            out_frames.append(self._ola_tail.copy())

        self.reset()

        if not out_frames:
            return np.empty(0, dtype=np.float32)

        out = np.concatenate(out_frames) if len(out_frames) > 1 else out_frames[0]
        np.clip(out, -1.0, 1.0, out=out)
        return np.ascontiguousarray(out, dtype=np.float32)


__all__ = [
    "MAX_SPEED",
    "MIN_SPEED",
    "StreamingWSOLA",
    "UNITY_SPEED_TOL",
    "clamp_speed",
    "is_unity_speed",
]
