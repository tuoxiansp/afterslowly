"""Audio I/O and polyphase resampling helpers backed by ``scipy`` and ``soundfile``.

Kept in ``afterslowly.speech`` rather than ``afterslowly.core`` so the core package
remains pure stdlib + ``numpy``.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


def resample_pcm(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality polyphase resampling for 1D float32 mono PCM."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(
            f"Sample rates must be positive, got orig_sr={orig_sr}, target_sr={target_sr}"
        )
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1, dtype=np.float32)
    if orig_sr == target_sr or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    resampled = resample_poly(arr, up, down).astype(np.float32, copy=False)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def load_wav_16k_mono(path: str | Path, target_sr: int = 16000) -> np.ndarray:
    """Read an audio file from disk and return 16 kHz float32 mono PCM."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return resample_pcm(audio, int(sr), target_sr)


def decode_wav_bytes_16k_mono(data: bytes, target_sr: int = 16000) -> np.ndarray:
    """Decode WAV/FLAC/OGG audio bytes and return 16 kHz float32 mono PCM."""
    with io.BytesIO(data) as buf:
        audio, sr = sf.read(buf, dtype="float32", always_2d=False)
    return resample_pcm(audio, int(sr), target_sr)


__all__ = [
    "decode_wav_bytes_16k_mono",
    "load_wav_16k_mono",
    "resample_pcm",
]
