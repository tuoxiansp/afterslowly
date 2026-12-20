"""After Slowly speech inference layer (optional Apple Silicon MLX, LAN worker, remote HTTP).

Heavy and optional submodules are resolved lazily on attribute access so importing
``afterslowly.speech`` or ``afterslowly.speech.plugins`` never eagerly loads MLX,
SciPy, SoundFile, or FastAPI.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "decode_wav_bytes_16k_mono": ("afterslowly.speech.audio_io", "decode_wav_bytes_16k_mono"),
    "load_wav_16k_mono": ("afterslowly.speech.audio_io", "load_wav_16k_mono"),
    "resample_pcm": ("afterslowly.speech.audio_io", "resample_pcm"),
    "RemoteHttpASRBackend": ("afterslowly.speech.remote_http", "RemoteHttpASRBackend"),
    "RemoteHttpTTSBackend": ("afterslowly.speech.remote_http", "RemoteHttpTTSBackend"),
    "RemoteHttpTurnDetectorBackend": (
        "afterslowly.speech.remote_http",
        "RemoteHttpTurnDetectorBackend",
    ),
    "create_worker_app": ("afterslowly.speech.worker", "create_worker_app"),
    "run_worker": ("afterslowly.speech.worker", "run_worker"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *_LAZY_EXPORTS.keys()])


__all__ = [
    "RemoteHttpASRBackend",
    "RemoteHttpTTSBackend",
    "RemoteHttpTurnDetectorBackend",
    "create_worker_app",
    "decode_wav_bytes_16k_mono",
    "load_wav_16k_mono",
    "resample_pcm",
    "run_worker",
]
