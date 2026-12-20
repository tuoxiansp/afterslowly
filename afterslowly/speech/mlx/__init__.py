"""Apple Silicon MLX speech backends (ASR, Turn Detector, TTS, WSOLA speed stretch).

All ``mlx*`` packages are imported lazily inside backend methods/loaders so this
package can be imported on non-Apple-Silicon / no-MLX hosts without error.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_ASR_MODEL_ID": ("afterslowly.speech.mlx.asr", "DEFAULT_ASR_MODEL_ID"),
    "Qwen3ASRBackend": ("afterslowly.speech.mlx.asr", "Qwen3ASRBackend"),
    "DEFAULT_JEV_MODEL_ID": ("afterslowly.speech.mlx.jev", "DEFAULT_JEV_MODEL_ID"),
    "QwenAudioJevBackend": ("afterslowly.speech.mlx.jev", "QwenAudioJevBackend"),
    "DEFAULT_TTS_MODEL_ID": ("afterslowly.speech.mlx.tts", "DEFAULT_MODEL_ID"),
    "Qwen3TTSBackend": ("afterslowly.speech.mlx.tts", "Qwen3TTSBackend"),
    "SUPPORTED_VOICES": ("afterslowly.speech.mlx.tts", "SUPPORTED_VOICES"),
    "MAX_SPEED": ("afterslowly.speech.mlx.speed_stretch", "MAX_SPEED"),
    "MIN_SPEED": ("afterslowly.speech.mlx.speed_stretch", "MIN_SPEED"),
    "StreamingWSOLA": ("afterslowly.speech.mlx.speed_stretch", "StreamingWSOLA"),
    "clamp_speed": ("afterslowly.speech.mlx.speed_stretch", "clamp_speed"),
    "is_unity_speed": ("afterslowly.speech.mlx.speed_stretch", "is_unity_speed"),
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
    "DEFAULT_ASR_MODEL_ID",
    "DEFAULT_JEV_MODEL_ID",
    "DEFAULT_TTS_MODEL_ID",
    "MAX_SPEED",
    "MIN_SPEED",
    "Qwen3ASRBackend",
    "Qwen3TTSBackend",
    "QwenAudioJevBackend",
    "SUPPORTED_VOICES",
    "StreamingWSOLA",
    "clamp_speed",
    "is_unity_speed",
]
