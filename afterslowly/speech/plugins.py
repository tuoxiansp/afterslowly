"""Entry-point plugin descriptors for After Slowly speech backends.

All 6 built-in speech descriptors (Apple Silicon MLX local backends + LAN
``remote-http`` thin adapters) are declared in ``pyproject.toml`` under
``[project.entry-points."afterslowly.{asr,turn_detector,tts}"]``.

Every backend implementation and optional heavy dependency (``mlx*``, ``httpx``)
is imported lazily inside factory functions so plugin discovery and availability
probing work cleanly on any OS/hardware configuration.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from afterslowly.core.interfaces import AvailabilityResult, PluginDescriptor


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _filter_kwargs(cfg: dict[str, Any], allowed: set[str]) -> dict[str, Any]:
    return {k: v for k, v in cfg.items() if k in allowed and v is not None}


def _check_mlx_module(pkg: str, install_hint: str) -> AvailabilityResult:
    if not _module_available("mlx"):
        return AvailabilityResult(
            available=False,
            reason="missing_dependency",
            hint=f"MLX is required (Apple Silicon macOS). {install_hint}",
        )
    if not _module_available(pkg):
        return AvailabilityResult(
            available=False,
            reason="missing_dependency",
            hint=install_hint,
        )
    return AvailabilityResult(available=True)


def _check_remote_http_available() -> AvailabilityResult:
    if not _module_available("httpx"):
        return AvailabilityResult(
            available=False,
            reason="missing_dependency",
            hint="Install httpx to use the remote-http speech worker adapter.",
        )
    return AvailabilityResult(available=True)


def _normalize_remote_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    mapped = dict(cfg)
    if "remote_url" in mapped and "base_url" not in mapped:
        mapped["base_url"] = mapped["remote_url"]
    if "remote_timeout_s" in mapped and "timeout_s" not in mapped:
        mapped["timeout_s"] = mapped["remote_timeout_s"]
    if "remote_token_env" in mapped and "token_env" not in mapped:
        mapped["token_env"] = mapped["remote_token_env"]
    return mapped


# ---------------------------------------------------------------------------
# Lazy backend factories
# ---------------------------------------------------------------------------


def _create_qwen3_mlx_asr(cfg: dict[str, Any]) -> Any:
    mod = importlib.import_module("afterslowly.speech.mlx.asr")
    kwargs = _filter_kwargs(
        cfg,
        {
            "model_id",
            "dtype",
            "chunk_size_sec",
            "max_context_sec",
            "unfixed_chunk_num",
            "unfixed_token_num",
            "context",
            "default_language",
            "language",
            "warmup",
            "reuse_window_prefix",
            "commit_at_silence",
            "silence_rms_floor",
        },
    )
    return mod.Qwen3ASRBackend(**kwargs)


def _create_remote_http_asr(cfg: dict[str, Any]) -> Any:
    mod = importlib.import_module("afterslowly.speech.remote_http")
    mapped = _normalize_remote_cfg(cfg)
    kwargs = _filter_kwargs(
        mapped,
        {
            "base_url",
            "timeout_s",
            "token",
            "token_env",
            "language",
            "max_buffer_seconds",
            "silence_rms_floor",
            "async_client",
            "sync_client",
            "transport",
            "sync_transport",
        },
    )
    return mod.RemoteHttpASRBackend(**kwargs)


def _create_qwen_jev_mlx(cfg: dict[str, Any]) -> Any:
    mod = importlib.import_module("afterslowly.speech.mlx.jev")
    kwargs = _filter_kwargs(
        cfg,
        {
            "model_id",
            "dtype",
            "quantize_bits",
            "local_files_only",
            "rms_gate",
            "vad_speech_threshold",
            "min_turn_speech_chunks",
            "max_turn_audio_seconds",
            "max_barge_in_audio_seconds",
            "turn_eval_every_speech_chunks",
            "backchannel_noul_threshold",
            "non_speech_choice_threshold",
            "use_barge_in_choice_fusion",
            "warmup",
        },
    )
    return mod.QwenAudioJevBackend(**kwargs)


def _create_remote_http_turn_detector(cfg: dict[str, Any]) -> Any:
    mod = importlib.import_module("afterslowly.speech.remote_http")
    mapped = _normalize_remote_cfg(cfg)
    kwargs = _filter_kwargs(
        mapped,
        {
            "base_url",
            "timeout_s",
            "token",
            "token_env",
            "stream_id",
            "rms_gate",
            "vad_speech_threshold",
            "async_client",
            "sync_client",
            "transport",
            "sync_transport",
        },
    )
    return mod.RemoteHttpTurnDetectorBackend(**kwargs)


def _create_qwen3_mlx_tts(cfg: dict[str, Any]) -> Any:
    mod = importlib.import_module("afterslowly.speech.mlx.tts")
    kwargs = _filter_kwargs(
        cfg,
        {
            "model_id",
            "voice",
            "language",
            "instruct",
            "speed",
            "first_chunk_tokens",
            "stream_chunk_tokens",
            "temperature",
            "top_k",
            "top_p",
            "repetition_penalty",
            "max_tokens",
            "warmup",
            "mlx_cache_limit_mb",
        },
    )
    return mod.Qwen3TTSBackend(**kwargs)


def _create_remote_http_tts(cfg: dict[str, Any]) -> Any:
    mod = importlib.import_module("afterslowly.speech.remote_http")
    mapped = _normalize_remote_cfg(cfg)
    kwargs = _filter_kwargs(
        mapped,
        {
            "base_url",
            "timeout_s",
            "token",
            "token_env",
            "voice",
            "language",
            "speed",
            "async_client",
            "sync_client",
            "transport",
            "sync_transport",
        },
    )
    return mod.RemoteHttpTTSBackend(**kwargs)


# ---------------------------------------------------------------------------
# Entry-point 0-arg descriptor callables (see pyproject.toml)
# ---------------------------------------------------------------------------


def qwen3_mlx_asr_descriptor() -> PluginDescriptor:
    return PluginDescriptor(
        kind="asr",
        plugin_id="qwen3-mlx",
        display_name="Qwen3-ASR-0.6B (MLX)",
        factory=_create_qwen3_mlx_asr,
        platforms=("darwin-arm64",),
        is_available=lambda: _check_mlx_module(
            "mlx_qwen3_asr",
            "Install Apple Silicon extra (`uv sync --extra mlx` / `mlx-qwen3-asr`).",
        ),
        aliases=("qwen3", "mlx-qwen3-asr"),
    )


def remote_http_asr_descriptor() -> PluginDescriptor:
    return PluginDescriptor(
        kind="asr",
        plugin_id="remote-http",
        display_name="Remote Inference Worker ASR (HTTP)",
        factory=_create_remote_http_asr,
        platforms=("any",),
        is_available=_check_remote_http_available,
        aliases=("remote", "http"),
    )


def qwen_jev_mlx_descriptor() -> PluginDescriptor:
    return PluginDescriptor(
        kind="turn_detector",
        plugin_id="qwen-jev-mlx",
        display_name="Qwen-Audio-3.1-Jev-Tiny (MLX)",
        factory=_create_qwen_jev_mlx,
        platforms=("darwin-arm64",),
        is_available=lambda: _check_mlx_module(
            "mlx_qwen_audio_jev",
            "Install Apple Silicon extra (`uv sync --extra mlx` / `mlx-qwen-audio-jev`).",
        ),
        aliases=("jev", "qwen-jev"),
    )


def remote_http_turn_detector_descriptor() -> PluginDescriptor:
    return PluginDescriptor(
        kind="turn_detector",
        plugin_id="remote-http",
        display_name="Remote Inference Worker Turn Detector (HTTP)",
        factory=_create_remote_http_turn_detector,
        platforms=("any",),
        is_available=_check_remote_http_available,
        aliases=("remote", "http"),
    )


def qwen3_mlx_tts_descriptor() -> PluginDescriptor:
    return PluginDescriptor(
        kind="tts",
        plugin_id="qwen3-mlx",
        display_name="Qwen3-TTS-0.6B (MLX)",
        factory=_create_qwen3_mlx_tts,
        platforms=("darwin-arm64",),
        is_available=lambda: _check_mlx_module(
            "mlx_audio",
            "Install Apple Silicon extra (`uv sync --extra mlx` / `mlx-audio`).",
        ),
        aliases=("qwen3", "mlx-qwen3-tts"),
    )


def remote_http_tts_descriptor() -> PluginDescriptor:
    return PluginDescriptor(
        kind="tts",
        plugin_id="remote-http",
        display_name="Remote Inference Worker TTS (HTTP)",
        factory=_create_remote_http_tts,
        platforms=("any",),
        is_available=_check_remote_http_available,
        aliases=("remote", "http"),
    )


__all__ = [
    "qwen3_mlx_asr_descriptor",
    "qwen3_mlx_tts_descriptor",
    "qwen_jev_mlx_descriptor",
    "remote_http_asr_descriptor",
    "remote_http_tts_descriptor",
    "remote_http_turn_detector_descriptor",
]
