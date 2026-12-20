"""Local Apple Silicon MLX backend for Qwen3-ASR-0.6B."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from afterslowly.core.audio_utils import compute_rms
from afterslowly.core.interfaces import ASRBackend, ASRCapabilities, ASRResult
from afterslowly.speech.audio_io import resample_pcm

logger = logging.getLogger(__name__)

DEFAULT_ASR_MODEL_ID = "mlx-community/Qwen3-ASR-0.6B-8bit"
DEFAULT_ASR_CHUNK_SEC = 0.32
DEFAULT_ASR_MAX_CONTEXT_SEC = 30.0
DEFAULT_UNFIXED_CHUNK_NUM = 3
DEFAULT_UNFIXED_TOKEN_NUM = 5


def _resolve_mlx_dtype(dtype_name: str) -> Any:
    import mlx.core as mx

    key = dtype_name.strip().lower()
    mapping = {
        "float16": mx.float16,
        "fp16": mx.float16,
        "bfloat16": mx.bfloat16,
        "bf16": mx.bfloat16,
        "float32": mx.float32,
        "fp32": mx.float32,
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported MLX dtype {dtype_name!r}; expected one of {sorted(mapping)}"
        )
    return mapping[key]


def _resolve_cached_snapshot(model_id: str) -> str | None:
    """Return a local model directory without network calls if already cached."""
    local_path = Path(model_id)
    if local_path.exists() and (local_path / "config.json").exists():
        return str(local_path)

    try:
        from huggingface_hub import snapshot_download

        cached = snapshot_download(
            repo_id=model_id,
            local_files_only=True,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
        )
        cached_path = Path(cached)
        if (cached_path / "config.json").exists() and any(
            cached_path.glob("*.safetensors")
        ):
            return str(cached_path)
    except Exception:
        return None
    return None


def _normalize_language_input(language: str | None) -> str | None:
    if language is None:
        return None
    cleaned = str(language).strip()
    if not cleaned or cleaned.casefold() in {"auto", "none", "unknown"}:
        return None
    return cleaned


def _normalize_language_output(language: str | None) -> str | None:
    if language is None:
        return None
    cleaned = str(language).strip()
    if not cleaned or cleaned.casefold() in {"none", "unknown"}:
        return None
    return cleaned


def _prepare_pcm_16k(pcm: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Normalize arbitrary PCM array to contiguous 1D float32 at ``target_sr``."""
    arr = np.asarray(pcm)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    if arr.ndim == 0:
        raise ValueError("pcm_16k must be a 1D or 2D audio array")
    if arr.ndim > 2:
        raise ValueError(f"pcm_16k must be 1D or 2D, got shape {arr.shape}")

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        arr = arr.astype(np.float32)
        if info.min >= 0:
            midpoint = (info.max + 1) / 2.0
            arr = (arr - midpoint) / midpoint
        else:
            arr = arr / float(max(abs(info.min), info.max))
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 2:
        # Average across the smaller channel axis (supports (N, C) and (C, N)).
        channel_axis = 0 if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1] else 1
        arr = arr.mean(axis=channel_axis, dtype=np.float32)

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)

    if orig_sr != target_sr:
        arr = resample_pcm(arr, orig_sr, target_sr)

    return np.ascontiguousarray(arr, dtype=np.float32)


class Qwen3ASRBackend(ASRBackend):
    """Real-time Apple Silicon MLX ASR backend powered by Qwen3-ASR-0.6B.

    Uses ``mlx-qwen3-asr`` with ``mlx-community/Qwen3-ASR-0.6B-8bit`` by default
    (overridable via ``model_id`` or ``DUPLEX_ASR_MODEL_ID``). Supports:
    - Fast bilingual Chinese + English transcription with automatic language ID.
    - Incremental sliding-window streaming with encoder/KV prefix reuse and
      text-prefix rollback for stable live partial transcripts.
    - Thread-safe execution under an internal re-entrant lock so concurrent
      executor calls and ``reset()`` never race on MLX Metal state.
    """

    sample_rate: int = 16000

    def __init__(
        self,
        model_id: str | None = None,
        *,
        dtype: str | None = None,
        chunk_size_sec: float | None = None,
        max_context_sec: float = DEFAULT_ASR_MAX_CONTEXT_SEC,
        unfixed_chunk_num: int = DEFAULT_UNFIXED_CHUNK_NUM,
        unfixed_token_num: int = DEFAULT_UNFIXED_TOKEN_NUM,
        context: str = "",
        default_language: str | None = None,
        language: str | None = None,
        warmup: bool = True,
        reuse_window_prefix: bool = True,
        commit_at_silence: bool = True,
        silence_rms_floor: float = 1e-6,
    ) -> None:
        self.model_id: str = (
            model_id
            or os.environ.get("DUPLEX_ASR_MODEL_ID")
            or DEFAULT_ASR_MODEL_ID
        )
        self._dtype_name: str = (
            dtype or os.environ.get("DUPLEX_ASR_DTYPE") or "float16"
        )
        env_chunk = os.environ.get("DUPLEX_ASR_CHUNK_SEC")
        resolved_chunk = (
            float(chunk_size_sec)
            if chunk_size_sec is not None
            else (float(env_chunk) if env_chunk else DEFAULT_ASR_CHUNK_SEC)
        )
        if resolved_chunk <= 0:
            raise ValueError(f"chunk_size_sec must be > 0, got {resolved_chunk}")
        if max_context_sec < resolved_chunk:
            raise ValueError(
                f"max_context_sec ({max_context_sec}) must be >= chunk_size_sec ({resolved_chunk})"
            )

        self._chunk_size_sec: float = resolved_chunk
        self._min_chunk_samples: int = max(1, int(round(resolved_chunk * self.sample_rate)))
        self._max_context_sec: float = float(max_context_sec)
        self._unfixed_chunk_num: int = max(0, int(unfixed_chunk_num))
        self._unfixed_token_num: int = max(0, int(unfixed_token_num))
        self._context: str = context
        resolved_lang = default_language if default_language is not None else language
        self._default_language: str | None = _normalize_language_input(resolved_lang)
        self._warmup: bool = bool(warmup)
        self._reuse_window_prefix: bool = bool(reuse_window_prefix)
        self._commit_at_silence: bool = bool(commit_at_silence)
        self._silence_rms_floor: float = float(silence_rms_floor)

        self._lock = threading.RLock()
        self._loaded: bool = False
        self._session: Any = None
        self._resolved_model_path: str | None = None
        self._stream_state: Any = None
        self._stream_language: str | None = None
        self._last_text: str = ""
        self._last_language: str | None = None

    @property
    def capabilities(self) -> ASRCapabilities:
        return ASRCapabilities(
            supports_streaming=self.supports_streaming,
            supports_language_hint=True,
            internal_empty_fallback=True,
        )

    @property
    def resolved_model_path(self) -> str | None:
        return self._resolved_model_path

    def load(self) -> None:
        """Load Qwen3-ASR-0.6B weights onto Apple Silicon MLX and warm up Metal kernels."""
        with self._lock:
            if self._loaded and self._session is not None:
                return

            import mlx.core as mx
            from mlx_qwen3_asr import Session

            t0 = time.perf_counter()
            mx_dtype = _resolve_mlx_dtype(self._dtype_name)

            local_snapshot = _resolve_cached_snapshot(self.model_id)
            load_target = local_snapshot or self.model_id
            if local_snapshot is not None:
                logger.info(
                    "Loading Qwen3-ASR (%s) from local cache: %s",
                    self.model_id,
                    local_snapshot,
                )
            else:
                logger.info(
                    "Downloading/loading Qwen3-ASR from HuggingFace: %s", self.model_id
                )

            session = Session(load_target, dtype=mx_dtype)
            self._resolved_model_path = (
                session.model_info.get("resolved_model_path") or local_snapshot
            )
            # Keep logical HF repo ID visible on session metadata.
            session.model_id = self.model_id
            self._session = session

            if self._warmup:
                # Compile Metal kernels (conv stem, audio encoder, LM prefill/decode) upfront.
                warmup_audio = np.zeros(self.sample_rate, dtype=np.float32)
                try:
                    _ = self._session.transcribe(warmup_audio, max_new_tokens=8)
                except Exception:
                    logger.warning("ASR warmup pass raised an exception", exc_info=True)
                mx.clear_cache()

            self._stream_state = None
            self._stream_language = None
            self._last_text = ""
            self._last_language = None
            self._loaded = True
            logger.info(
                "Qwen3ASRBackend ready (%s, dtype=%s) in %.2fs",
                self.model_id,
                self._dtype_name,
                time.perf_counter() - t0,
            )

    def _ensure_loaded(self) -> None:
        if not self._loaded or self._session is None:
            self.load()

    def _ensure_stream_state(self, language: str | None) -> Any:
        if self._stream_state is None:
            state = self._session.init_streaming(
                context=self._context,
                language=language,
                unfixed_chunk_num=self._unfixed_chunk_num,
                unfixed_token_num=self._unfixed_token_num,
                chunk_size_sec=self._chunk_size_sec,
                max_context_sec=self._max_context_sec,
                sample_rate=self.sample_rate,
                reuse_window_prefix=self._reuse_window_prefix,
                commit_at_silence=self._commit_at_silence,
            )
            # Reuse the Session's already-loaded tokenizer instead of re-instantiating.
            state._tokenizer = self._session.tokenizer
            self._stream_state = state
            self._stream_language = language
        return self._stream_state

    def _extract_stream_language(self, state: Any) -> str | None:
        """Extract the latest detected language from streaming state."""
        raw_ids = getattr(state, "_window_raw_ids", None)
        if raw_ids and self._session is not None:
            try:
                from mlx_qwen3_asr.tokenizer import parse_asr_output

                raw_text = self._session.tokenizer.decode(raw_ids)
                lang, _ = parse_asr_output(
                    raw_text,
                    user_language=getattr(state, "_window_language", None),
                )
                norm = _normalize_language_output(lang)
                if norm is not None:
                    return norm
            except Exception:
                pass
        return _normalize_language_output(getattr(state, "language", None))

    def transcribe(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> ASRResult:
        """Stateless one-shot transcription of a full utterance buffer."""
        with self._lock:
            self._ensure_loaded()
            t0 = time.perf_counter()
            audio = _prepare_pcm_16k(pcm_16k, sample_rate, self.sample_rate)
            if audio.size == 0 or compute_rms(audio) < self._silence_rms_floor:
                return ASRResult(
                    text="",
                    is_final=True,
                    language=None,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            lang_arg = _normalize_language_input(
                language if language is not None else self._default_language
            )
            result = self._session.transcribe(
                audio,
                context=self._context,
                language=lang_arg,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ASRResult(
                text=str(result.text or "").strip(),
                is_final=True,
                language=_normalize_language_output(result.language),
                latency_ms=latency_ms,
            )

    def transcribe_chunk(
        self,
        pcm_16k: np.ndarray,
        *,
        sample_rate: int = 16000,
        is_final: bool = False,
        language: str | None = None,
    ) -> ASRResult:
        """Incremental sliding-window transcription with prefix-cached re-decoding."""
        with self._lock:
            self._ensure_loaded()
            t0 = time.perf_counter()
            audio = _prepare_pcm_16k(pcm_16k, sample_rate, self.sample_rate)
            lang_arg = _normalize_language_input(
                language if language is not None else self._default_language
            )
            state = self._ensure_stream_state(lang_arg)

            if not is_final:
                if audio.size == 0:
                    return ASRResult(
                        text=self._last_text,
                        is_final=False,
                        language=self._last_language,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )

                total_pending = int(state.buffer.size) + int(audio.size)
                if total_pending < self._min_chunk_samples:
                    # Buffer without decoding until chunk_size_sec has accumulated.
                    state.chunk_size_samples = self._min_chunk_samples
                    state = self._session.feed_audio(audio, state)
                else:
                    # Run at most one decode covering all pending audio (avoids
                    # redundant multi-pass loops when pre-buffer + new audio > chunk_size).
                    state.chunk_size_samples = min(
                        total_pending, int(state.max_context_samples)
                    )
                    try:
                        state = self._session.feed_audio(audio, state)
                    finally:
                        state.chunk_size_samples = self._min_chunk_samples

                self._stream_state = state
                self._last_text = str(state.text or "").strip()
                self._last_language = self._extract_stream_language(state)
                return ASRResult(
                    text=self._last_text,
                    is_final=False,
                    language=self._last_language,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # Finalization path (is_final=True)
            if audio.size > 0:
                if state.buffer.size > 0:
                    state.buffer = np.concatenate([state.buffer, audio])
                else:
                    state.buffer = audio.copy()

            total_samples = int(state.audio_accum.size) + int(state.buffer.size)
            if total_samples == 0 and not state.committed_text:
                return ASRResult(
                    text="",
                    is_final=True,
                    language=None,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # Fast-path pure digital silence if nothing has been transcribed yet.
            if not state.committed_text and not state.text:
                buf_rms = compute_rms(state.buffer) if state.buffer.size > 0 else 0.0
                acc_rms = (
                    compute_rms(state.audio_accum)
                    if state.audio_accum.size > 0
                    else 0.0
                )
                if max(buf_rms, acc_rms) < self._silence_rms_floor:
                    return ASRResult(
                        text="",
                        is_final=True,
                        language=None,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )

            state = self._session.finish_streaming(state)
            self._stream_state = state
            text = str(state.text or "").strip()
            detected_lang = self._extract_stream_language(state)

            # Safety fallback: if streaming produced empty text on audible audio,
            # perform a clean full-window offline pass over audio_accum.
            if (
                not text
                and state.audio_accum.size > 0
                and compute_rms(state.audio_accum) >= self._silence_rms_floor
            ):
                fallback = self._session.transcribe(
                    state.audio_accum,
                    context=self._context,
                    language=lang_arg,
                )
                text = str(fallback.text or "").strip()
                detected_lang = (
                    _normalize_language_output(fallback.language) or detected_lang
                )

            self._last_text = text
            self._last_language = detected_lang
            return ASRResult(
                text=text,
                is_final=True,
                language=detected_lang,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    def reset(self) -> None:
        """Clear internal streaming buffer and hypothesis state for the next utterance."""
        with self._lock:
            self._stream_state = None
            self._stream_language = None
            self._last_text = ""
            self._last_language = None


__all__ = [
    "DEFAULT_ASR_CHUNK_SEC",
    "DEFAULT_ASR_MAX_CONTEXT_SEC",
    "DEFAULT_ASR_MODEL_ID",
    "DEFAULT_UNFIXED_CHUNK_NUM",
    "DEFAULT_UNFIXED_TOKEN_NUM",
    "Qwen3ASRBackend",
]
